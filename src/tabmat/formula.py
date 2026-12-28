import functools
import itertools
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Iterable
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import numpy.typing
import pandas as pd
from formulaic import ModelMatrix, ModelSpec
from formulaic.errors import FactorEncodingError
from formulaic.materializers import FormulaMaterializer
from formulaic.materializers.types import FactorValues, ScopedTerm
from formulaic.parser.types import Term
from formulaic.transforms import stateful_transform
from formulaic.utils.null_handling import drop_rows as drop_nulls
from interface_meta import override
from scipy import sparse as sps

from .categorical_matrix import CategoricalMatrix, _extract_codes_and_categories
from .constructor_util import _split_sparse_and_dense_parts
from .dense_matrix import DenseMatrix
from .matrix_base import MatrixBase
from .sparse_matrix import SparseMatrix
from .split_matrix import SplitMatrix

try:
    from formulaic.materializers.base import EncodedTermStructure
except ImportError:
    from formulaic.materializers.types.formula_materializer import EncodedTermStructure


class TabmatMaterializer(FormulaMaterializer):
    """Materializer for pandas input and tabmat output."""

    REGISTER_NAME = "tabmat"
    REGISTER_INPUTS = ("pandas.core.frame.DataFrame", "pandas.DataFrame")
    REGISTER_OUTPUTS = "tabmat"

    # Transforms can return columns as scipy.sparse.csc_matrix. Lets packages that
    # define transforms check for this without comparing versions.
    SUPPORTS_SPARSE_FACTORS = True

    @override
    def _init(self):
        self.interaction_separator = self.params.get("interaction_separator", ":")
        self.categorical_format = self.params.get(
            "categorical_format", "{name}[{category}]"
        )
        self.intercept_name = self.params.get("intercept_name", "Intercept")
        self.dtype = self.params.get("dtype", np.float64)
        self.sparse_threshold = self.params.get("sparse_threshold", 0.1)
        self.cat_threshold = self.params.get("cat_threshold", 4)
        self.add_column_for_intercept = self.params.get(
            "add_column_for_intercept", True
        )
        self.cat_missing_method = self.params.get("cat_missing_method", "fail")
        self.cat_missing_name = self.params.get("cat_missing_name", "(MISSING)")

        # Always convert input to narwhals DataFrame
        self.__narwhals_data = nw.from_native(self.data, eager_only=True)
        self.__data_context = self.__narwhals_data.to_dict()

        # We can override formulaic's C() function here
        self.context["C"] = _C

    @override  # type: ignore
    @property
    def data_context(self):
        return self.__data_context

    @override
    def get_model_matrix(self, spec, drop_rows=None, **spec_overrides):
        # A ModelSpec has a single part, so that no other part of the formula needs
        # the evaluated factors once its columns have been assembled. They can then
        # be released early, see `_build_model_matrix`.
        self.__release_factors = isinstance(spec, ModelSpec)
        return super().get_model_matrix(spec, drop_rows=drop_rows, **spec_overrides)

    @override
    def _is_categorical(self, values: Any) -> bool:
        if nw.dependencies.is_narwhals_series(values):
            if not values.dtype.is_numeric():
                return True
        return super()._is_categorical(values)

    @override
    def _encode_constant(self, value, metadata, encoder_state, spec, drop_rows):
        series = value * np.ones(self.nrows - len(drop_rows))
        return _InteractableDenseVector(series, name=self.intercept_name)

    @override
    def _encode_numerical(self, values, metadata, encoder_state, spec, drop_rows):
        # Keep spans_intercept in the model spec (formulaic discards it), so that
        # users can tell e.g. whether bs() dropped its first basis function.
        encoder_state["spans_intercept"] = metadata.spans_intercept
        if drop_rows:
            values = drop_nulls(values, indices=drop_rows)
        if isinstance(values, nw.Series):
            values = values.to_numpy().astype(self.dtype)
        if sps.issparse(values):
            # Transforms can return sparse columns, to avoid materializing zeros.
            values = sps.csc_matrix(values)
            if values.shape[1] != 1:
                raise ValueError("Sparse factors must have a single column.")
            return _InteractableSparseVector(values)
        if _density(values) <= self.sparse_threshold:
            return _InteractableSparseVector(sps.csc_matrix(values[:, np.newaxis]))
        else:
            return _InteractableDenseVector(values)

    @override
    def _encode_categorical(
        self, values, metadata, encoder_state, spec, drop_rows, reduced_rank=False
    ):
        # We do not do any encoding here as it is handled by tabmat
        if drop_rows:
            values = drop_nulls(values, indices=drop_rows)
        return encode_contrasts(
            values,
            reduced_rank=reduced_rank,
            missing_method=self.cat_missing_method,
            missing_name=self.cat_missing_name,
            _metadata=metadata,
            _state=encoder_state,
            _spec=spec,
        )

    @override
    def _combine_columns(self, cols, spec, drop_rows):
        """Concatenate columns into a SplitMatrix.

        `cols` is emptied along the way. Dense columns are copied straight into
        the array of the result and released one by one, so that the peak memory
        usage stays close to the size of the result if the caller does not hold
        on to the columns.
        """
        # Special case no columns
        if not cols:
            values = np.empty((self.data.shape[0], 0), dtype=self.dtype)
            return DenseMatrix(values)

        matrices: list[MatrixBase | None] = []
        indices: list[np.ndarray] = []
        dense_columns: list[np.ndarray | sps.csc_matrix] = []
        dense_names: list[str | None] = []
        dense_indices: list[int] = []
        dense_slot = None  # Where the dense part goes among the matrices
        start = 0

        cols.reverse()
        while cols:
            vector = cols.pop()[1]
            if (
                isinstance(vector, _InteractableDenseVector)
                and _density(vector.values) > self.sparse_threshold
            ):
                # Not converted to a DenseMatrix, which would copy strided columns.
                parts = [(vector.values[:, np.newaxis], np.zeros(1, dtype=np.int64))]
                names = [vector.name]
                width = 1
            elif (
                isinstance(vector, _InteractableSparseVector)
                and _density(vector.values) > self.sparse_threshold
            ):
                # Only expanded below, when it is copied into the dense part.
                parts = [(vector.values, np.zeros(1, dtype=np.int64))]
                names = [vector.name]
                width = 1
            else:
                matrix = vector.to_tabmat(
                    self.dtype, self.sparse_threshold, self.cat_threshold
                )
                names = matrix.get_names()
                width = matrix.shape[1]
                if isinstance(matrix, SplitMatrix):
                    parts = list(zip(matrix.matrices, matrix.indices))
                else:
                    parts = [(matrix, np.arange(width, dtype=np.int64))]
            for part, part_indices in parts:
                if isinstance(part, DenseMatrix):
                    part = part.unpack()
                if isinstance(part, np.ndarray) or sps.issparse(part):
                    if dense_slot is None:
                        dense_slot = len(matrices)
                        matrices.append(None)
                        indices.append(np.empty(0, dtype=np.int64))
                    if sps.issparse(part):
                        dense_columns.append(part)
                    else:
                        dense_columns.extend(part[:, j] for j in range(part.shape[1]))
                    dense_names.extend(names[i] for i in part_indices)
                    dense_indices.extend(part_indices + start)
                else:
                    matrices.append(part)
                    indices.append(part_indices + start)
            start += width
        # These would keep the last columns alive.
        del vector, parts, part
        matrix = None

        if dense_slot is not None:
            # The columns are in increasing order of their indices.
            dense = np.empty(
                (dense_columns[0].shape[0], len(dense_columns)),
                dtype=np.result_type(*(column.dtype for column in dense_columns)),
                order="F",
            )
            dense_columns.reverse()
            for j in range(dense.shape[1]):
                column = dense_columns.pop()
                if not isinstance(column, np.ndarray):
                    column = column.toarray().ravel()
                dense[:, j] = column
            matrices[dense_slot] = DenseMatrix(dense, column_names=dense_names)
            indices[dense_slot] = np.array(dense_indices, dtype=np.int64)

        return SplitMatrix(matrices, indices)  # type: ignore[arg-type]

    # Have to override this because of column names
    # (and possibly intercept later on)
    @override
    def _build_model_matrix(self, spec: ModelSpec, drop_rows):
        # Step 0: Apply any requested column/term clustering
        # This must happen before Step 1 otherwise the greedy rank reduction
        # below would result in a different outcome than if the columns had
        # always been in the generated order.
        terms = self._cluster_terms(spec.formula, cluster_by=spec.cluster_by)

        # Step 1: Determine strategy to maintain full-rankness of output matrix
        scoped_terms_for_terms = self._get_scoped_terms(
            terms,
            ensure_full_rank=spec.ensure_full_rank,
        )

        # Step 2: Generate the columns which will be collated
        cols = []
        for term, scoped_terms in scoped_terms_for_terms:
            scoped_cols = OrderedDict()
            for scoped_term in scoped_terms:
                if not scoped_term.factors:
                    if not self.add_column_for_intercept:
                        continue
                    scoped_cols[self.intercept_name] = (
                        scoped_term.scale
                        * self._encode_constant(1, None, {}, spec, drop_rows)
                    )
                else:
                    scoped_cols.update(
                        self._get_columns_for_term(
                            [
                                self._encode_evaled_factor(
                                    scoped_factor.factor,
                                    spec,
                                    drop_rows,
                                    reduced_rank=scoped_factor.reduced,
                                )
                                for scoped_factor in scoped_term.factors
                            ],
                            spec=spec,
                            scale=scoped_term.scale,
                        )
                    )
            cols.append((term, scoped_terms, scoped_cols))

        # Step 3: Populate remaining model spec fields
        if spec.structure:
            cols = list(self._enforce_structure(cols, spec, drop_rows))
        else:
            # for term, scoped_terms, columns in spec.structure:
            # expanded_columns = list(
            #   itertools.chain(colname_dict[col] for col in columns
            # ))
            # expanded_structure.append(
            #     EncodedTermStructure(term, scoped_terms, expanded_columns)
            # )

            spec = spec.update(
                structure=[
                    EncodedTermStructure(
                        term,
                        [st.copy(without_values=True) for st in scoped_terms],
                        # This is the only line that is different from the original:
                        list(
                            itertools.chain(
                                *(mat.get_names() for mat in scoped_cols.values())
                            )
                        ),
                    )
                    for term, scoped_terms, scoped_cols in cols
                ],
            )

        # Step 4: Collate factors into one ModelMatrix
        columns = [
            (name, values)
            for term, scoped_terms, scoped_cols in cols
            for name, values in scoped_cols.items()
        ]
        # `_combine_columns` releases columns as soon as they are copied. Drop all
        # other references to them, so that this frees their memory.
        del cols, scoped_terms_for_terms
        term = scoped_terms = scoped_term = None
        scoped_cols = OrderedDict()
        if self.__release_factors:
            self.factor_cache.clear()
            self.encoded_cache.clear()
        return ModelMatrix(
            self._combine_columns(columns, spec=spec, drop_rows=drop_rows),
            spec=spec,
        )

    @override
    def _get_columns_for_term(self, factors, spec, scale=1):
        """Assemble the columns for a model matrix given factors and a scale."""
        out = OrderedDict()
        for reverse_product in itertools.product(
            *(factor.items() for factor in reversed(factors))
        ):
            product = reverse_product[::-1]
            out[":".join(p[0] for p in product)] = scale * functools.reduce(
                functools.partial(_interact, separator=self.interaction_separator),
                (
                    p[1].set_name(p[0], name_format=self.categorical_format)
                    for p in product
                ),
            )
        return out

    # Again, need a correction to handle categoricals properly
    @override
    def _enforce_structure(
        self,
        cols: list[tuple[Term, list[ScopedTerm], dict[str, Any]]],
        spec,
        drop_rows: set,
    ):
        assert len(cols) == len(spec.structure)
        for i, col_spec in enumerate(cols):
            scoped_cols = col_spec[2]
            target_cols = spec.structure[i][2].copy()

            # Correction for categorical variables:
            for name, col in scoped_cols.items():
                if isinstance(col, _InteractableCategoricalVector):
                    try:
                        _replace_sequence(target_cols, col.get_names(), name)
                    except ValueError:
                        raise FactorEncodingError(
                            f"Term `{col_spec[0]}` has generated columns that are "
                            "inconsistent with the specification: generated: "
                            f"{col.get_names()}, expecting: {target_cols}."
                        )

            if len(scoped_cols) > len(target_cols):
                raise FactorEncodingError(
                    f"Term `{col_spec[0]}` has generated too many columns compared to "
                    f"specification: generated {list(scoped_cols)}, expecting "
                    f"{target_cols}."
                )
            if len(scoped_cols) < len(target_cols):
                if len(scoped_cols) == 0:
                    col = self._encode_constant(0, None, None, spec, drop_rows)
                elif len(scoped_cols) == 1:
                    col = tuple(scoped_cols.values())[0]
                else:
                    raise FactorEncodingError(
                        f"Term `{col_spec[0]}` has generated insufficient columns "
                        "compared to specification: generated {list(scoped_cols)}, "
                        f"expecting {target_cols}."
                    )
                scoped_cols = {name: col for name in target_cols}
            elif set(scoped_cols) != set(target_cols):
                raise FactorEncodingError(
                    f"Term `{col_spec[0]}` has generated columns that are inconsistent "
                    "with specification: generated {list(scoped_cols)}, expecting "
                    f"{target_cols}."
                )

            yield (
                col_spec[0],
                col_spec[1],
                {col: scoped_cols[col] for col in target_cols},
            )


def _density(values: np.ndarray | sps.csc_matrix) -> float:
    """Return the share of nonzero entries of a column."""
    if isinstance(values, np.ndarray):
        return float(np.count_nonzero(values)) / max(len(values), 1)
    return float(values.count_nonzero()) / max(values.shape[0], 1)


class _InteractableVector(ABC):
    """Abstract base class for interactable vectors, which are mostly thin
    wrappers over numpy arrays, scipy sparse matrices and pandas categoricals.
    """

    name: str | None

    @abstractmethod
    def to_tabmat(
        self,
        dtype: numpy.typing.DTypeLike,
        sparse_threshold: float,
        cat_threshold: int,
    ) -> MatrixBase:
        """Convert to an actual tabmat matrix."""
        pass

    @abstractmethod
    def get_names(self) -> list[str]:
        """Return the names of the columns represented by this vector.

        Returns
        -------
        List[str]
            The names of the columns represented by this vector.
        """
        pass

    @abstractmethod
    def set_name(self, name, name_format):
        """Set the name of the vector.

        Parameters
        ----------
        name : str
            The name to set.
        name_format : str
            The format string to use to format the name. Only used for
            categoricals. Has to include the placeholders `{name}`
            and `{category}`

        Returns
        -------
        self
            A reference to the vector itself.
        """
        pass


class _InteractableDenseVector(_InteractableVector):
    def __init__(self, values: np.ndarray, name: str | None = None):
        self.values = values
        self.name = name

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return _InteractableDenseVector(
                # Factors are usually not scaled. Avoid copying them then.
                values=self.values if other == 1 else self.values * other,
                name=self.name,
            )

    def to_tabmat(
        self,
        dtype: numpy.typing.DTypeLike = np.float64,
        sparse_threshold: float = 0.1,
        cat_threshold: int = 4,
    ) -> SparseMatrix | DenseMatrix:
        if _density(self.values) > sparse_threshold:
            return DenseMatrix(self.values, column_names=[self.name])
        else:
            # Columns can become sparser, but not denser through interactions
            return SparseMatrix(
                sps.csc_matrix(self.values[:, np.newaxis]), column_names=[self.name]
            )

    def get_names(self) -> list[str]:
        if self.name is None:
            raise RuntimeError("Name not set")
        return [self.name]

    def set_name(self, name, name_format=None) -> "_InteractableDenseVector":
        self.name = name
        return self


class _InteractableSparseVector(_InteractableVector):
    def __init__(self, values: sps.csc_matrix, name: str | None = None):
        self.values = values
        self.name = name

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return _InteractableSparseVector(
                # Factors are usually not scaled. Avoid copying them then.
                values=self.values if other == 1 else self.values * other,
                name=self.name,
            )

    def to_tabmat(
        self,
        dtype: numpy.typing.DTypeLike = np.float64,
        sparse_threshold: float = 0.1,
        cat_threshold: int = 4,
    ) -> SparseMatrix | DenseMatrix:
        if _density(self.values) > sparse_threshold:
            return DenseMatrix(self.values.toarray(), column_names=[self.name])
        return SparseMatrix(self.values, column_names=[self.name])

    def get_names(self) -> list[str]:
        if self.name is None:
            raise RuntimeError("Name not set")
        return [self.name]

    def set_name(self, name, name_format=None) -> "_InteractableSparseVector":
        self.name = name
        return self


class _InteractableCategoricalVector(_InteractableVector):
    def __init__(
        self,
        codes: np.ndarray,
        categories: list[str],
        multipliers: np.ndarray,
        name: str | None = None,
    ):
        # sentinel values for codes:
        # -1: missing
        # -2: drop
        self.codes = codes
        self.categories = categories
        self.multipliers = multipliers
        self.name = name

    @classmethod
    def from_codes(
        cls,
        codes: np.ndarray,
        categories: list,
        reduced_rank: bool,
        missing_method: str = "fail",
        missing_name: str = "(MISSING)",
        add_missing_category: bool = False,
    ) -> "_InteractableCategoricalVector":
        """Create an interactable categorical vector from integer codes and categories.

        The `codes` array is expected to contain integer category codes, using
        -1 for missing values and -2 for rows that should be dropped.
        """
        codes = codes.copy().astype(np.int64)
        categories = categories.copy()

        if reduced_rank:
            codes[codes == 0] = -2
            codes[codes > 0] -= 1
            categories = categories[1:]

        if missing_method == "fail" and -1 in codes:
            raise ValueError(
                "Categorical data can't have missing values "
                "if cat_missing_method='fail'."
            )

        if missing_method == "convert" and (-1 in codes or add_missing_category):
            codes[codes == -1] = len(categories)
            categories.append(missing_name)

        return cls(
            codes=codes,
            categories=categories,
            multipliers=np.ones(len(codes)),
        )

    def __rmul__(self, other):
        if isinstance(other, (int, float)):
            return _InteractableCategoricalVector(
                categories=self.categories,
                codes=self.codes,
                multipliers=self.multipliers
                if other == 1
                else self.multipliers * other,
                name=self.name,
            )

    def to_tabmat(
        self,
        dtype: numpy.typing.DTypeLike = np.float64,
        sparse_threshold: float = 0.1,
        cat_threshold: int = 4,
    ) -> CategoricalMatrix | SparseMatrix | SplitMatrix:
        codes = self.codes.copy()
        categories = self.categories.copy()
        if -2 in self.codes:
            if (self.codes == -2).all():
                # All values are dropped
                return SparseMatrix(
                    sps.csc_matrix(
                        ([], ([], [])),
                        shape=(len(codes), len(categories)),
                        dtype=dtype,
                    ),
                    dtype=dtype,
                )

            codes[codes >= 0] += 1
            codes[codes == -2] = 0
            categories.insert(0, "__drop__")
            drop_first = True
        else:
            drop_first = False

        cat = pd.Categorical.from_codes(
            codes=codes,
            categories=categories,
            ordered=False,
        )

        categorical_part = CategoricalMatrix(
            cat,
            drop_first=drop_first,
            dtype=dtype,
            column_name=self.name,
            column_name_format="{category}",
            cat_missing_method="zero",  # missing values are already handled
        )

        if (self.multipliers == 1).all() and len(categories) >= cat_threshold:
            return categorical_part
        else:
            sparse_matrix = sps.csc_matrix(
                categorical_part.tocsr().multiply(self.multipliers[:, np.newaxis])
            )
            (
                dense_part,
                sparse_part,
                dense_idx,
                sparse_idx,
            ) = _split_sparse_and_dense_parts(
                sparse_matrix,
                sparse_threshold,
                column_names=categorical_part.column_names,
            )
            return SplitMatrix([dense_part, sparse_part], [dense_idx, sparse_idx])

    def get_names(self) -> list[str]:
        if self.name is None:
            raise RuntimeError("Name not set")
        return self.categories

    def set_name(
        self, name, name_format="{name}[{category}]"
    ) -> "_InteractableCategoricalVector":
        if self.name is None:
            # Make sure to only format the name once
            self.name = name
            self.categories = [
                name_format.format(name=name, category=cat) for cat in self.categories
            ]
        return self


def _interact(
    left: _InteractableVector, right: _InteractableVector, reverse=False, separator=":"
) -> _InteractableVector:
    """Interact two interactable vectors.

    Parameters
    ----------
    left : _InteractableVector
        The left vector.
    right : _InteractableVector
        The right vector.
    reverse : bool, optional
        Whether to reverse the order of the interaction, by default False
    separator : str, optional
        The separator to use between the names of the interacted vectors, by default ":"

    Returns
    -------
    _InteractableVector
        The interacted vector.
    """
    if isinstance(left, _InteractableDenseVector):
        if isinstance(right, _InteractableDenseVector):
            if not reverse:
                new_name = f"{left.name}{separator}{right.name}"
            else:
                new_name = f"{right.name}{separator}{left.name}"
            return _InteractableDenseVector(left.values * right.values, name=new_name)

        else:
            return _interact(right, left, reverse=not reverse, separator=separator)

    if isinstance(left, _InteractableSparseVector):
        if isinstance(right, (_InteractableDenseVector, _InteractableSparseVector)):
            if not reverse:
                new_name = f"{left.name}{separator}{right.name}"
            else:
                new_name = f"{right.name}{separator}{left.name}"
            return _InteractableSparseVector(
                left.values.multiply(right.values.reshape((-1, 1))),
                name=new_name,
            )

        else:
            return _interact(right, left, reverse=not reverse, separator=separator)

    if isinstance(left, _InteractableCategoricalVector):
        if isinstance(right, (_InteractableDenseVector, _InteractableSparseVector)):
            if isinstance(right, _InteractableDenseVector):
                right_values = right.values
            else:
                right_values = right.values.toarray().squeeze()
            if not reverse:
                new_categories = [
                    f"{cat}{separator}{right.name}" for cat in left.categories
                ]
                new_name = f"{left.name}{separator}{right.name}"
            else:
                new_categories = [
                    f"{right.name}{separator}{cat}" for cat in left.categories
                ]
                new_name = f"{right.name}{separator}{left.name}"
            return _InteractableCategoricalVector(
                codes=left.codes,
                categories=new_categories,
                multipliers=left.multipliers * right_values,
                name=new_name,
            )

        elif isinstance(right, _InteractableCategoricalVector):
            if not reverse:
                return _interact_categoricals(left, right, separator=separator)
            else:
                return _interact_categoricals(right, left, separator=separator)

    raise TypeError(
        f"Cannot interact {type(left).__name__} with {type(right).__name__}"
    )


def _interact_categoricals(
    left: _InteractableCategoricalVector,
    right: _InteractableCategoricalVector,
    separator=":",
) -> _InteractableCategoricalVector:
    """Interact two categorical vectors.

    Parameters
    ----------
    left : _InteractableCategoricalVector
        The left categorical vector.
    right : _InteractableCategoricalVector
        The right categorical vector.
    separator : str, optional
        The separator to use between the names of the interacted vectors, by default ":"

    Returns
    -------
    _InteractableCategoricalVector
        The interacted categorical vector.
    """
    cardinality_left = len(left.categories)
    new_codes = right.codes * cardinality_left + left.codes

    na_mask = (left.codes == -1) | (right.codes == -1)
    drop_mask = (left.codes == -2) | (right.codes == -2)

    new_codes[na_mask] = -1
    new_codes[drop_mask] = -2

    new_categories = [
        f"{left_cat}{separator}{right_cat}"
        for right_cat, left_cat in itertools.product(right.categories, left.categories)
    ]

    return _InteractableCategoricalVector(
        codes=new_codes,
        categories=new_categories,
        multipliers=left.multipliers * right.multipliers,
        name=f"{left.name}{separator}{right.name}",
    )


def _C(
    data,
    *,
    levels: Iterable[str] | None = None,
    missing_method: str | None = None,
    missing_name: str = "(MISSING)",
    spans_intercept: bool = True,
):
    """
    Mark data as categorical.

    A reduced-functionality version of the `formulaic` `C()` function. It does not
    support custom contrasts or the level argument, but it allows setting
    `spans_intercept=False` to avoid dropping categories.
    """

    def encoder(
        values: Any,
        reduced_rank: bool,
        drop_rows: list[int],
        encoder_state: dict[str, Any],
        model_spec: ModelSpec,
    ):
        if drop_rows:
            values = drop_nulls(values, indices=drop_rows)
        return encode_contrasts(
            values,
            levels=levels,
            reduced_rank=reduced_rank,
            missing_method=missing_method
            or model_spec.materializer_params.get("cat_missing_method", "fail"),  # type: ignore
            missing_name=missing_name,
            _state=encoder_state,
            _spec=model_spec,
        )

    return FactorValues(
        data,
        kind="categorical",
        spans_intercept=spans_intercept,
        encoder=encoder,
    )


@stateful_transform
def encode_contrasts(
    data: nw.Series,
    *,
    levels: Iterable[str] | None = None,
    missing_method: str = "fail",
    missing_name: str = "(MISSING)",
    reduced_rank: bool = False,
    _state: dict[str, Any] = {},
    _spec: ModelSpec | None = None,
) -> FactorValues[_InteractableCategoricalVector]:
    """
    Encode a categorical dataset into one an _InteractableCategoricalVector

    Parameters
    ----------
        data: The categorical data array/series to be encoded.
        levels: The complete set of levels (categories) posited to be present in
            the data. This can also be used to reorder the levels as needed.
        reduced_rank: Whether to reduce the rank of output encoded columns in
            order to avoid spanning the intercept.
    """
    levels = levels if levels is not None else _state.get("categories")
    add_missing_category = _state.get("add_missing_category", False)

    if data.dtype.is_numeric():
        # Polars enums only support string values
        data = data.cast(nw.String)
        # Convert levels to strings as well to match data type
        if levels is not None:
            levels = [str(level) for level in levels]

    # Check for unseen categories when levels are specified
    if levels is not None:
        if missing_method == "convert" and not add_missing_category:
            # We only need to include NAs in the check in this case because:
            #  - missing_method == "fail" raises a more appropriate error later
            #  - missings are no problem in the other cases
            unseen_categories = set(data.unique()) - set(levels)
        else:
            unseen_categories = set(data.drop_nulls().unique()) - set(levels)

        if unseen_categories:
            raise ValueError(
                f"Column {data.name} contains unseen categories: {unseen_categories}."
            )
    else:
        # Not super efficient as we do it again in _extract_codes_and_categories
        levels = list(data.drop_nulls().unique().sort())

    cat = data.cast(nw.Enum(levels))
    codes, categories = _extract_codes_and_categories(cat)
    categories = list(categories)

    _state["categories"] = categories
    _state["add_missing_category"] = add_missing_category or bool(
        missing_method == "convert" and cat.is_null().any()
    )

    return _InteractableCategoricalVector.from_codes(
        codes=codes,
        categories=categories,
        reduced_rank=reduced_rank,
        missing_method=missing_method,
        missing_name=missing_name,
        add_missing_category=add_missing_category,
    )


def _replace_sequence(lst: list[str], sequence: list[str], replacement: "str") -> None:
    """Replace a sequence of elements in a list with a single element.

    Raises a ValueError if the sequence is not in the list in the correct
    order. Only checks for the first possible start of the sequence.

    Parameters
    ----------
    lst : List[str]
        The list to replace elements in.
    sequence : List[str]
        The sequence of elements to replace.
    replacement : str
        The element to replace the sequence with.
    """
    try:
        start = lst.index(sequence[0])
    except (ValueError, IndexError):
        # If the subsequence does not match, we'll still catch it below
        start = 0

    for elem in sequence:
        if lst[start] != elem:
            raise ValueError("The sequence is not in the list")
        del lst[start]

    lst.insert(start, replacement)
