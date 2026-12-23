import sys
import warnings
from collections.abc import Mapping
from typing import Any

import narwhals.stable.v2 as nw
import numpy as np
import numpy.typing
from formulaic import Formula, ModelSpec
from formulaic.materializers.types import NAAction
from formulaic.parser import DefaultFormulaParser
from formulaic.utils.layered_mapping import LayeredMapping
from scipy import sparse as sps

from .categorical_matrix import CategoricalMatrix
from .constructor_util import _split_sparse_and_dense_parts
from .dense_matrix import DenseMatrix
from .formula import TabmatMaterializer
from .matrix_base import MatrixBase
from .sparse_matrix import SparseMatrix
from .split_matrix import SplitMatrix

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore


@nw.narwhalify(eager_only=True)
def from_df(
    df,
    dtype: numpy.typing.DTypeLike = np.float64,
    sparse_threshold: float = 0.1,
    cat_threshold: int = 4,
    object_as_cat: bool = False,
    cat_position: str = "expand",
    drop_first: bool = False,
    categorical_format: str = "{name}[{category}]",
    cat_missing_method: str = "fail",
    cat_missing_name: str = "(MISSING)",
) -> MatrixBase:
    """
    Transform a DataFrame into an efficient SplitMatrix.

    Parameters
    ----------
    df : DataFrame
        This can be any dataframes supported by narwhals (pandas, polars, etc.).
    dtype : np.dtype, default np.float64
        dtype of all sub-matrices of the resulting SplitMatrix.
    sparse_threshold : float, default 0.1
        Density threshold at or below which numerical columns that are not already
        sparse will be stored in a sparse format. This threshold is not used to
        densify columns that are already sparse.
    cat_threshold : int, default 4
        Number of levels of a categorical column under which the column will be stored
        as sparse one-hot-encoded columns instead of CategoricalMatrix
    object_as_cat : bool, default False
        If True, DataFrame columns stored as python objects will be treated as
        categorical columns.
    cat_position : str {'end'|'expand'}, default 'expand'
        Position of the categorical variable in the index. If "last", all the
        categoricals (including the ones that did not satisfy cat_threshold)
        will be placed at the end of the index list. If "expand", all the variables
        will remain in the same order.
    drop_first : bool, default False
        If true, categoricals variables will have their first category dropped.
        This allows multiple categorical variables to be included in an
        unregularized model. If False, all categories are included.
    cat_missing_method: str {'fail'|'zero'|'convert'}, default 'fail'
        How to handle missing values in categorical columns:

        - if 'fail', raise an error if there are missing values.
        - if 'zero', missing values will represent all-zero indicator columns.
        - if 'convert', missing values will be converted to the '(MISSING)' category.
    cat_missing_name: str, default '(MISSING)'
        Name of the category to which missing values will be converted if
        `cat_missing_method='convert'`.

    Returns
    -------
    SplitMatrix
    """
    matrices: list[DenseMatrix | SparseMatrix | CategoricalMatrix] = []
    indices: list[np.ndarray] = []
    is_cat: list[bool] = []

    dense_dfidx = []  # column index in original DataFrame
    dense_tmidx = []  # index in the new SplitMatrix
    sparse_dfidx = []  # column index in the original DataFrame
    sparse_tmidx = []  # index in the new SplitMatrix
    pandas_sparse_dfidx = set()  # zero-fill pandas SparseDtype columns
    ignored_cols = []
    nonzero_fill_cols: list[tuple[str, object]] = []

    mxcolidx = 0
    mxcatidx = 0  # index within the categoricals if cat_position="end"

    for dfcolidx, colname in enumerate(df.columns):
        coldata = df[:, dfcolidx]
        if object_as_cat:
            if isinstance(coldata.dtype, (nw.String, nw.Object)) or (
                pd is not None  # until Narwhals handles it natively
                and isinstance(
                    nw.to_native(coldata).dtype,
                    pd.StringDtype,
                )
            ):
                coldata = coldata.cast(nw.Categorical)

        # deal with Pandas sparse dtype (not supported by narwhals)
        if pd is not None:
            native_dtype = nw.to_native(coldata).dtype
            if isinstance(native_dtype, pd.SparseDtype):
                fill = native_dtype.fill_value
                if np.isscalar(fill) and not pd.isna(fill) and fill == 0:
                    pandas_sparse_dfidx.add(dfcolidx)
                    sparse_dfidx.append(dfcolidx)
                    sparse_tmidx.append(mxcolidx)
                else:
                    # SparseMatrix only represents zero fill. A sparse array with
                    # any other fill value is logically dense, so store it that way.
                    nonzero_fill_cols.append((colname, fill))
                    dense_dfidx.append(dfcolidx)
                    dense_tmidx.append(mxcolidx)
                mxcolidx += 1
                continue

        if isinstance(coldata.dtype, (nw.Categorical, nw.Enum)):
            cat = CategoricalMatrix(
                coldata,
                drop_first=drop_first,
                dtype=dtype,
                column_name=colname,
                term_name=colname,
                column_name_format=categorical_format,
                cat_missing_method=cat_missing_method,
                cat_missing_name=cat_missing_name,
            )
            if len(cat.categories) < cat_threshold:
                (
                    X_dense_F,
                    X_sparse,
                    dense_idx,
                    sparse_idx,
                ) = _split_sparse_and_dense_parts(
                    sps.csc_matrix(cat.tocsr(), dtype=dtype),
                    threshold=sparse_threshold,
                    column_names=cat.get_names("column"),
                    term_names=cat.get_names("term"),
                )
                matrices.append(X_dense_F)
                is_cat.append(True)
                matrices.append(X_sparse)
                is_cat.append(True)
                if cat_position == "expand":
                    indices.append(mxcolidx + dense_idx)
                    indices.append(mxcolidx + sparse_idx)
                    mxcolidx += len(dense_idx) + len(sparse_idx)
                elif cat_position == "end":
                    indices.append(mxcatidx + dense_idx)
                    indices.append(mxcatidx + sparse_idx)
                    mxcatidx += len(dense_idx) + len(sparse_idx)

            else:
                matrices.append(cat)
                is_cat.append(True)
                if cat_position == "expand":
                    indices.append(mxcolidx + np.arange(cat.shape[1]))
                    mxcolidx += cat.shape[1]
                elif cat_position == "end":
                    indices.append(mxcatidx + np.arange(cat.shape[1]))
                    mxcatidx += cat.shape[1]
        elif isinstance(coldata.dtype, nw.Boolean):
            if (coldata != False).mean() <= sparse_threshold:  # noqa E712
                sparse_dfidx.append(dfcolidx)
                sparse_tmidx.append(mxcolidx)
                mxcolidx += 1
            else:
                dense_dfidx.append(dfcolidx)
                dense_tmidx.append(mxcolidx)
                mxcolidx += 1
        elif coldata.dtype.is_numeric():
            if (coldata != 0).mean() <= sparse_threshold:
                sparse_dfidx.append(dfcolidx)
                sparse_tmidx.append(mxcolidx)
                mxcolidx += 1
            else:
                dense_dfidx.append(dfcolidx)
                dense_tmidx.append(mxcolidx)
                mxcolidx += 1
        else:
            ignored_cols.append(colname)

    if len(ignored_cols) > 0:
        warnings.warn(
            f"Columns {ignored_cols} were ignored. Make sure they have a valid dtype."
        )
    if len(nonzero_fill_cols) > 0:
        listed = ", ".join(
            f"{colname!r} (fill_value={fill!r})" for colname, fill in nonzero_fill_cols
        )
        warnings.warn(
            f"Columns {listed} have a sparse dtype with a fill value other than 0."
            " tabmat only supports a fill value of 0 for sparse storage, so these"
            " columns are stored as dense. Use fill_value=0 to keep them sparse."
        )
    if dense_dfidx:
        matrices.append(
            DenseMatrix(
                df[:, dense_dfidx].to_numpy().astype(dtype, copy=False),
                column_names=np.asarray(df.columns)[dense_dfidx],
                term_names=np.asarray(df.columns)[dense_dfidx],
            )
        )
        indices.append(np.asarray(dense_tmidx))
        is_cat.append(False)
    if sparse_dfidx:
        # Assemble the CSC column by column. Going through
        # `sps.coo_matrix(df[:, sparse_dfidx])` would materialize the whole block
        # densely first, which for pandas sparse columns is O(n * k) work and memory
        # on data that is O(nnz).
        data_parts: list[np.ndarray] = []
        index_parts: list[np.ndarray] = []
        indptr = [0]
        for dfcolidx in sparse_dfidx:
            if dfcolidx in pandas_sparse_dfidx:
                sparse_array = nw.to_native(df[:, dfcolidx]).array
                col_indices = sparse_array.sp_index.to_int_index().indices
                col_values = sparse_array.sp_values
            else:
                col = df[:, [dfcolidx]].to_numpy()[:, 0]
                col_indices = np.flatnonzero(col)
                col_values = col[col_indices]
            index_parts.append(np.asarray(col_indices))
            data_parts.append(np.asarray(col_values))
            indptr.append(indptr[-1] + len(col_indices))
        sparse_block = sps.csc_matrix(
            (
                np.concatenate(data_parts).astype(dtype, copy=False),
                np.concatenate(index_parts),
                np.asarray(indptr),
            ),
            shape=(df.shape[0], len(sparse_dfidx)),
        )
        # pandas sparse arrays may hold explicitly stored zeros
        sparse_block.eliminate_zeros()
        matrices.append(
            SparseMatrix(
                sparse_block,
                dtype=dtype,
                column_names=np.asarray(df.columns)[sparse_dfidx],
                term_names=np.asarray(df.columns)[sparse_dfidx],
            )
        )
        indices.append(np.asarray(sparse_tmidx))
        is_cat.append(False)

    if cat_position == "end":
        indices = _reindex_cat(indices, is_cat, mxcolidx)

    if len(matrices) > 1:
        return SplitMatrix(matrices, indices)
    elif len(matrices) == 0:
        raise ValueError("DataFrame contained no valid column")
    else:
        return matrices[0]


def from_pandas(
    df,
    dtype: numpy.typing.DTypeLike = np.float64,
    sparse_threshold: float = 0.1,
    cat_threshold: int = 4,
    object_as_cat: bool = False,
    cat_position: str = "expand",
    drop_first: bool = False,
    categorical_format: str = "{name}[{category}]",
    cat_missing_method: str = "fail",
    cat_missing_name: str = "(MISSING)",
) -> MatrixBase:
    """
    Deprecated. Please use `from_df` instead.

    Transform a pandas.DataFrame into an efficient SplitMatrix.

    Parameters
    ----------
    df : pd.DataFrame
        pandas DataFrame to convert.
    dtype : np.dtype, default np.float64
        dtype of all sub-matrices of the resulting SplitMatrix.
    sparse_threshold : float, default 0.1
        Density threshold at or below which numerical columns that are not already
        sparse will be stored in a sparse format. This threshold is not used to
        densify columns that are already sparse.
    cat_threshold : int, default 4
        Number of levels of a categorical column under which the column will be stored
        as sparse one-hot-encoded columns instead of CategoricalMatrix
    object_as_cat : bool, default False
        If True, DataFrame columns stored as python objects will be treated as
        categorical columns.
    cat_position : str {'end'|'expand'}, default 'expand'
        Position of the categorical variable in the index. If "last", all the
        categoricals (including the ones that did not satisfy cat_threshold)
        will be placed at the end of the index list. If "expand", all the variables
        will remain in the same order.
    drop_first : bool, default False
        If true, categoricals variables will have their first category dropped.
        This allows multiple categorical variables to be included in an
        unregularized model. If False, all categories are included.
    cat_missing_method: str {'fail'|'zero'|'convert'}, default 'fail'
        How to handle missing values in categorical columns:

        - if 'fail', raise an error if there are missing values.
        - if 'zero', missing values will represent all-zero indicator columns.
        - if 'convert', missing values will be converted to the '(MISSING)' category.
    cat_missing_name: str, default '(MISSING)'
        Name of the category to which missing values will be converted if
        `cat_missing_method='convert'`.

    Returns
    -------
    SplitMatrix
    """
    return from_df(
        df,
        dtype=dtype,
        sparse_threshold=sparse_threshold,
        cat_threshold=cat_threshold,
        object_as_cat=object_as_cat,
        cat_position=cat_position,
        drop_first=drop_first,
        categorical_format=categorical_format,
        cat_missing_method=cat_missing_method,
        cat_missing_name=cat_missing_name,
    )


def _reindex_cat(indices: list[np.ndarray], is_cat: list[bool], mxcolidx: int):
    return [
        np.asarray(mat_indices) + mxcolidx if is_cat_ else mat_indices
        for mat_indices, is_cat_ in zip(indices, is_cat)
    ]


def from_csc(mat: sps.csc_matrix, threshold=0.1, column_names=None, term_names=None):
    """
    Convert a CSC-format sparse matrix into a `SplitMatrix`.

    The `threshold` parameter specifies the density below which a column is
    treated as sparse.
    """
    dense, sparse, dense_idx, sparse_idx = _split_sparse_and_dense_parts(mat, threshold)
    return SplitMatrix([dense, sparse], [dense_idx, sparse_idx])


def from_formula(
    formula: str | Formula,
    data,
    ensure_full_rank: bool = False,
    na_action: str | NAAction = NAAction.IGNORE,
    dtype: numpy.typing.DTypeLike = np.float64,
    sparse_threshold: float = 0.1,
    cat_threshold: int = 4,
    interaction_separator: str = ":",
    categorical_format: str = "{name}[{category}]",
    cat_missing_method: str = "fail",
    cat_missing_name: str = "(MISSING)",
    intercept_name: str = "Intercept",
    include_intercept: bool = False,
    add_column_for_intercept: bool = True,
    context: int | Mapping[str, Any] | None = None,
) -> SplitMatrix:
    """
    Transform a pandas data frame to a SplitMatrix using a Wilkinson formula.

    Parameters
    ----------
    formula: str
        A formula accepted by formulaic.
    data: pd.DataFrame
        pandas data frame to be converted.
    ensure_full_rank: bool, default False
        If True, ensure that the matrix has full structural rank by categories.
    na_action: Union[str, NAAction], default NAAction.IGNORE
        How to handle missing values. Can be one of "drop", "ignore", "raise".
    dtype: np.dtype, default np.float64
        The dtype of the resulting matrix.
    sparse_threshold: float, default 0.1
        The density below which a column is treated as sparse.
    cat_threshold: int, default 4
        The number of categories below which a categorical column is one-hot
        encoded. This is only checked after interactions have been applied.
    interaction_separator: str, default ":"
        The separator between the names of interacted variables.
    categorical_format: str, default "{name}[T.{category}]"
        The format string used to generate the names of categorical variables.
        Has to include the placeholders `{name}` and `{category}`.
    cat_missing_method: str {'fail'|'zero'|'convert'}, default 'fail'
        How to handle missing values in categorical columns:

        - if 'fail', raise an error if there are missing values.
        - if 'zero', missing values will represent all-zero indicator columns.
        - if 'convert', missing values will be converted to the '(MISSING)' category.
    cat_missing_name: str, default '(MISSING)'
        Name of the category to which missing values will be converted if
        `cat_missing_method='convert'`.
    intercept_name: str, default "Intercept"
        The name of the intercept column.
    include_intercept: bool, default False
        Whether to include an intercept term if the formula does not
        include (`+ 1`) or exclude (`+ 0` or `- 1`) it explicitly.
    add_column_for_intercept: bool, default = True
        Whether to add a column of ones for the intercept, or just
        have a term without a corresponding column. For advanced use only.
    context: Optional[Union[int, Mapping[str, Any]]], default = None
        The context to add to the evaluation context of the formula with,
        e.g., custom transforms. If an integer, the context is taken from
        the stack frame of the caller at the given depth. Otherwise, a
        mapping from variable names to values is expected. By default,
        no context is added. Set `context=0` to make the calling scope
        available.
    """
    if isinstance(context, int):
        if hasattr(sys, "_getframe"):
            frame = sys._getframe(context + 1)
            context = LayeredMapping(frame.f_locals, frame.f_globals)
        else:
            context = None
    spec = ModelSpec(
        formula=Formula(
            formula, _parser=DefaultFormulaParser(include_intercept=include_intercept)
        ),
        ensure_full_rank=ensure_full_rank,
        na_action=na_action,
    )
    materializer = TabmatMaterializer(
        data,
        context=context,
        interaction_separator=interaction_separator,
        categorical_format=categorical_format,
        intercept_name=intercept_name,
        dtype=dtype,
        sparse_threshold=sparse_threshold,
        cat_threshold=cat_threshold,
        add_column_for_intercept=add_column_for_intercept,
        cat_missing_method=cat_missing_method,
        cat_missing_name=cat_missing_name,
    )
    result = materializer.get_model_matrix(spec)

    term_names: np.ndarray = np.zeros(len(result.term_names), dtype="object")
    for term, indices in result.model_spec.term_indices.items():
        term_names[indices] = str(term)
    result.term_names = term_names.tolist()

    return result
