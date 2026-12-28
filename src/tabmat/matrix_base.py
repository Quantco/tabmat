from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .util import prepare_vector


class MatrixBase(ABC):
    """Base class for all matrix classes. `MatrixBase` cannot be instantiated."""

    ndim = 2
    shape: tuple[int, int]
    dtype: np.dtype

    @abstractmethod
    def matvec(
        self, other, cols: np.ndarray | None = None, out: np.ndarray | None = None
    ):
        """
        Perform: self[:, cols] @ other[cols], so result[i] = sum_j self[i, j] other[j].

        The 'cols' parameter allows restricting to a subset of the matrix without making
        a copy. If provided:

        ::

            result[i] = sum_{j in cols} self[i, j] other[j].

        If 'out' is provided, we modify 'out' in place by adding the output of this
        operation to it.
        """
        pass

    @abstractmethod
    def transpose_matvec(
        self,
        vec: np.ndarray | list,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Perform: self[rows, cols].T @ vec[rows], so result[i] = sum_j self[j, i] vec[j].

        The rows and cols parameters allow restricting to a subset of the
        matrix without making a copy.

        If 'rows' and 'cols' are provided:

        ::

            result[i] = sum_{j in rows} self[j, cols[i]] vec[j].

        Note that the length of the output is len(cols).

        If `out` is provided:

        ::

            out[cols[i]] += sum_{j in rows} self[j, cols[i]] vec[j]

        """
        pass

    @abstractmethod
    def sandwich(
        self,
        d: np.ndarray,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Perform a sandwich product: (self[rows, cols].T * d[rows]) @ self[rows, cols].

        The rows and cols parameters allow restricting to a subset of the
        matrix without making a copy.
        """
        pass

    # Products with the dense columns centered by `center` (one value per column)
    # inside the kernels, for StandardizedMatrix. `center=None` means no
    # centering, which is all that matrices without dense columns support.
    def _centered_sandwich(self, d, center, rows=None, cols=None):
        assert center is None
        return self.sandwich(d, rows, cols)

    def _centered_matvec(self, vec, center, cols=None, out=None):
        assert center is None
        return self.matvec(vec, cols, out=out)

    def _centered_transpose_matvec(self, vec, center, rows=None, cols=None, out=None):
        assert center is None
        return self.transpose_matvec(vec, rows, cols, out=out)

    def row_quadratic_forms(self, A: np.ndarray) -> np.ndarray:
        """
        Compute the quadratic form `x_i' A x_i` for each row `x_i` of the matrix.

        This is the diagonal of `self @ A @ self.T`. With `A` the inverse of
        `self.sandwich(d)`, for example, these are the leverages divided by `d`.
        Categorical columns are not expanded.

        Parameters
        ----------
        A: np.ndarray
            A square matrix with as many rows as the matrix has columns. It does not
            need to be symmetric.

        Returns
        -------
        np.ndarray
            One value per row, in double precision.
        """
        from .categorical_matrix import CategoricalMatrix
        from .dense_matrix import DenseMatrix
        from .ext.split import row_quadratic_forms
        from .sparse_matrix import SparseMatrix
        from .split_matrix import SplitMatrix

        n, p = self.shape
        A = np.asarray(A, dtype=np.float64)
        if A.shape != (p, p):
            raise ValueError(f"A must have shape {(p, p)}, but it has shape {A.shape}.")

        if isinstance(self, SplitMatrix):
            parts = list(zip(self.matrices, self.indices))
        else:
            parts = [(self, np.arange(p, dtype=np.int64))]
        dense = [part for part in parts if isinstance(part[0], DenseMatrix)]
        sparse = [part for part in parts if isinstance(part[0], SparseMatrix)]
        categorical = [part for part in parts if isinstance(part[0], CategoricalMatrix)]
        # A SplitMatrix combines its dense and its sparse parts.
        assert len(dense) <= 1 and len(sparse) <= 1

        dtype = np.result_type(*(mat.dtype for mat, _ in dense + sparse), np.float32)
        X = dense[0][0].unpack() if dense else np.empty((n, 0))
        if X.dtype != dtype:
            X = X.astype(dtype)
        if sparse:
            csr = sparse[0][0].array_csr
            data = csr.data.astype(dtype, copy=False)
            indices, indptr = csr.indices, csr.indptr
        else:
            data = np.empty(0, dtype=dtype)
            indices, indptr = np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int32)

        codes, first, min_code = [], [], []
        start = sum(mat.shape[1] for mat, _ in dense + sparse)
        for mat, _ in categorical:
            # With drop_first, category 1 is the first column. Missing values have
            # the code -1.
            codes.append(np.ascontiguousarray(mat.indices, dtype=np.int32))
            first.append(start - int(mat.drop_first))
            min_code.append(int(mat.drop_first))
            start += mat.shape[1]

        order = np.concatenate([idx for _, idx in dense + sparse + categorical])
        A = A[np.ix_(order, order)]
        A = np.ascontiguousarray((A + A.T) / 2)
        n_sparse = sparse[0][0].shape[1] if sparse else 0
        return row_quadratic_forms(
            X, data, indices, indptr, n_sparse, codes, first, min_code, A
        )

    def __matmul__(self, other):
        """Define the behavior of 'self @ other'."""
        return self.matvec(other)

    @abstractmethod
    def getcol(self, i: int):  # noqa D102
        pass

    @property
    def A(self) -> np.ndarray:
        """Convert self into an np.ndarray. Synonym for `toarray()`."""
        return self.toarray()

    @abstractmethod
    def toarray(self) -> np.ndarray:  # noqa D102
        """Convert self into an np.ndarray."""
        pass

    def __rmatmul__(self, other: np.ndarray | list) -> np.ndarray:
        """
        Perform other @ X = (X.T @ other.T).T = X.transpose_matvec(other.T).T.

        Parameters
        ----------
        other: array-like

        Returns
        -------
        array

        """
        if not hasattr(other, "T"):
            other = np.asarray(other)
        return self.transpose_matvec(other.T).T  # type: ignore

    @abstractmethod
    def astype(self, dtype, order="K", casting="unsafe", copy=True):  # noqa D102
        pass

    def _get_col_means(self, weights: np.ndarray) -> np.ndarray:
        """Get means of columns."""
        return self.transpose_matvec(weights)

    @abstractmethod
    def _get_col_stds(  # noqa D102
        self, weights: np.ndarray, col_means: np.ndarray
    ) -> np.ndarray:
        pass

    def standardize(
        self, weights: np.ndarray, center_predictors: bool, scale_predictors: bool
    ) -> tuple[Any, np.ndarray, np.ndarray | None]:
        """
        Return a StandardizedMatrix along with the column means and column standard
        deviations.

        It is often useful to modify a dataset so that each column has mean
        zero and standard deviation one. This function does this "standardization"
        without modifying the underlying dataset by storing shifting and scaling
        factors that are then used whenever an operation is performed with the new
        StandardizedMatrix.

        Note: If center_predictors is False, col_means will be zeros.

        Note: If scale_predictors is False, col_stds will be None.
        """
        from .standardized_mat import StandardizedMatrix

        weights = prepare_vector(weights)
        col_means = self._get_col_means(weights)
        if scale_predictors:
            col_stds = self._get_col_stds(weights, col_means)
            mult = _one_over_var_inf_to_val(col_stds, 1.0)
            if center_predictors:
                shifter = -col_means * mult
                out_means = col_means
            else:
                shifter = np.zeros_like(col_means)
                out_means = shifter
        else:
            col_stds = None
            if center_predictors:
                shifter = -col_means
                out_means = col_means
            else:
                shifter = np.zeros_like(col_means)
                out_means = shifter
            mult = None

        out = StandardizedMatrix(self, shifter, mult)
        # Keep the exact means, so that dense products can center the data with
        # them instead of recovering them from shifter / mult.
        out._center = np.array(out_means, copy=True)
        return out, out_means, col_stds

    @abstractmethod
    def __getitem__(self, item):
        pass

    @abstractmethod
    def get_names(
        self,
        type: str = "column",
        missing_prefix: str | None = None,
        indices: list[int] | None = None,
    ) -> list[str | None]:
        """Get column names.

        For columns that do not have a name, a default name is created using the
        following pattern: `"{missing_prefix}{start_index + i}"` where `i` is
        the index of the column.

        Parameters
        ----------
        type: str {'column'|'term'}
            Whether to get column names or term names. The main difference is
            that a categorical submatrix counts as one term, but can count as
            multiple columns. Furthermore, matrices created from formulas
            distinguish between columns and terms (c.f. `formulaic` docs).
        missing_prefix: Optional[str], default None
            Prefix to use for columns that do not have a name. If None, then no
            default name is created.
        indices
            The indices used for columns that do not have a name. If `None`,
            then the indices are `list(range(self.shape[1]))`.

        Returns
        -------
        list[Optional[str]]
            Column names.
        """
        pass

    def set_names(self, names: str | list[str | None], type: str = "column"):
        """Set column names.

        Parameters
        ----------
        names: list[Optional[str]]
            Names to set.
        type: str {'column'|'term'}
            Whether to get column names or term names. The main difference is
            that a categorical submatrix counts as one term, but can count as
            multiple columns. Furthermore, matrices created from formulas
            distinguish between columns and terms (c.f. `formulaic` docs).
        """
        pass

    @property
    def column_names(self):
        """Column names of the matrix."""
        return self.get_names(type="column")

    @column_names.setter
    def column_names(self, names: list[str | None]):
        self.set_names(names, type="column")

    @property
    def term_names(self):
        """Term names of the matrix.

        For differences between column names and term names, see `get_names`.
        """
        return self.get_names(type="term")

    @term_names.setter
    def term_names(self, names: list[str | None]):
        self.set_names(names, type="term")

    # Higher priority than numpy arrays, so behavior for funcs like "@" defaults to the
    # behavior of this class
    __array_priority__ = 11


def _one_over_var_inf_to_val(arr: np.ndarray, val: float) -> np.ndarray:
    """
    Return 1/arr unless the values are zeros.

    If values are zeros, return val.
    """
    zeros = np.where(np.abs(arr) < 1e-7)
    with np.errstate(divide="ignore"):
        one_over = 1 / arr
    one_over[zeros] = val
    return one_over
