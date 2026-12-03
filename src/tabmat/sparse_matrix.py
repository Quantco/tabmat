import numpy as np
from scipy import sparse as sps

from .crabmat.sparse import (
    csr_dense_sandwich,
    sparse_sandwich,
    transpose_square_dot_weights,
)
from .crabmat.sparse import matvec as sparse_matvec
from .crabmat.sparse import transpose_matvec as sparse_transpose_matvec
from .matrix_base import MatrixBase
from .util import (
    _check_indexer,
    as_columns,
    check_matvec_dimensions,
    check_matvec_out_shape,
    check_sandwich_compatible,
    check_transpose_matvec_out_shape,
    prepare_vector,
    set_up_rows_or_cols,
    setup_restrictions,
)


class SparseMatrix(MatrixBase):
    """
    A scipy.sparse csc matrix subclass that allows such objects to conform
    to the `MatrixBase` interface.

    SparseMatrix is instantiated in the same way as scipy.sparse.csc_matrix.
    """

    def __init__(
        self,
        input_array,
        shape=None,
        dtype=None,
        copy=False,
        column_names=None,
        term_names=None,
    ):
        if isinstance(input_array, np.ndarray):
            if input_array.ndim == 1:
                input_array = input_array.reshape(-1, 1)
            elif input_array.ndim > 2:
                raise ValueError("Input array must be 1- or 2-dimensional")

        self._array = sps.csc_matrix(input_array, shape, dtype, copy)
        # The kernels read these arrays through pointers, so they must be contiguous
        # and in native byte order. scipy keeps strided or byte-swapped arrays.
        for name in ("data", "indices", "indptr"):
            arr = getattr(self._array, name)
            if not (arr.dtype.isnative and arr.flags.c_contiguous):
                setattr(
                    self._array,
                    name,
                    np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("=")),
                )

        self.idx_dtype = max(self._array.indices.dtype, self._array.indptr.dtype)
        if self._array.indices.dtype != self.idx_dtype:
            self._array.indices = self._array.indices.astype(self.idx_dtype)
        if self._array.indptr.dtype != self.idx_dtype:
            self._array.indptr = self._array.indptr.astype(self.idx_dtype)
        assert self.indices.dtype == self.idx_dtype

        if not self._array.has_sorted_indices:
            if not (
                self._array.data.flags.writeable and self._array.indices.flags.writeable
            ):
                # Read-only input, e.g. from a pandas DataFrame with copy-on-write.
                self._array = self._array.copy()
            self._array.sort_indices()
        self._array_csr = None

        if column_names is not None:
            if len(column_names) != self.shape[1]:
                raise ValueError(
                    f"Expected {self.shape[1]} column names, got {len(column_names)}"
                )
            self._colnames = column_names
        else:
            self._colnames = [None] * self.shape[1]

        if term_names is not None:
            if len(term_names) != self.shape[1]:
                raise ValueError(
                    f"Expected {self.shape[1]} term names, got {len(term_names)}"
                )
            self._terms = term_names
        else:
            self._terms = self._colnames

    def __getitem__(self, key):
        row, col = _check_indexer(key)
        colnames = np.array(self.column_names)[col].ravel().tolist()
        terms = np.array(self.term_names)[col].ravel().tolist()

        return type(self)(
            self._array.__getitem__((row, col)), column_names=colnames, term_names=terms
        )

    def __matmul__(self, other):
        return self._array.__matmul__(other)

    def __rmatmul__(self, other):
        return self._array.__rmatmul__(other)

    __array_ufunc__ = None

    @property
    def shape(self):  # type: ignore
        """Tuple of array dimensions."""
        return self._array.shape

    @property
    def ndim(self):  # type: ignore
        """Number of array dimensions."""  # noqa: D401
        return self._array.ndim

    @property
    def dtype(self):  # type: ignore
        """Data-type of the array’s elements."""  # noqa: D401
        return self._array.dtype

    @property
    def indices(self):
        """Indices of the matrix."""  # noqa: D401
        return self._array.indices

    @property
    def indptr(self):
        """Indptr of the matrix."""  # noqa: D401
        return self._array.indptr

    @property
    def data(self):
        """Data of the matrix."""  # noqa: D401
        return self._array.data

    @property
    def array_csc(self):
        """Return the CSC representation of the matrix."""
        return self._array

    @property
    def array_csr(self):
        """Cache the CSR representation of the matrix."""
        if self._array_csr is None:
            self._array_csr = self._array.tocsr(copy=False)
            if self._array_csr.indices.dtype != self.idx_dtype:
                self._array_csr.indices = self._array_csr.indices.astype(self.idx_dtype)
            if self._array_csr.indptr.dtype != self.idx_dtype:
                self._array_csr.indptr = self._array_csr.indptr.astype(self.idx_dtype)

        return self._array_csr

    def tocsc(self, copy=False):
        """Return the matrix in CSC format."""
        return self._array.tocsc(copy=copy)

    def transpose(self):
        """Returns a view of the array with axes transposed."""  # noqa: D401
        return type(self)(self._array.T)

    T = property(transpose)

    def getcol(self, i):
        """Return matrix column at specified index."""
        return type(self)(
            self._array.getcol(i),
            column_names=[self.column_names[i]],
            term_names=[self.term_names[i]],
        )

    def unpack(self):
        """Return the underlying scipy.sparse.csc_matrix."""
        return self._array

    def toarray(self):
        """Return a dense ndarray representation of the matrix."""
        return self._array.toarray()

    def dot(self, other):
        """Return the dot product as a scipy sparse matrix."""
        return self._array.dot(other)

    def sandwich(
        self,
        d: np.ndarray,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
    ) -> np.ndarray:
        """Perform a sandwich product: X.T @ diag(d) @ X."""
        d = prepare_vector(d)
        check_sandwich_compatible(self, d)
        # None selects everything. NOTE: We assume that rows are unique: the
        # kernel takes any array that lists all of them as no restriction.
        if rows is not None:
            rows = set_up_rows_or_cols(rows, self.shape[0])
        if cols is not None:
            cols = set_up_rows_or_cols(cols, self.shape[1])
        return sparse_sandwich(self, self.array_csr, d, rows, cols)

    def _cross_sandwich(
        self,
        other: MatrixBase,
        d: np.ndarray,
        rows: np.ndarray | None,
        L_cols: np.ndarray | None = None,
        R_cols: np.ndarray | None = None,
        dense_center: np.ndarray | None = None,
    ):
        """Perform a sandwich product: X.T @ diag(d) @ Y.

        If `other` is dense, `dense_center` centers it, see
        [`sandwich_dense`][tabmat.SparseMatrix.sandwich_dense].
        """
        from .categorical_matrix import CategoricalMatrix
        from .dense_matrix import DenseMatrix

        if isinstance(other, DenseMatrix):
            return self.sandwich_dense(
                other._array, d, rows, L_cols, R_cols, B_center=dense_center
            )

        if isinstance(other, CategoricalMatrix):
            return other._cross_sandwich(self, d, rows, R_cols, L_cols).T
        raise TypeError

    def sandwich_dense(
        self,
        B: np.ndarray,
        d: np.ndarray,
        rows: np.ndarray | None,
        L_cols: np.ndarray | None,
        R_cols: np.ndarray | None,
        B_center: np.ndarray | None = None,
    ) -> np.ndarray:
        """Perform a sandwich product: self.T @ diag(d) @ B.

        If `B_center` (one value per column of `B`) is given, compute
        `self.T @ diag(d) @ (B - B_center)` instead, centering `B` in the kernel.
        """
        d = prepare_vector(d)

        if self.dtype != d.dtype or B.dtype != d.dtype:
            raise TypeError(
                f"""self, B and d all need to be of same dtype, either
                np.float64 or np.float32. This matrix is of type {self.dtype},
                B is of type {B.dtype}, while d is of type {d.dtype}."""
            )
        if rows is not None:
            rows = set_up_rows_or_cols(rows, self.shape[0])
        if L_cols is not None:
            L_cols = set_up_rows_or_cols(L_cols, self.shape[1])
        if R_cols is not None:
            R_cols = set_up_rows_or_cols(R_cols, B.shape[1])
        return csr_dense_sandwich(
            self.array_csr, B, d, rows, L_cols, R_cols, B_center=B_center
        )

    def _matvec_helper(
        self,
        vec: list | np.ndarray,
        rows: np.ndarray | None,
        cols: np.ndarray | None,
        out: np.ndarray | None,
        transpose: bool,
    ):
        vec = prepare_vector(vec)
        check_matvec_dimensions(self, vec, transpose)

        # NOTE: We assume that rows and cols are unique. All rows in any order
        # give the same result, but the order of cols is the output order of
        # transpose_matvec, so only the identity counts as unrestricted.
        unrestricted_rows = rows is None or len(rows) == self.shape[0]
        unrestricted_cols = cols is None or np.array_equal(
            cols, np.arange(self.shape[1])
        )

        if vec.dtype != self.dtype:
            # The kernels compute in the dtype of the matrix and take a vector
            # of that dtype. Any other vector goes through scipy, which
            # promotes.
            if unrestricted_rows and unrestricted_cols:
                subset, vec_part = self._array, vec
            else:
                all_rows, all_cols = setup_restrictions(self.shape, rows, cols)
                subset = self._array[np.ix_(all_rows, all_cols)]
                vec_part = vec[all_rows] if transpose else vec[all_cols]
            res = subset.T @ vec_part if transpose else subset @ vec_part
            if out is None:
                return res
            if transpose and not unrestricted_cols:
                out[set_up_rows_or_cols(cols, self.shape[1])] += res
            else:
                # Note that matvec currently always uses all rows.
                out += res
            return out

        kernel_rows = None if rows is None else set_up_rows_or_cols(rows, self.shape[0])
        kernel_cols = (
            None if unrestricted_cols else set_up_rows_or_cols(cols, self.shape[1])
        )
        if transpose:
            fast_fnc, X = sparse_transpose_matvec, self.array_csc
        else:
            fast_fnc, X = sparse_matvec, self.array_csr
        # The kernels add to an array with an entry per row (matvec) or per
        # column (transpose_matvec) of the matrix: `out` itself if it is
        # one, a new one otherwise. One call per column of `vec`; a 1-D
        # `vec` is one column.
        axis_len = self.shape[1] if transpose else self.shape[0]
        shape = (axis_len, *vec.shape[1:])
        in_place = out is not None and out.dtype == self.dtype and out.shape == shape
        target = out if in_place else np.zeros(shape, self.dtype, order="F")
        vec_columns, target_columns = as_columns(vec), as_columns(target)
        for k in range(vec_columns.shape[1]):
            fast_fnc(
                X, vec_columns[:, k], target_columns[:, k], kernel_rows, kernel_cols
            )
        if out is not None:
            if not in_place:
                out += target
            return out
        # Without `out`, the result has the selected entries only.
        selected = kernel_cols if transpose else kernel_rows
        return target if selected is None else target[selected]

    def matvec(
        self, vec, cols: np.ndarray | None = None, out: np.ndarray | None = None
    ):
        """Perform self[:, cols] @ other[cols]."""
        check_matvec_out_shape(self, out)
        return self._matvec_helper(vec, None, cols, out, False)

    def transpose_matvec(
        self,
        vec: np.ndarray | list,
        rows: np.ndarray | None = None,
        cols: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Perform: self[rows, cols].T @ vec[rows]."""
        check_transpose_matvec_out_shape(self, out)
        return self._matvec_helper(vec, rows, cols, out, True)

    def _get_col_stds(self, weights: np.ndarray, col_means: np.ndarray) -> np.ndarray:
        """Get standard deviations of columns."""
        sqrt_arg = (
            transpose_square_dot_weights(
                self._array.data, self._array.indices, self._array.indptr, weights
            )
            - col_means**2
        )
        # Minor floating point errors above can result in a very slightly
        # negative sqrt_arg (e.g. -5e-16). We just set those values equal to
        # zero.
        sqrt_arg[sqrt_arg < 0] = 0
        return np.sqrt(sqrt_arg)

    def astype(self, dtype, order="K", casting="unsafe", copy=True):
        """Return SparseMatrix cast to new type."""
        return type(self)(self._array.astype(dtype, casting, copy))

    def multiply(self, other):
        """Element-wise multiplication.

        See `scipy.sparse.csc_matrix.multiply`. The method is taken almost directly
        from the parent class except that `other` is assumed to be a vector of size
        `self.shape[0]`.
        """
        if np.asanyarray(other).ndim == 1:
            return type(self)(
                self._array.multiply(other[:, np.newaxis]),
                column_names=self.column_names,
                term_names=self.term_names,
            )
        return type(self)(
            self._array.multiply(other),
            column_names=self.column_names,
            term_names=self.term_names,
        )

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
        if type == "column":
            names = np.array(self._colnames)
        elif type == "term":
            names = np.array(self._terms)
        else:
            raise ValueError(f"Type must be 'column' or 'term', got {type}")

        if indices is None:
            indices = list(range(len(self._colnames)))

        if missing_prefix is not None:
            default_names = np.array([f"{missing_prefix}{i}" for i in indices])
            names[names == None] = default_names[names == None]  # noqa: E711

        return names.tolist()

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
        if isinstance(names, str):
            names = [names]

        if len(names) != self.shape[1]:
            raise ValueError(f"Length of names must be {self.shape[1]}")

        if type == "column":
            self._colnames = names
        elif type == "term":
            self._terms = names
        else:
            raise ValueError(f"Type must be 'column' or 'term', got {type}")
