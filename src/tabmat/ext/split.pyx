import numpy as np

cimport numpy as np
from cython cimport floating, integral
from cython.parallel import prange
from libc.stdlib cimport free, malloc
from libcpp cimport bool
from libcpp.vector cimport vector

from .dense import _check_center


# This is necessary because it's quite difficult to have a dynamic array of
# memoryviews in Cython
# https://stackoverflow.com/questions/56915835/how-to-have-a-list-of-memory-views-in-cython
cdef struct ArrayableMemoryView:
    Py_ssize_t* data
    Py_ssize_t length
ctypedef np.uint8_t uint8
ctypedef np.int8_t int8
ctypedef fused win_integral:
    integral
    long long


cdef extern from "cat_split_helpers.hpp":
    # The C++ kernels take the center of the dense matrix as const F*. It is
    # declared as F* here because older Cython versions (e.g. 3.2) cannot deduce
    # F from a const F*.
    void _sandwich_cat_denseC_fast[Int, F](F*, const int*, Int*, Int, Int*, Int, F*, Int, F*, F*, Int, Int) nogil
    void _sandwich_cat_denseF_fast[Int, F](F*, const int*, Int*, Int, Int*, Int, F*, Int, F*, F*, Int, Int) nogil
    void _sandwich_cat_denseC_complex[Int, F](F*, const int*, Int*, Int, Int*, Int, F*, Int, F*, F*, Int, Int, bool) nogil
    void _sandwich_cat_denseF_complex[Int, F](F*, const int*, Int*, Int, Int*, Int, F*, Int, F*, F*, Int, Int, bool) nogil
    void _sandwich_cat_cat_fast[Int, F](F*, const int*, const int*, Int*, Int, F*, Int, Int)
    void _sandwich_cat_cat_complex[Int, F](F*, const int*, const int*, Int*, Int, F*, Int, Int, bool, bool)


def sandwich_cat_dense(
    const int[:] i_indices,
    int i_ncol,
    const floating[::1] d,
    np.ndarray mat_j,
    int[:] rows,
    int[:] j_cols,
    bool is_c_contiguous,
    bool has_missings,
    bint drop_first,
    dense_center=None
):
    # dense_center (None means none) is subtracted from mat_j as it is read.
    cdef int nj_rows = mat_j.shape[0]
    cdef int nj_cols = mat_j.shape[1]
    cdef int n_active_rows = len(rows)
    cdef int nj_active_cols = len(j_cols)

    cdef const floating[::1] mu = _check_center(
        dense_center, nj_cols, mat_j.dtype, "dense_center"
    )

    cdef floating[:, :] res
    res = np.zeros((i_ncol, nj_active_cols), dtype=mat_j.dtype)
    cdef int res_size = res.size

    if d.shape[0] == 0 or n_active_rows == 0 or nj_active_cols == 0 or i_ncol == 0:
        return np.asarray(res)

    cdef floating* d_p = <floating*>&d[0]
    cdef const int* i_indices_p = &i_indices[0]
    cdef int* rows_p = &rows[0]
    cdef int* j_cols_p = &j_cols[0]

    cdef floating* mat_j_p = <floating*>mat_j.data
    cdef floating* mup = NULL
    if mu is not None:
        mup = <floating*>&mu[0]

    if (not drop_first) and (not has_missings):
        if is_c_contiguous:
            _sandwich_cat_denseC_fast(d_p, i_indices_p, rows_p, n_active_rows, j_cols_p,
                                      nj_active_cols, &res[0, 0], res_size, mat_j_p,
                                      mup, nj_rows, nj_cols)
        else:
            _sandwich_cat_denseF_fast(d_p, i_indices_p, rows_p, n_active_rows, j_cols_p,
                                      nj_active_cols, &res[0, 0], res_size, mat_j_p,
                                      mup, nj_rows, nj_cols)
    else:
        if is_c_contiguous:
            _sandwich_cat_denseC_complex(d_p, i_indices_p, rows_p, n_active_rows, j_cols_p,
                                         nj_active_cols, &res[0, 0], res_size, mat_j_p,
                                         mup, nj_rows, nj_cols, drop_first)
        else:
            _sandwich_cat_denseF_complex(d_p, i_indices_p, rows_p, n_active_rows, j_cols_p,
                                         nj_active_cols, &res[0, 0], res_size, mat_j_p,
                                         mup, nj_rows, nj_cols, drop_first)

    return np.asarray(res)


def sandwich_cat_cat(
    const int[:] i_indices,
    const int[:] j_indices,
    int i_ncol,
    int j_ncol,
    const floating[::1] d,
    int[:] rows,
    dtype,
    bint i_drop_first,
    bint j_drop_first,
    bool i_has_missings,
    bool j_has_missings
):
    """
    (X1.T @ diag(d) @ X2)[i, j] = sum_k X1[k, i] d[k] X2[k, j]
    """
    cdef floating[:, :] res = np.zeros((i_ncol, j_ncol), dtype=dtype)
    cdef int n_rows = len(rows)
    cdef int res_size = res.size

    if i_drop_first or j_drop_first or i_has_missings or j_has_missings:
        _sandwich_cat_cat_complex(<floating*>&d[0], &i_indices[0], &j_indices[0], &rows[0],
                                  n_rows, &res[0, 0], j_ncol, res_size,
                                  i_drop_first, j_drop_first)
    else:
        _sandwich_cat_cat_fast(<floating*>&d[0], &i_indices[0], &j_indices[0], &rows[0],
                               n_rows, &res[0, 0], j_ncol, res_size)

    return np.asarray(res)


def sandwich_cat_sparse(
    const int[:] i_indices,
    const int[::1] out_pos,
    int n_out,
    const floating[:] d,
    const floating[:] A_data,
    const win_integral[:] A_indices,
    const win_integral[:] A_indptr,
    rows,
    const win_integral[:] A_cols,
    bint drop_first,
):
    """X1[:, L_cols].T @ diag(d) @ A[:, A_cols] for a categorical X1 and a CSC A.

    `out_pos` maps each column of X1 (after dropping the first category) to
    its column in the `n_out`-wide output, or to -1 if it is not in `L_cols`.
    Rows outside `rows` (`None` means all rows) are skipped. Missing values
    (negative codes) and the dropped first category are skipped as well. Each
    thread owns whole columns of A, so that no reduction is needed.
    """
    cdef Py_ssize_t n_A_cols = A_cols.shape[0]
    cdef Py_ssize_t n_rows = d.shape[0]
    # Transposed, so that each column of A owns a contiguous row of the output.
    out_T = np.zeros((n_A_cols, n_out), dtype=np.asarray(d).dtype)
    if n_A_cols == 0 or n_out == 0:
        return out_T.T
    cdef floating[:, ::1] out_T_view = out_T

    # The mask counts a repeated row only once, as in the sparse sandwich
    # kernel, so `rows` must not contain duplicates.
    cdef uint8[::1] row_included
    cdef bint restrict_rows = rows is not None and len(rows) < n_rows
    mask = np.ones(1, dtype=np.uint8)
    if restrict_rows:
        mask = np.zeros(n_rows, dtype=np.uint8)
        mask[np.asarray(rows, dtype=np.intp)] = 1
    row_included = mask

    cdef Py_ssize_t Cj, idx
    cdef win_integral j, k
    cdef int i
    for Cj in prange(n_A_cols, nogil=True, schedule="dynamic"):
        j = A_cols[Cj]
        for idx in range(A_indptr[j], A_indptr[j + 1]):
            k = A_indices[idx]
            if restrict_rows and not row_included[k]:
                continue
            i = i_indices[k] - drop_first
            if i < 0:
                continue
            i = out_pos[i]
            if i < 0:
                continue
            out_T_view[Cj, i] += d[k] * A_data[idx]
    return out_T.T


# This seems slower, so not using it for now
def _sandwich_cat_cat_limited_rows_cols(
    const int[:] i_indices,
    const int[:] j_indices,
    int i_ncol,
    int j_ncol,
    floating[:] d,
    int[:] rows,
    int[:] i_cols,
    int[:] j_cols
):
    """
    (X1.T @ diag(d) @ X2)[i, j] = sum_k X1[k, i] d[k] X2[k, j]
    """

    # TODO: support for single-precision d
    # TODO: this is writing an output of the wrong shape; filtering on rows
    # and cols still needs to happen after
    # TODO: Look into sparse matrix multiplication algorithms. Should one or both be csc?

    cdef floating[:, :] res
    res = np.zeros((i_ncol, j_ncol))
    cdef size_t k_idx, k, i, j

    cdef uint8[:] i_col_included = np.zeros(i_ncol, dtype=np.uint8)
    for Ci in range(i_ncol):
        i_col_included[i_cols[Ci]] = 1

    cdef uint8[:] j_col_included = np.zeros(j_ncol, dtype=np.uint8)
    for Ci in range(j_ncol):
        j_col_included[j_cols[Ci]] = 1

    for k_idx in range(len(rows)):
        k = rows[k_idx]
        i = i_indices[k]
        if i_col_included[i]:
            j = j_indices[k]
            if j_col_included[j]:
                res[i, j] += d[k]

    return np.asarray(res)


def split_col_subsets(self, int[:] cols):
    cdef int[:] next_subset_idx = np.zeros(len(self.indices), dtype=np.int32)
    cdef vector[vector[int]] subset_cols_indices
    cdef vector[vector[int]] subset_cols
    cdef vector[int] empty = []

    cdef int j
    cdef int n_matrices = len(self.indices)
    cdef ArrayableMemoryView* indices_arrs = <ArrayableMemoryView*> malloc(
        sizeof(ArrayableMemoryView) * n_matrices
    );
    cdef Py_ssize_t[:] this_idx_view
    for j in range(n_matrices):
        this_idx_view = self.indices[j]
        indices_arrs[j].length = len(this_idx_view)
        if indices_arrs[j].length > 0:
            indices_arrs[j].data = &(this_idx_view[0])
        subset_cols_indices.push_back(empty)
        subset_cols.push_back(empty)

    cdef int i
    cdef int n_cols = cols.shape[0]

    for i in range(n_cols):
        for j in range(n_matrices):

            while (
                next_subset_idx[j] < indices_arrs[j].length
                and indices_arrs[j].data[next_subset_idx[j]] < cols[i]
            ):
                next_subset_idx[j] += 1

            if (
                next_subset_idx[j] < indices_arrs[j].length
                and indices_arrs[j].data[next_subset_idx[j]] == cols[i]
            ):
                subset_cols_indices[j].push_back(i)
                subset_cols[j].push_back(next_subset_idx[j])
                next_subset_idx[j] += 1
                break

    free(indices_arrs)
    return (
        [
            np.array(subset_cols_indices[j], dtype=np.int32)
            for j in range(n_matrices)
        ],
        [
            np.array(subset_cols[j], dtype=np.int32)
            for j in range(n_matrices)
        ],
        n_cols
    )

def is_sorted(win_integral[:] a):
    cdef win_integral* a_ptr = &a[0]
    cdef win_integral i
    for i in range(a.size - 1):
        if a_ptr[i + 1] < a_ptr[i]:
            return False
    return True


cdef extern from "quadratic_helpers.hpp":
    void _row_quadratic_forms[Int, F](
        bool, F*, Py_ssize_t, F*, Int*, Int*, Py_ssize_t,
        const vector[const int*]&, const vector[Py_ssize_t]&, const vector[Py_ssize_t]&,
        double*, Py_ssize_t, Py_ssize_t, double*
    ) nogil


def row_quadratic_forms(
    np.ndarray X,
    const floating[::1] sparse_data,
    const win_integral[::1] sparse_indices,
    const win_integral[::1] sparse_indptr,
    Py_ssize_t n_sparse,
    list codes,
    list first,
    list min_code,
    const double[:, ::1] A,
):
    """x_i' A x_i for each row x_i, see `MatrixBase.row_quadratic_forms`.

    The columns of A are those of the dense `X`, the sparse part (in CSR form) and
    the categoricals, in this order. `X` and `sparse_data` need the same dtype.
    """
    cdef Py_ssize_t n = X.shape[0]
    out = np.zeros(n)
    if n == 0 or A.shape[0] == 0:
        return out

    cdef double[::1] out_view = out
    cdef bool c_order = X.flags["C_CONTIGUOUS"]
    if not (c_order or X.flags["F_CONTIGUOUS"]):
        raise ValueError("The matrix X is not contiguous.")

    cdef floating* data_p = NULL
    cdef win_integral* indices_p = NULL
    if sparse_data.shape[0] > 0:
        data_p = <floating*>&sparse_data[0]
        indices_p = <win_integral*>&sparse_indices[0]

    cdef vector[const int*] codes_p
    cdef vector[Py_ssize_t] first_v = first
    cdef vector[Py_ssize_t] min_code_v = min_code
    cdef const int[::1] code
    for code in codes:
        codes_p.push_back(&code[0])

    cdef Py_ssize_t n_dense = X.shape[1]
    cdef Py_ssize_t p = A.shape[0]
    cdef floating* Xp = <floating*>X.data
    cdef win_integral* indptr_p = <win_integral*>&sparse_indptr[0]
    cdef double* Ap = <double*>&A[0, 0]
    cdef double* outp = &out_view[0]
    with nogil:
        _row_quadratic_forms(
            c_order, Xp, n_dense, data_p, indices_p, indptr_p, n_sparse,
            codes_p, first_v, min_code_v, Ap, p, n, outp
        )
    return out
