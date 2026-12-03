import numpy as np


def set_up_rows_or_cols(
    arr: np.ndarray | None, length: int, dtype=np.int32
) -> np.ndarray:
    """Set up rows or columns using input array and input length."""
    if arr is None:
        return np.arange(length, dtype=dtype)
    return np.asarray(arr).astype(dtype)


def prepare_vector(vec) -> np.ndarray:
    """Return `vec` as an array that the compiled kernels can read.

    The kernels take a 1-d vector only in native byte order and read it as one
    contiguous slice, so a 1-d vector that is byte-swapped or strided is copied;
    others are returned as they are. Read-only vectors are fine, because the
    kernels never write to them. Higher-dimensional arrays only get their byte
    order fixed, because they are never handed to a kernel as a whole.
    """
    vec = np.asarray(vec)
    native = vec.dtype.isnative
    if vec.ndim == 1:
        if not (native and vec.flags.c_contiguous):
            vec = np.ascontiguousarray(vec, dtype=vec.dtype.newbyteorder("="))
    elif not native:
        vec = vec.astype(vec.dtype.newbyteorder("="))
    return vec


def as_columns(a: np.ndarray) -> np.ndarray:
    """A 1-D array as a view with one column, a 2-D array as it is."""
    return a[:, np.newaxis] if a.ndim == 1 else a


def add_products_by_column(
    product, vec: np.ndarray, out: np.ndarray | None, axis_len: int, dtype, selected
) -> np.ndarray:
    """Compute a matrix-vector product with a compiled kernel, column by column.

    `product(v, target)` adds the product of the matrix with the 1-D `v` to
    the 1-D `target`, which has an entry per row (matvec) or per column
    (transpose_matvec) of the matrix, `axis_len` in all; the kernels leave
    the entries that are not selected as they are. It is called once per column
    of `vec` (a 1-D `vec` is one column), on `out` itself if that is an
    array of this shape and of the `dtype` of the matrix, on a new one
    otherwise.

    Returns `out` if it is given, else the entries `selected` (`None` for
    all) of the result.
    """
    shape = (axis_len, *vec.shape[1:])
    if out is not None and out.dtype == dtype and out.shape == shape:
        target = out
    else:
        target = np.zeros(shape, dtype, order="F")
    vec_columns, target_columns = as_columns(vec), as_columns(target)
    for k in range(vec_columns.shape[1]):
        product(vec_columns[:, k], target_columns[:, k])
    if out is not None:
        if target is not out:
            out += target
        return out
    if selected is None:
        return target
    return target[set_up_rows_or_cols(selected, axis_len)]


def setup_restrictions(
    shape: tuple[int, int],
    rows: np.ndarray | None,
    cols: np.ndarray | None,
    dtype=np.int32,
) -> tuple[np.ndarray, np.ndarray]:
    """Set up row and column restrictions."""
    rows = set_up_rows_or_cols(rows, shape[0], dtype)
    cols = set_up_rows_or_cols(cols, shape[1], dtype)
    return rows, cols


def _check_out_shape(out: np.ndarray | None, expected_first_dim: int) -> None:
    if out is not None and out.shape[0] != expected_first_dim:
        raise ValueError(
            f"""The first dimension of 'out' must be {expected_first_dim}, but it is
            {out.shape[0]}."""
        )


def check_transpose_matvec_out_shape(mat, out: np.ndarray | None) -> None:
    """Assert that the first dimension of the transpose_matvec output is correct."""
    _check_out_shape(out, mat.shape[1])


def check_matvec_out_shape(mat, out: np.ndarray | None) -> None:
    """Assert that the first dimension of the matvec output is correct."""
    _check_out_shape(out, mat.shape[0])


def check_out_kernel_compatible(out: np.ndarray | None) -> None:
    """Assert that the kernels can accumulate into `out`.

    `out` is written in place, so unlike a vector it cannot be copied.
    """
    if out is not None and not (out.flags.c_contiguous and out.flags.writeable):
        raise ValueError("`out` must be a writeable, C-contiguous array.")


def check_matvec_dimensions(mat, vec: np.ndarray, transpose: bool) -> None:
    """Assert that the dimensions for the matvec operation are compatible."""
    match_dim = 0 if transpose else 1
    if mat.shape[match_dim] != vec.shape[0]:
        raise ValueError(
            f"shapes {mat.shape} and {vec.shape} not aligned: "
            f"{mat.shape[match_dim]} (dim {match_dim}) != {vec.shape[0]} (dim 0)"
        )


def check_sandwich_compatible(mat, d: np.ndarray):
    """Assert that the dimensions and dtypes for the sandwich product are compatible."""
    if mat.shape[0] != d.shape[0]:
        raise ValueError(
            f"shapes {mat.shape} and {d.shape} not aligned: "
            f"{mat.shape[0]} (dim 0) != {d.shape[0]} (dim 0)"
        )
    if not mat.dtype == d.dtype:
        raise TypeError(
            f"""self and d need to be of same dtype, either np.float64
            or np.float32. self is of type {mat.dtype}, while d is of type
            {d.dtype}."""
        )


def _check_indexer(indexer):
    """Check that the indexer is valid, and transform it to a canonical format."""
    if not isinstance(indexer, tuple):
        indexer = (indexer, slice(None, None, None))

    if len(indexer) > 2:
        raise ValueError("More than two indexers are not supported.")

    row_indexer, col_indexer = indexer

    if isinstance(row_indexer, slice):
        if isinstance(col_indexer, slice):
            return row_indexer, col_indexer
        else:
            col_indexer = np.asarray(col_indexer)
            if col_indexer.ndim > 1:
                raise ValueError(
                    "Indexing would result in a matrix with more than 2 dimensions."
                )
            else:
                return row_indexer, col_indexer.reshape(-1)

    elif isinstance(col_indexer, slice):
        row_indexer = np.asarray(row_indexer)
        if row_indexer.ndim > 1:
            raise ValueError(
                "Indexing would result in a matrix with more than 2 dimensions."
            )
        else:
            return row_indexer.reshape(-1), col_indexer

    else:
        row_indexer = np.asarray(row_indexer)
        col_indexer = np.asarray(col_indexer)
        if row_indexer.ndim <= 1 and col_indexer.ndim <= 1:
            return np.ix_(row_indexer.reshape(-1), col_indexer.reshape(-1))
        elif (
            row_indexer.ndim == 2
            and row_indexer.shape[1] == 1
            and col_indexer.ndim == 2
            and col_indexer.shape[0] == 1
        ):
            # support for np.ix_-ed indices
            return row_indexer, col_indexer
        else:
            raise ValueError("This type of indexing is not supported.")
