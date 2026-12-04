import numpy as np
import pytest
import scipy as sp
import scipy.sparse
from scipy.sparse import csc_matrix

from tabmat import CategoricalMatrix, DenseMatrix, SparseMatrix, SplitMatrix
from tabmat.crabmat import dense, sparse
from tabmat.crabmat.dense import sandwich as dense_sandwich
from tabmat.crabmat.sparse import sandwich as sparse_sandwich


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_fast_sandwich_sparse(dtype):
    np.random.seed(123)
    for _ in range(10):
        nrows, ncols = np.random.randint(200, size=2)

        A = simulate_matrix(shape=(nrows, ncols), seed=None, dtype=dtype).tocsc()

        d = np.random.rand(A.shape[0]).astype(dtype)
        true = (A.T.multiply(d)).dot(A).toarray()

        out = sparse_sandwich(
            A,
            A.tocsr(),
            d,
            np.arange(A.shape[0], dtype=np.int32),
            np.arange(A.shape[1], dtype=np.int32),
        )
        np.testing.assert_allclose(true, out, atol=np.sqrt(np.finfo(dtype).eps))


@pytest.mark.skip(reason="too heavy")
def test_fast_sandwich_sparse_large():
    # note that 50000 * 50000 > 2^31 - 1, so this will segfault when we index
    # with 32 bit integers (see GH #160)
    A = simulate_matrix(
        nonzero_frac=1e-8, shape=(50000, 50000), seed=None, dtype=np.float32
    ).tocsc()
    d = np.random.rand(A.shape[0]).astype(np.float32)

    sparse_sandwich(
        A,
        A.tocsr(),
        d,
        np.arange(A.shape[0], dtype=np.int32),
        np.arange(A.shape[1], dtype=np.int32),
    )


def test_fast_sandwich_dense():
    for _ in range(5):
        A = simulate_matrix(shape=np.random.randint(1000, size=2))
        d = np.random.rand(A.shape[0])

        d[np.random.choice(np.arange(A.shape[0]), size=10, replace=False)] = 0.0

        check(A, d, np.arange(A.shape[1], dtype=np.int32))

        cols = np.random.choice(
            np.arange(A.shape[1]), size=np.random.randint(A.shape[1]), replace=False
        ).astype(np.int32)
        check(A, d, cols)


def _assert_close_to(actual, expected, dtype):
    rtol = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=rtol * np.abs(expected).max()
    )


# (3000, 40) splits the rows of X between the threads, (700, 600) has several
# column blocks and splits the rows of out on more than four threads (the rows
# of X on fewer), and (7, 3) only reaches the remainder tiles. The restricted
# variants are smaller; the kernel tests pin which split each shape takes.
@pytest.mark.parametrize("shape", [(3000, 40), (700, 600), (7, 3)])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("restrict", [False, True], ids=["all", "restricted"])
def test_dense_sandwich_center(shape, order, dtype, restrict):
    rng = np.random.default_rng(0)
    n, m = shape
    X = np.array(
        rng.standard_normal(shape) + rng.uniform(-50, 50, m), dtype=dtype, order=order
    )
    d = rng.uniform(0.5, 1.5, n).astype(dtype)
    center = X.astype(np.float64).mean(axis=0)
    rows = np.arange(n, dtype=np.int32)
    cols = np.arange(m, dtype=np.int32)
    if restrict:
        rows = np.sort(rng.choice(n, max(1, n // 2), replace=False)).astype(np.int32)
        cols = rng.permutation(m)[: max(1, m // 3)].astype(np.int32)

    out = dense_sandwich(X, d, rows, cols, center=center)

    Xc = X.astype(np.float64)[np.ix_(rows, cols)] - center[cols]
    _assert_close_to(out, Xc.T @ (d.astype(np.float64)[rows, None] * Xc), dtype)


def test_dense_sandwich_zero_center_matches_uncentered():
    rng = np.random.default_rng(0)
    X = np.asfortranarray(rng.standard_normal((700, 50)))
    d = rng.uniform(0.5, 1.5, 700)
    rows = np.arange(700, dtype=np.int32)
    cols = np.arange(50, dtype=np.int32)
    np.testing.assert_array_equal(
        dense_sandwich(X, d, rows, cols, center=np.zeros(50)),
        dense_sandwich(X, d, rows, cols),
    )


def _centered_kernel_data(order, dtype, n=1200, m=9):
    rng = np.random.default_rng(1)
    B = np.array(
        rng.standard_normal((n, m)) + rng.uniform(-50, 50, m), dtype=dtype, order=order
    )
    d = rng.uniform(0.5, 1.5, n).astype(dtype)
    # In the data's dtype, like the means from standardize. The kernels cast the
    # center to that dtype, so a float64 center would not be the one they use.
    center = B.mean(axis=0, dtype=np.float64).astype(dtype).astype(np.float64)
    rows = np.sort(rng.choice(n, n // 2, replace=False)).astype(np.int32)
    return rng, B, d, center, rows


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_sparse_dense_sandwich_center(order, dtype):
    rng, B, d, center, rows = _centered_kernel_data(order, dtype)
    A = SparseMatrix(
        sp.sparse.random(
            B.shape[0], 7, density=0.3, format="csc", random_state=2
        ).astype(dtype)
    )
    A_cols = np.array([0, 2, 3, 6], dtype=np.int32)
    B_cols = np.array([1, 4, 5, 8], dtype=np.int32)

    out = A.sandwich_dense(B, d, rows, A_cols, B_cols, B_center=center)

    A_dense = A.toarray().astype(np.float64)[np.ix_(rows, A_cols)]
    Bc = B.astype(np.float64)[np.ix_(rows, B_cols)] - center[B_cols]
    _assert_close_to(out, A_dense.T @ (d.astype(np.float64)[rows, None] * Bc), dtype)


@pytest.mark.parametrize(
    "cols",
    [[5, 1, 3], [7, 6, 5, 4, 3, 2, 1, 0], [3, 1, 3], [2, 2], [0, 4, 6]],
    ids=["unsorted", "reversed", "repeated", "only_repeated", "sorted"],
)
def test_sparse_sandwiches_take_columns_in_any_order(cols):
    rng = np.random.default_rng(3)
    X = sp.sparse.random(60, 8, density=0.4, format="csc", random_state=4)
    A = SparseMatrix(X)
    d = rng.uniform(size=60)
    B = rng.normal(size=(60, 5))
    rows = np.arange(0, 60, 2, dtype=np.int32)
    cols = np.array(cols, dtype=np.int32)
    X_sub = X.toarray()[rows][:, cols]

    expected = (X_sub.T * d[rows]) @ X_sub
    np.testing.assert_allclose(A.sandwich(d, rows, cols), expected)
    np.testing.assert_allclose(
        A.sandwich(d, rows, cols), DenseMatrix(X.toarray()).sandwich(d, rows, cols)
    )

    B_cols = cols % B.shape[1]
    out = A.sandwich_dense(B, d, rows, cols, B_cols)
    np.testing.assert_allclose(out, (X_sub.T * d[rows]) @ B[rows][:, B_cols])


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "kind", ["plain", "drop_first", "missing"], ids=["fast", "drop_first", "missing"]
)
def test_categorical_dense_sandwich_center(order, dtype, kind):
    rng, B, d, center, rows = _centered_kernel_data(order, dtype)
    levels = rng.choice(list("abcd"), B.shape[0]).astype(object)
    if kind == "missing":
        levels[rng.random(B.shape[0]) < 0.1] = None
    cat = CategoricalMatrix(
        levels,
        drop_first=kind == "drop_first",
        cat_missing_method="zero" if kind == "missing" else "fail",
        dtype=dtype,
    )
    B_cols = np.array([0, 3, 4, 7], dtype=np.int32)

    out = cat._cross_dense(B, d, rows, None, B_cols, dense_center=center)

    A_dense = cat.toarray().astype(np.float64)[rows]
    Bc = B.astype(np.float64)[np.ix_(rows, B_cols)] - center[B_cols]
    _assert_close_to(out, A_dense.T @ (d.astype(np.float64)[rows, None] * Bc), dtype)


def _dense_product(kernel, X, v, rows=None, cols=None, center=None):
    """The selected entries of what a dense product kernel adds to zeros."""
    transpose = kernel is dense.transpose_matvec
    out = np.zeros(X.shape[1] if transpose else X.shape[0], dtype=X.dtype)
    kernel(X, v, out, rows, cols, center)
    selected = cols if transpose else rows
    untouched = np.ones(len(out), dtype=bool)
    if selected is not None:
        untouched[selected] = False
        assert not out[untouched].any()
        return out[selected]
    return out


def dense_matvec(X, v, rows=None, cols=None, center=None):
    return _dense_product(dense.matvec, X, v, rows, cols, center)


def dense_transpose_matvec(X, v, rows=None, cols=None, center=None):
    return _dense_product(dense.transpose_matvec, X, v, rows, cols, center)


# (120000, 40) runs in parallel with every restriction (more than a million
# selected entries) and the others serially; widths 9 and 3 also exercise the
# scalar remainders of the vectorized loops. None selects all rows or columns,
# which the kernels vectorize along.
@pytest.mark.parametrize("shape", [(120000, 40), (1200, 9), (7, 3)])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("restrict", ["none", "rows", "cols", "both"])
@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
def test_dense_matvec_center(shape, order, dtype, restrict, transpose):
    rng = np.random.default_rng(1)
    n, m = shape
    X = np.array(
        rng.standard_normal(shape) + rng.uniform(-50, 50, m), dtype=dtype, order=order
    )
    center = X.mean(axis=0, dtype=np.float64).astype(dtype).astype(np.float64)
    rows = cols = None
    if restrict in ("rows", "both"):
        rows = np.sort(rng.choice(n, max(1, n // 2), replace=False)).astype(np.int32)
    if restrict in ("cols", "both"):
        cols = rng.permutation(m)[: max(1, m // 2)].astype(np.int32)
    v = rng.standard_normal(n if transpose else m).astype(dtype)

    out = (dense_transpose_matvec if transpose else dense_matvec)(
        X, v, rows, cols, center
    )

    r = np.arange(n) if rows is None else rows
    c = np.arange(m) if cols is None else cols
    Xc = X.astype(np.float64)[np.ix_(r, c)] - center[c]
    v64 = v.astype(np.float64)
    _assert_close_to(out, Xc.T @ v64[r] if transpose else Xc @ v64[c], dtype)


@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
@pytest.mark.parametrize("restrict", [False, True])
@pytest.mark.parametrize("centered", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
def test_dense_product_promotes_like_numpy(transpose, restrict, centered, with_out):
    # A float32 matrix times a float64 vector is a float64 product, whether or
    # not the product is restricted or centered: the kernels, which compute in
    # the dtype of the matrix, are not used for it.
    rng = np.random.default_rng(3)
    n, m = 60, 7
    X = rng.standard_normal((n, m)).astype(np.float32)
    mat = DenseMatrix(X)
    v = rng.standard_normal(n if transpose else m)
    center = X.mean(axis=0, dtype=np.float64) if centered else None
    rows = np.arange(0, n, 2) if restrict and transpose else None
    cols = np.array([5, 0, 3]) if restrict else None
    out = np.zeros(m if transpose else n) if with_out else None

    if transpose:
        res = mat._centered_transpose_matvec(v, center, rows, cols, out)
    else:
        res = mat._centered_matvec(v, center, cols, out)

    r = np.arange(n) if rows is None else rows
    c = np.arange(m) if cols is None else cols
    Xc = X.astype(np.float64)[np.ix_(r, c)] - (0 if center is None else center[c])
    expected = Xc.T @ v[r] if transpose else Xc @ v[c]
    if with_out and transpose:
        res = res[c]
    assert res.dtype == np.float64
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
@pytest.mark.parametrize("n_vectors", [None, 3])
@pytest.mark.parametrize("out_kind", ["F", "C", "strided", "other_dtype"])
def test_dense_product_adds_to_out_of_any_layout(transpose, n_vectors, out_kind):
    # A centered product goes through the kernels for a 1-D and a 2-D vector.
    # They add to `out` in place whatever its layout, and to a buffer that
    # is then added to `out` when its dtype is not the matrix's.
    rng = np.random.default_rng(4)
    n, m = 50, 6
    X = rng.standard_normal((n, m)).astype(np.float32)
    mat = DenseMatrix(X)
    center = X.mean(axis=0, dtype=np.float64)
    cols = np.array([4, 0, 3])
    rows = np.arange(0, n, 3) if transpose else None
    length, axis = (n, m) if transpose else (m, n)
    shape = (length,) if n_vectors is None else (length, n_vectors)
    v = rng.standard_normal(shape).astype(np.float32)
    out_shape = (axis,) + shape[1:]
    if out_kind == "strided":
        out = rng.standard_normal((2 * axis,) + shape[1:]).astype(np.float32)[::2]
    else:
        other = out_kind == "other_dtype"
        dtype, order = (np.float64, "F") if other else (np.float32, out_kind)
        out = np.array(rng.standard_normal(out_shape), dtype=dtype, order=order)
    before = out.astype(np.float64)

    if transpose:
        res = mat._centered_transpose_matvec(v, center, rows, cols, out)
    else:
        res = mat._centered_matvec(v, center, cols, out)

    Xc = X.astype(np.float64) - center.astype(np.float32)
    expected = before.copy()
    if transpose:
        expected[cols] += Xc[np.ix_(rows, cols)].T @ v.astype(np.float64)[rows]
    else:
        expected += Xc[:, cols] @ v.astype(np.float64)[cols]
    assert res is out
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("restrict_rows", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("n_vectors", [None, 3])
@pytest.mark.parametrize("centered", [False, True])
def test_dense_transpose_matvec_adds_repeated_cols_once(
    dtype, restrict_rows, with_out, n_vectors, centered
):
    # A column listed more than once gets its product once, like numpy's
    # `out[cols] += res`, and the result without `out` has it at every
    # position that lists it.
    rng = np.random.default_rng(11)
    n, m = 40, 5
    X = rng.standard_normal((n, m)).astype(dtype)
    mat = DenseMatrix(X)
    center = X.mean(axis=0) if centered else np.zeros(m, dtype)
    rows = np.arange(1, n, 3) if restrict_rows else None
    cols = np.array([2, 0, 2, 4, 0, 2])
    shape = (n,) if n_vectors is None else (n, n_vectors)
    v = rng.standard_normal(shape).astype(dtype)
    out = rng.standard_normal((m,) + shape[1:]).astype(dtype) if with_out else None
    before = None if out is None else out.astype(np.float64)

    if centered:
        res = mat._centered_transpose_matvec(v, center, rows, cols, out)
    else:
        res = mat.transpose_matvec(v, rows, cols, out)

    r = np.arange(n) if rows is None else rows
    Xc = X.astype(np.float64) - center
    product = Xc[np.ix_(r, cols)].T @ v.astype(np.float64)[r]
    if out is None:
        expected = product
    else:
        assert res is out
        expected = before.copy()
        expected[cols] += product
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(res, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
def test_dense_kernels_add_at_repeated_indices_once(dtype, transpose):
    # The kernels add to the listed entries of `out` as numpy's
    # `out[listed] += res` does, also for the rows of `matvec`.
    rng = np.random.default_rng(12)
    X = rng.standard_normal((7, 5)).astype(dtype)
    listed = np.array([4, 1, 4, 0, 4], dtype=np.int32)
    v = rng.standard_normal(X.shape[0] if transpose else X.shape[1]).astype(dtype)
    out = rng.standard_normal(X.shape[1] if transpose else X.shape[0]).astype(dtype)
    expected = out.astype(np.float64)
    X64, v64 = X.astype(np.float64), v.astype(np.float64)
    if transpose:
        dense.transpose_matvec(X, v, out, cols=listed)
        expected[listed] += X64[:, listed].T @ v64
    else:
        dense.matvec(X, v, out, rows=listed)
        expected[listed] += X64[listed] @ v64
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)


def test_dense_kernels_reject_a_vector_of_another_dtype():
    X = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(TypeError, match="dtype of the matrix"):
        dense.matvec(X, np.ones(3), np.zeros(4, dtype=np.float32))
    with pytest.raises(TypeError, match="dtype of the matrix"):
        dense.transpose_matvec(X, np.ones(4), np.zeros(3, dtype=np.float32))
    with pytest.raises(TypeError, match="dtype of the matrix"):
        dense_sandwich(X, np.ones(4))


@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
@pytest.mark.parametrize("vec_dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("n_vectors", [None, 1, 3])
@pytest.mark.parametrize("restrict", [False, True])
def test_sparse_product_promotes_like_scipy(transpose, vec_dtype, n_vectors, restrict):
    # A vector of the matrix's dtype goes through the kernels, one column at
    # a time; any other through scipy, which promotes.
    rng = np.random.default_rng(6)
    n, m = 60, 7
    A = sp.sparse.random(n, m, density=0.3, format="csc", random_state=rng)
    A = A.astype(np.float32)
    mat = SparseMatrix(A)
    rows = np.arange(1, n, 2) if restrict and transpose else None
    cols = np.array([5, 0, 3]) if restrict else None
    length = n if transpose else m
    shape = (length,) if n_vectors is None else (length, n_vectors)
    v = (rng.standard_normal(shape) * 4).astype(vec_dtype)

    if transpose:
        res = mat.transpose_matvec(v, rows, cols)
    else:
        res = mat.matvec(v, cols)

    r = np.arange(n) if rows is None else rows
    c = np.arange(m) if cols is None else cols
    subset = A[np.ix_(r, c)]
    expected = subset.T @ v[r] if transpose else subset @ v[c]
    assert res.dtype == expected.dtype
    assert res.shape == expected.shape
    np.testing.assert_allclose(res, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
@pytest.mark.parametrize("n_vectors", [None, 3])
@pytest.mark.parametrize("out_kind", ["F", "C", "strided", "other_dtype"])
def test_sparse_product_adds_to_out_of_any_layout(transpose, n_vectors, out_kind):
    rng = np.random.default_rng(8)
    n, m = 50, 6
    A = sp.sparse.random(n, m, density=0.4, format="csc", random_state=rng)
    A = A.astype(np.float32)
    mat = SparseMatrix(A)
    cols = np.array([4, 0, 3])
    rows = np.arange(0, n, 3) if transpose else None
    length, axis = (n, m) if transpose else (m, n)
    shape = (length,) if n_vectors is None else (length, n_vectors)
    v = rng.standard_normal(shape).astype(np.float32)
    out_shape = (axis,) + shape[1:]
    if out_kind == "strided":
        out = rng.standard_normal((2 * axis,) + shape[1:]).astype(np.float32)[::2]
    else:
        other = out_kind == "other_dtype"
        dtype, order = (np.float64, "F") if other else (np.float32, out_kind)
        out = np.array(rng.standard_normal(out_shape), dtype=dtype, order=order)
    before = out.astype(np.float64)

    if transpose:
        res = mat.transpose_matvec(v, rows, cols, out)
    else:
        res = mat.matvec(v, cols, out)

    dense_A = A.toarray().astype(np.float64)
    expected = before.copy()
    if transpose:
        expected[cols] += dense_A[np.ix_(rows, cols)].T @ v.astype(np.float64)[rows]
    else:
        expected += dense_A[:, cols] @ v.astype(np.float64)[cols]
    assert res is out
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_sparse_transpose_matvec_follows_the_order_of_all_cols():
    rng = np.random.default_rng(9)
    A = sp.sparse.random(40, 5, density=0.5, format="csc", random_state=rng)
    mat = SparseMatrix(A)
    cols = np.array([3, 1, 4, 0, 2])
    v = rng.standard_normal(40)
    np.testing.assert_allclose(mat.transpose_matvec(v, cols=cols), (A.T @ v)[cols])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("restrict_rows", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
@pytest.mark.parametrize("n_vectors", [None, 3])
def test_sparse_transpose_matvec_adds_repeated_cols_once(
    dtype, restrict_rows, with_out, n_vectors
):
    # A column listed more than once gets its product once, like numpy's
    # `out[cols] += res`, and the result without `out` has it at every
    # position that lists it.
    rng = np.random.default_rng(13)
    n, m = 40, 5
    A = sp.sparse.random(n, m, density=0.5, format="csc", random_state=rng)
    A = A.astype(dtype)
    rows = np.arange(1, n, 3) if restrict_rows else None
    cols = np.array([2, 0, 2, 4, 0, 2])
    shape = (n,) if n_vectors is None else (n, n_vectors)
    v = rng.standard_normal(shape).astype(dtype)
    out = rng.standard_normal((m,) + shape[1:]).astype(dtype) if with_out else None
    before = None if out is None else out.astype(np.float64)

    res = SparseMatrix(A).transpose_matvec(v, rows, cols, out)

    r = np.arange(n) if rows is None else rows
    X = A.toarray().astype(np.float64)
    product = X[np.ix_(r, cols)].T @ v.astype(np.float64)[r]
    if out is None:
        expected = product
    else:
        assert res is out
        expected = before.copy()
        expected[cols] += product
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(res, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("transpose", [False, True], ids=["matvec", "transpose_matvec"])
def test_sparse_kernels_add_at_repeated_indices_once(dtype, transpose):
    # The kernels add to the listed entries of `out` as numpy's
    # `out[listed] += res` does, also for the rows of `matvec`.
    rng = np.random.default_rng(14)
    A = sp.sparse.random(7, 5, density=0.6, format="csr", random_state=rng)
    A = A.astype(dtype)
    listed = np.array([4, 1, 4, 0, 4], dtype=np.int32)
    v = rng.standard_normal(A.shape[0] if transpose else A.shape[1]).astype(dtype)
    out = rng.standard_normal(A.shape[1] if transpose else A.shape[0]).astype(dtype)
    expected = out.astype(np.float64)
    X, v64 = A.toarray().astype(np.float64), v.astype(np.float64)
    if transpose:
        sparse.transpose_matvec(A.tocsc(), v, out, cols=listed)
        expected[listed] += X[:, listed].T @ v64
    else:
        sparse.matvec(A, v, out, rows=listed)
        expected[listed] += X[listed] @ v64
    tol = 1e-5 if dtype == np.float32 else 1e-12
    np.testing.assert_allclose(out, expected, rtol=tol, atol=tol)


def test_sparse_kernels_reject_a_vector_of_another_dtype():
    X = sp.sparse.random(4, 3, density=0.5, format="csr", dtype=np.float32)
    with pytest.raises(TypeError, match="dtype of the matrix"):
        sparse.matvec(X, np.ones(3), np.zeros(4, dtype=np.float32))
    with pytest.raises(TypeError, match="dtype of the matrix"):
        sparse.transpose_matvec(X.tocsc(), np.ones(4), np.zeros(3, dtype=np.float32))
    with pytest.raises(TypeError, match="dtype of the matrix"):
        sparse_sandwich(X.tocsc(), X, np.ones(4))


def test_centered_kernels_zero_center_match_uncentered():
    rng, B, d, _, rows = _centered_kernel_data("F", np.float64)
    zeros = np.zeros(B.shape[1])
    all_cols = np.arange(B.shape[1], dtype=np.int32)
    A = SparseMatrix(sp.sparse.random(B.shape[0], 4, density=0.3, format="csc"))
    cat = CategoricalMatrix(rng.choice(list("abc"), B.shape[0]))
    # These kernels add up per-thread results atomically, in varying order, so
    # even two identical calls can differ in the last bit.
    np.testing.assert_allclose(
        A.sandwich_dense(B, d, rows, None, None, B_center=zeros),
        A.sandwich_dense(B, d, rows, None, None),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        cat._cross_dense(B, d, rows, None, None, dense_center=zeros),
        cat._cross_dense(B, d, rows, None, None),
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        dense_transpose_matvec(B, d, rows, all_cols, center=zeros),
        dense_transpose_matvec(B, d, rows, all_cols),
        rtol=1e-13,
    )
    np.testing.assert_array_equal(
        dense_matvec(B, d[: B.shape[1]], center=zeros),
        dense_matvec(B, d[: B.shape[1]]),
    )


def test_dense_sandwich_center_wrong_length():
    X = np.ones((10, 3))
    with pytest.raises(ValueError, match="center must have length 3"):
        dense_sandwich(
            X,
            np.ones(10),
            np.arange(10, dtype=np.int32),
            np.arange(3, dtype=np.int32),
            center=np.zeros(2),
        )


def test_dense_sandwich_on_non_contiguous():
    """Non-regression test for #208

    DenseMatrix now automatically ensures arrays are contiguous,
    so non-contiguous inputs are automatically copied and made contiguous.
    """
    rng = np.random.default_rng(seed=123)
    X = rng.standard_normal(size=(100, 20))

    # Column slicing creates a non-contiguous array, but DenseMatrix
    # automatically makes it contiguous (copying only if necessary).
    non_contiguous_array = X[:, :10]
    assert not non_contiguous_array.flags["C_CONTIGUOUS"]
    assert not non_contiguous_array.flags["F_CONTIGUOUS"]

    with pytest.warns(UserWarning, match="not contiguous"):
        Xd = DenseMatrix(non_contiguous_array)
    # The internal array should now be contiguous
    assert Xd.A.flags["C_CONTIGUOUS"] or Xd.A.flags["F_CONTIGUOUS"]

    Xs = SparseMatrix(csc_matrix(X[:, 10:]))
    Xm = SplitMatrix([Xd, Xs])

    # The sandwich product should work without problem
    result = Xm.sandwich(np.ones(X.shape[0]))
    assert result is not None


def check(A, d, cols):
    Asub = A[:, cols]
    true = (Asub.T.multiply(d)).dot(Asub).toarray()
    nonzero = np.where(np.abs(d) > 1e-14)[0].astype(np.int32)
    out = dense_sandwich(np.asfortranarray(A.toarray()), d, nonzero, cols)
    np.testing.assert_allclose(true, out, atol=np.sqrt(np.finfo(np.float64).eps))


def simulate_matrix(nonzero_frac=0.05, shape=(100, 50), seed=0, dtype=np.float64):
    if seed is not None:
        np.random.seed(seed)
    nnz = int(np.prod(shape) * nonzero_frac)
    row_index = np.random.randint(shape[0], size=nnz)
    col_index = np.random.randint(shape[1], size=nnz)
    A = sp.sparse.csr_matrix(
        (np.random.randn(nnz).astype(dtype), (row_index, col_index)), shape
    )
    return A


@pytest.mark.skip(reason="too heavy")
@pytest.mark.parametrize("order", ["C", "F"])
def test_fast_sandwich_dense_large(order):
    # this will segfault when we index with 32 bit integers (see GH #270)
    ii32 = np.iinfo(np.int32)
    K = 1000
    N = ii32.max // (K - 1) + 1  # to make sure we overflow
    rng = np.random.default_rng(seed=12345)
    A = DenseMatrix(
        np.ndarray(buffer=rng.random(N * K), dtype=float, shape=[N, K], order=order)
    )
    d = np.random.rand(A.shape[0])
    A.sandwich(d)
