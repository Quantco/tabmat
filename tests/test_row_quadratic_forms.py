import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sps

import tabmat as tm

N = 1000  # More than one block of rows, and not a multiple of the block size


def _categorical(rng, n, n_categories, drop_first, missing=False):
    codes = rng.integers(0, n_categories, size=n)
    if missing:
        codes[rng.uniform(size=n) < 0.2] = -1
    categories = [f"c{i}" for i in range(n_categories)]
    return tm.CategoricalMatrix(
        pd.Categorical.from_codes(codes, categories=categories),
        drop_first=drop_first,
        cat_missing_method="zero",
    )


def _matrices(n, order="F", dtype=np.float64, drop_first=False):
    rng = np.random.default_rng(0)
    dense = tm.DenseMatrix(np.asarray(rng.normal(size=(n, 7)), dtype, order=order))
    sparse = tm.SparseMatrix(
        sps.random(n, 5, density=0.2, format="csc", random_state=1, dtype=dtype)
    )
    cat = _categorical(rng, n, 4, drop_first, missing=n > 0)
    cat2 = _categorical(rng, n, 3, drop_first)
    # Columns of the parts are interleaved.
    width = 12 + cat.shape[1] + cat2.shape[1]
    columns = rng.permutation(width)
    splits = np.cumsum([7, 5, cat.shape[1]])
    indices = [np.sort(idx) for idx in np.split(columns, splits)]
    return {
        "dense": dense,
        "sparse": sparse,
        "categorical": cat,
        "categoricals": tm.SplitMatrix([cat, cat2]),
        "sparse_categorical": tm.SplitMatrix([sparse, cat]),
        "split": tm.SplitMatrix([dense, sparse, cat, cat2], indices),
    }


@pytest.mark.filterwarnings("ignore:Matrices do not all have the same dtype")
@pytest.mark.parametrize("drop_first", [True, False])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("kind", list(_matrices(3)))
def test_row_quadratic_forms(kind, order, dtype, drop_first):
    X = _matrices(N, order, dtype, drop_first)[kind]
    A = np.random.default_rng(1).normal(size=(X.shape[1],) * 2)
    expanded = X.toarray().astype(np.float64)
    expected = np.einsum("ij,jk,ik->i", expanded, A, expanded)
    result = X.row_quadratic_forms(A)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected, rtol=1e-11, atol=1e-11)


def test_row_quadratic_forms_64_bit_indices():
    X = _matrices(N)["sparse"]
    csc = X.unpack().copy()
    csc.indices = csc.indices.astype(np.int64)
    csc.indptr = csc.indptr.astype(np.int64)
    A = np.random.default_rng(1).normal(size=(5, 5))
    np.testing.assert_array_equal(
        tm.SparseMatrix(csc).row_quadratic_forms(A), X.row_quadratic_forms(A)
    )


def test_row_quadratic_forms_edge_cases():
    X = tm.DenseMatrix(np.empty((0, 3), order="F"))
    assert X.row_quadratic_forms(np.eye(3)).shape == (0,)
    X = tm.DenseMatrix(np.empty((4, 0), order="F"))
    np.testing.assert_array_equal(X.row_quadratic_forms(np.empty((0, 0))), np.zeros(4))
    with pytest.raises(ValueError, match="A must have shape"):
        tm.DenseMatrix(np.ones((4, 3))).row_quadratic_forms(np.eye(2))
