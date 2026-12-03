//! Python bindings of the categorical kernels, exposed as the submodule
//! `tabmat.crabmat.categorical`; the kernels themselves are in
//! `kernels/categorical.rs`.
//!
//! A categorical matrix is passed as its `indices`: one category per row
//! (`-1` for a missing value). Every product takes `drop_first` (the first
//! category is the dropped reference level: the categories are shifted down
//! by one) and `has_missings` (some rows have no category); either selects
//! the kernel that checks for and skips such rows, the plain kernel has no
//! check at all.
//!
//! The cross products with a dense matrix (`sandwich_cat_dense`), with
//! another categorical matrix (`sandwich_cat_cat`) and with a sparse matrix
//! (`sandwich_cat_sparse`), the off-diagonal blocks of a `tabmat.SplitMatrix`
//! sandwich, take the vector `d` in the dtype of the call, rows and columns
//! as `int32` arrays (`None` for all), and return a new array.

use numpy::{
    Complex32, Complex64, IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::boundary::{
    exact_vector, for_float, for_index, ro_slice, rw_array, vector, with_dtype, with_may_skip,
    with_rw_slice, Arg,
};
use crate::kernels::categorical as kernels;
use crate::kernels::{Centered, Indices};
use crate::sparse::{data_of, indices_of, SparseArrays};

type PyArrayI32<'py> = Bound<'py, PyArray1<i32>>;

/// `out += cat[rows, cols].T @ v[rows]`, in place.
///
/// `indices` are the categories of the rows, `out` has one entry per column
/// of the matrix and the dtype of `v`. `rows` and `cols` restrict the
/// product (`None`, or an array of full length, for all); the entries of
/// `out` for columns not in `cols` are left as they are.
#[pyfunction]
#[pyo3(signature = (indices, v, out, rows = None, cols = None, drop_first = false, has_missings = false))]
#[allow(clippy::too_many_arguments)]
fn transpose_matvec<'py>(
    py: Python<'py>,
    indices: Arg<'py, i32>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    drop_first: bool,
    has_missings: bool,
) -> PyResult<()> {
    let indices = ro_slice(&indices);
    let rows = rows.as_ref().map(|a| ro_slice(a));
    let cols = cols.as_ref().map(|a| ro_slice(a));
    let may_skip = drop_first || has_missings;
    for_float!(v, "v", F => {
        let v = v.extract::<PyReadonlyArray1<F>>()?;
        let v = ro_slice(&v);
        let mut out = rw_array::<F>(out, "out")?;
        with_rw_slice(&mut out, |out| {
            let rows = Indices::unordered(rows.as_deref(), indices.len());
            let cols = Indices::unordered(cols.as_deref(), out.len());
            py.detach(|| {
                with_may_skip!(may_skip, MAY_SKIP => kernels::transpose_matvec::<F, MAY_SKIP>(&indices, &v, out, rows, cols, drop_first))
            })
        })?;
        Ok(())
    })
}

/// `out += cat[:, cols] @ v[cols]`, in place: with one-hot data this is
/// `v[indices]`.
///
/// `out` has one entry per row of the matrix and the dtype of `v`; `cols`
/// restricts the product (`None` for all columns).
#[pyfunction]
#[pyo3(signature = (indices, v, out, cols = None, drop_first = false, has_missings = false))]
fn matvec<'py>(
    py: Python<'py>,
    indices: Arg<'py, i32>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    cols: Option<Arg<'py, i32>>,
    drop_first: bool,
    has_missings: bool,
) -> PyResult<()> {
    let indices = ro_slice(&indices);
    let cols = cols.as_ref().map(|a| ro_slice(a));
    let may_skip = drop_first || has_missings;
    for_float!(v, "v", F => {
        let v = v.extract::<PyReadonlyArray1<F>>()?;
        let v = ro_slice(&v);
        let mut out = rw_array::<F>(out, "out")?;
        with_rw_slice(&mut out, |out| {
            if out.len() != indices.len() {
                return Err(PyValueError::new_err("out must have one entry per row of the matrix"));
            }
            let cols = Indices::unordered(cols.as_deref(), v.len());
            py.detach(|| {
                with_may_skip!(may_skip, MAY_SKIP => kernels::matvec::<F, MAY_SKIP>(&indices, &v, out, cols, drop_first))
            })?;
            Ok(())
        })
    })
}

/// Diagonal of `cat[rows].T @ diag(d[rows]) @ cat[rows]`: the sum of `d`
/// over the rows of each of the `n_cols` columns, as a new array of the
/// dtype of `d`. With one nonzero per row the sandwich product is diagonal
/// and this is `cat[rows].T @ d[rows]`, so it runs the transpose matvec
/// kernel.
#[pyfunction]
#[pyo3(signature = (indices, d, rows, n_cols, drop_first = false, has_missings = false))]
fn sandwich_categorical<'py>(
    py: Python<'py>,
    indices: Arg<'py, i32>,
    d: &Bound<'py, PyAny>,
    rows: Arg<'py, i32>,
    n_cols: usize,
    drop_first: bool,
    has_missings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let indices = ro_slice(&indices);
    let rows = ro_slice(&rows);
    let may_skip = drop_first || has_missings;
    for_float!(d, "d", F => {
        let d = d.extract::<PyReadonlyArray1<F>>()?;
        let d = ro_slice(&d);
        let mut out = vec![F::default(); n_cols];
        let rows = Indices::unordered(Some(&rows), indices.len());
        py.detach(|| {
            with_may_skip!(may_skip, MAY_SKIP => kernels::transpose_matvec::<F, MAY_SKIP>(&indices, &d, &mut out, rows, Indices::all(n_cols), drop_first))
        })?;
        Ok(out.into_pyarray(py).into_any())
    })
}

/// CSR `(data, indices, indptr)` of `diag(d) @ cat` for a matrix with a
/// dropped reference category or missing values: one entry per row whose
/// (shifted) category is non-negative. `data` has the dtype of `d`, which
/// may be any signed integer, float or complex dtype.
#[pyfunction]
#[pyo3(signature = (indices, d, drop_first = false))]
fn multiply<'py>(
    py: Python<'py>,
    indices: Arg<'py, i32>,
    d: &Bound<'py, PyAny>,
    drop_first: bool,
) -> PyResult<(Bound<'py, PyAny>, PyArrayI32<'py>, PyArrayI32<'py>)> {
    let indices = ro_slice(&indices);
    let (new_indices, indptr) = kernels::csr_structure(&indices, drop_first);
    let data = with_dtype!(d, "d", T in [f64, f32, i64, i32, i16, Complex64, Complex32] => {
        let d = d.extract::<PyReadonlyArray1<T>>()?;
        Ok(kernels::kept_data(&indices, &ro_slice(&d), drop_first).into_pyarray(py).into_any())
    })?;
    Ok((data, new_indices.into_pyarray(py), indptr.into_pyarray(py)))
}

/// CSR `(indices, indptr)` of a matrix with a dropped reference category or
/// missing values: one entry per row whose (shifted) category is
/// non-negative, so the rows of the dropped level and the missing rows are
/// left out.
#[pyfunction]
#[pyo3(signature = (indices, drop_first = false))]
fn csr_structure<'py>(
    py: Python<'py>,
    indices: Arg<'py, i32>,
    drop_first: bool,
) -> PyResult<(PyArrayI32<'py>, PyArrayI32<'py>)> {
    let (new_indices, indptr) = kernels::csr_structure(&ro_slice(&indices), drop_first);
    Ok((new_indices.into_pyarray(py), indptr.into_pyarray(py)))
}

/// `cat[rows].T @ diag(d[rows]) @ (mat_j - dense_center)[rows, j_cols]` as a
/// new `(i_ncol, len(j_cols))` array of the dtype of `mat_j`, for a
/// categorical matrix with the row categories `i_indices` and `i_ncol`
/// columns.
///
/// `mat_j` is read in place whatever its layout; `d` must have its dtype.
/// `rows=None` and `j_cols=None` select all rows and columns; an array that
/// lists every row also counts as all rows. `dense_center` is an optional
/// vector with one entry per column of `mat_j` (`None` means no centering).
#[pyfunction]
#[pyo3(signature = (i_indices, i_ncol, d, mat_j, rows = None, j_cols = None, drop_first = false, has_missings = false, dense_center = None))]
#[allow(clippy::too_many_arguments)]
fn sandwich_cat_dense<'py>(
    py: Python<'py>,
    i_indices: Arg<'py, i32>,
    i_ncol: usize,
    d: &Bound<'py, PyAny>,
    mat_j: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    j_cols: Option<Arg<'py, i32>>,
    drop_first: bool,
    has_missings: bool,
    dense_center: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let indices = ro_slice(&i_indices);
    let n = indices.len();
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let j_cols = j_cols.as_ref().map(|c| ro_slice(c));
    let may_skip = drop_first || has_missings;
    for_float!(mat_j, "mat_j", F => {
        let mat_j = mat_j.extract::<PyReadonlyArray2<F>>()?;
        let m = mat_j.shape()[1];
        if mat_j.shape()[0] != n {
            return Err(PyValueError::new_err("mat_j must have one row per entry of i_indices"));
        }
        let d = exact_vector::<F>(d, n, "d")?;
        let center = dense_center.map(|c| vector::<F>(c, m, "dense_center")).transpose()?;
        let (d, center) = (ro_slice(&d), center.as_ref().map(|c| ro_slice(c)));
        let rows = Indices::unordered(rows.as_deref(), n);
        let j_cols = Indices::ordered(j_cols.as_deref(), m);
        let mat_j = Centered { x: mat_j.as_array(), center: center.as_deref() };
        let out = py.detach(|| {
            with_may_skip!(may_skip, MAY_SKIP => kernels::sandwich_cat_dense::<F, MAY_SKIP>(mat_j, &indices, i_ncol, &d, rows, j_cols, drop_first))
        })?;
        Ok(out.into_pyarray(py).into_any())
    })
}

/// `cat_i[rows].T @ diag(d[rows]) @ cat_j[rows]` as a new `(i_ncol, j_ncol)`
/// array of the dtype of `d`, for categorical matrices with the row
/// categories `i_indices` and `j_indices`.
///
/// `rows=None` selects all rows, and so does an array that lists every row.
#[pyfunction]
#[pyo3(signature = (i_indices, j_indices, i_ncol, j_ncol, d, rows = None, i_drop_first = false, j_drop_first = false, i_has_missings = false, j_has_missings = false))]
#[allow(clippy::too_many_arguments)]
fn sandwich_cat_cat<'py>(
    py: Python<'py>,
    i_indices: Arg<'py, i32>,
    j_indices: Arg<'py, i32>,
    i_ncol: usize,
    j_ncol: usize,
    d: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    i_drop_first: bool,
    j_drop_first: bool,
    i_has_missings: bool,
    j_has_missings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let i_indices = ro_slice(&i_indices);
    let j_indices = ro_slice(&j_indices);
    let n = i_indices.len();
    if j_indices.len() != n {
        return Err(PyValueError::new_err(
            "i_indices and j_indices must have the same length",
        ));
    }
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let rows = Indices::unordered(rows.as_deref(), n);
    let may_skip = i_drop_first || j_drop_first || i_has_missings || j_has_missings;
    for_float!(d, "d", F => {
        let d = exact_vector::<F>(d, n, "d")?;
        let d = ro_slice(&d);
        let out = py.detach(|| {
            with_may_skip!(may_skip, MAY_SKIP => kernels::sandwich_cat_cat::<F, MAY_SKIP>(&i_indices, &j_indices, i_ncol, j_ncol, &d, rows, i_drop_first, j_drop_first))
        })?;
        Ok(out.into_pyarray(py).into_any())
    })
}

/// `cat[rows][:, i_cols].T @ diag(d[rows]) @ A[rows][:, A_cols]` as a new
/// `(len(i_cols), len(A_cols))` array of the dtype of `A`, for a categorical
/// matrix with the row categories `i_indices` and `i_ncol` columns and `A` a
/// sparse matrix in CSC format with one row per row of the categorical
/// matrix. The result is Fortran-ordered.
///
/// `d` must have the dtype of `A`, and `A.indptr` the index dtype (`int32` or
/// `int64`) of `A.indices`. `None` selects all rows or columns; an array that
/// lists every row also counts as all rows. `i_cols` must not list a column
/// twice.
#[pyfunction]
#[pyo3(signature = (i_indices, i_ncol, d, A, rows = None, i_cols = None, A_cols = None, drop_first = false, has_missings = false))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn sandwich_cat_sparse<'py>(
    py: Python<'py>,
    i_indices: Arg<'py, i32>,
    i_ncol: usize,
    d: &Bound<'py, PyAny>,
    A: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    i_cols: Option<Arg<'py, i32>>,
    A_cols: Option<Arg<'py, i32>>,
    drop_first: bool,
    has_missings: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let indices = ro_slice(&i_indices);
    let n = indices.len();
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let i_cols = i_cols.as_ref().map(|c| ro_slice(c));
    let a_cols = A_cols.as_ref().map(|c| ro_slice(c));
    let may_skip = drop_first || has_missings;
    for_float!(&data_of(A)?, "A.data", F => for_index!(&indices_of(A)?, "A.indices", I => {
        let a = SparseArrays::<I, F>::extract(A, "A")?;
        let m = a.shape.1;
        if a.shape.0 != n {
            return Err(PyValueError::new_err("A must have one row per entry of i_indices"));
        }
        let d = exact_vector::<F>(d, n, "d")?;
        let d = ro_slice(&d);
        let a = a.slices();
        let rows = Indices::unordered(rows.as_deref(), n);
        let i_cols = Indices::ordered(i_cols.as_deref(), i_ncol);
        let a_cols = Indices::ordered(a_cols.as_deref(), m);
        let out = py.detach(|| {
            with_may_skip!(may_skip, MAY_SKIP => kernels::sandwich_cat_sparse::<I, F, MAY_SKIP>(&indices, i_ncol, a.csc(), &d, rows, i_cols, a_cols, drop_first))
        })?;
        Ok(out.into_pyarray(py).into_any())
    }))
}

/// Adds the functions of this module to the submodule
/// `tabmat.crabmat.categorical` (see `lib.rs`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(transpose_matvec, m)?)?;
    m.add_function(wrap_pyfunction!(matvec, m)?)?;
    m.add_function(wrap_pyfunction!(sandwich_categorical, m)?)?;
    m.add_function(wrap_pyfunction!(multiply, m)?)?;
    m.add_function(wrap_pyfunction!(csr_structure, m)?)?;
    m.add_function(wrap_pyfunction!(sandwich_cat_dense, m)?)?;
    m.add_function(wrap_pyfunction!(sandwich_cat_cat, m)?)?;
    m.add_function(wrap_pyfunction!(sandwich_cat_sparse, m)?)?;
    Ok(())
}
