//! Python bindings of the split kernels (the categorical cross products and
//! the SplitMatrix column bookkeeping), exposed as the submodule
//! `tabmat.crabmat.split`; the kernels themselves are in
//! `kernels/split.rs`. The categorical matrices are passed as their
//! `indices` with the `drop_first`/`has_missings` flags of
//! `tabmat.crabmat.categorical`.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::boundary::{exact_vector, for_float, ro_slice, vector, with_may_skip, Arg};
use crate::kernels::split as kernels;
use crate::kernels::{Centered, Indices};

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

/// A list of `int32` arrays, one per sub-matrix of a `SplitMatrix`.
type ArrayList<'py> = Vec<Bound<'py, PyArray1<i32>>>;

/// For a `SplitMatrix` `mat` and sorted column subset `cols`, the positions
/// in `cols` of the columns of each sub-matrix (`subset_cols_indices`), the
/// positions of those columns within each sub-matrix (`subset_cols`) and
/// `len(cols)`, such that
/// `mat.indices[i][subset_cols[i]] == cols[subset_cols_indices[i]]`.
#[pyfunction]
#[pyo3(signature = (mat, cols))]
fn split_col_subsets<'py>(
    py: Python<'py>,
    mat: &Bound<'py, PyAny>,
    cols: Arg<'py, i32>,
) -> PyResult<(ArrayList<'py>, ArrayList<'py>, usize)> {
    let indices: Vec<Arg<'py, i64>> = mat
        .getattr("indices")?
        .try_iter()?
        .map(|item| item?.extract())
        .collect::<PyResult<_>>()
        .map_err(|_| PyTypeError::new_err("mat.indices must be a list of 1d integer arrays"))?;
    let indices: Vec<_> = indices.iter().map(|a| ro_slice(a)).collect();
    let indices: Vec<&[i64]> = indices.iter().map(|a| &a[..]).collect();
    let cols = ro_slice(&cols);
    if cols.len() > i32::MAX as usize {
        return Err(PyValueError::new_err("too many columns"));
    }
    let (subset_cols_indices, subset_cols) = kernels::split_col_subsets(&indices, &cols);
    let to_py = |v: Vec<Vec<i32>>| v.into_iter().map(|a| a.into_pyarray(py)).collect();
    Ok((to_py(subset_cols_indices), to_py(subset_cols), cols.len()))
}

/// Whether the integer array `a` is sorted in nondecreasing order.
#[pyfunction]
fn is_sorted(a: Arg<'_, i64>) -> bool {
    kernels::is_sorted(&ro_slice(&a))
}

/// Adds the functions of this module to the submodule
/// `tabmat.crabmat.split` (see `lib.rs`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sandwich_cat_dense, m)?)?;
    m.add_function(wrap_pyfunction!(sandwich_cat_cat, m)?)?;
    m.add_function(wrap_pyfunction!(split_col_subsets, m)?)?;
    m.add_function(wrap_pyfunction!(is_sorted, m)?)?;
    Ok(())
}
