//! Python bindings of the split kernels (the column bookkeeping of
//! `tabmat.SplitMatrix`), exposed as the submodule `tabmat.crabmat.split`;
//! the kernels themselves are in `kernels/split.rs`. The cross products of a
//! categorical matrix with the other parts of a `SplitMatrix` are in
//! `tabmat.crabmat.categorical`.

use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::boundary::{ro_slice, Arg};
use crate::kernels::split as kernels;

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
    m.add_function(wrap_pyfunction!(split_col_subsets, m)?)?;
    m.add_function(wrap_pyfunction!(is_sorted, m)?)?;
    Ok(())
}
