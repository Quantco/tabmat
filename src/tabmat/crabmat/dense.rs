//! Python bindings of the dense kernels, exposed as the submodule
//! `tabmat.crabmat.dense`; the kernels themselves are in `kernels/dense.rs`.
//!
//! Every function dispatches on the dtype of `x` and hands typed arrays to a
//! generic implementation. The vectors must have exactly the length of the
//! axis of `x` they belong to; the Python layer passes them like that. The
//! vector a product is taken with (`d`, `v`) must also have the dtype of `x`:
//! converting it would silently compute in the precision of `x`, so that is
//! left to the caller. The per-column parameters and the weights are
//! converted if need be. The
//! matrix-vector products add to an output array that the caller supplies,
//! like the categorical ones; the sandwich and the sums of squares return a
//! new array.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::boundary::{
    exact_vector, for_float, ro_slice, rw_array, vector, with_rw_slice, Arg, PyFloat,
};
use crate::kernels::dense as kernels;
use crate::kernels::{Centered, Selection, SimdFloat};

/// `(x[rows, cols] - center[cols]).T @ diag(d[rows]) @ (x[rows, cols] - center[cols])`
/// as a new `(len(cols), len(cols))` array of the dtype of `x`.
///
/// `rows=None` and `cols=None` select all rows and columns; all rows let
/// the kernel read whole columns of `x`. An array that lists every row
/// also counts as all rows, in whatever order, since the rows are summed
/// over. `center` is an optional length-`x.shape[1]` vector (indexed by the
/// original column index, like `x`); `None` means no centering.
#[pyfunction]
#[pyo3(signature = (x, d, rows = None, cols = None, center = None))]
fn sandwich<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    center: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    for_float!(x, "x", F => sandwich_of::<F>(py, x.extract()?, d, rows, cols, center))
}

fn sandwich_of<'py, F: PyFloat + SimdFloat>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, F>,
    d: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    center: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (n, m) = (x.shape()[0], x.shape()[1]);
    let d = exact_vector::<F>(d, n, "d")?;
    let center = center.map(|c| vector::<F>(c, m, "center")).transpose()?;
    let (d, center) = (ro_slice(&d), center.as_ref().map(|c| ro_slice(c)));
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let cols = cols.as_ref().map(|c| ro_slice(c));
    let rows = Selection::new(rows.as_deref(), n);
    let cols = Selection::from(cols.as_deref());
    let x = Centered {
        x: x.as_array(),
        center: center.as_deref(),
    };
    let out_m = cols.len(m);
    let mut out = vec![F::default(); out_m * out_m];
    py.detach(|| kernels::sandwich(x, &d, rows, cols, &mut out))?;
    let out = Array2::from_shape_vec((out_m, out_m), out).expect("out is square");
    Ok(out.into_pyarray(py).into_any())
}

/// `out[rows] += (x[rows, cols] - center[cols]) @ v[cols]`, in place.
///
/// `out` has one entry per row of `x` and its dtype; the entries for rows
/// not in `rows` are left as they are. `rows=None` and `cols=None` select
/// all rows and columns, which lets the kernel vectorise along them. An
/// array that lists every entry of the axis that is summed over (the
/// columns here, the rows for `transpose_matvec`) counts as all of them
/// too. `center=None` means no centering.
#[pyfunction]
#[pyo3(signature = (x, v, out, rows = None, cols = None, center = None))]
fn matvec<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    center: Option<&Bound<'py, PyAny>>,
) -> PyResult<()> {
    for_float!(x, "X", F => product::<F, false>(py, x.extract()?, v, out, rows, cols, center))
}

/// `out[cols] += (x[rows, cols] - center[cols]).T @ v[rows]`, in place:
/// `out` has one entry per column of `x`, and the same conventions as
/// `matvec` apply.
#[pyfunction]
#[pyo3(signature = (x, v, out, rows = None, cols = None, center = None))]
fn transpose_matvec<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    center: Option<&Bound<'py, PyAny>>,
) -> PyResult<()> {
    for_float!(x, "X", F => product::<F, true>(py, x.extract()?, v, out, rows, cols, center))
}

/// `matvec`, or `transpose_matvec` if `TRANSPOSE`.
fn product<'py, F: PyFloat + SimdFloat, const TRANSPOSE: bool>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, F>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    center: Option<&Bound<'py, PyAny>>,
) -> PyResult<()> {
    let (n, m) = (x.shape()[0], x.shape()[1]);
    let (v_len, out_len) = if TRANSPOSE { (n, m) } else { (m, n) };
    let v = exact_vector::<F>(v, v_len, "v")?;
    let center = center.map(|c| vector::<F>(c, m, "center")).transpose()?;
    let (v, center) = (ro_slice(&v), center.as_ref().map(|c| ro_slice(c)));
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let cols = cols.as_ref().map(|c| ro_slice(c));
    // The axis that is summed over is unrestricted if every entry is
    // listed; along the other one the list says where the result goes.
    let (rows, cols) = (rows.as_deref(), cols.as_deref());
    let (rows, cols) = if TRANSPOSE {
        (Selection::new(rows, n), Selection::from(cols))
    } else {
        (Selection::from(rows), Selection::new(cols, m))
    };
    let x = Centered {
        x: x.as_array(),
        center: center.as_deref(),
    };
    let mut out = rw_array::<F>(out, "out")?;
    with_rw_slice(&mut out, |out| {
        if out.len() != out_len {
            return Err(PyValueError::new_err(format!(
                "out must have length {out_len}, got {}.",
                out.len()
            )));
        }
        py.detach(|| {
            if TRANSPOSE {
                kernels::transpose_matvec(x, &v, rows, cols, out)
            } else {
                kernels::matvec(x, &v, rows, cols, out)
            }
        })?;
        Ok(())
    })
}

/// `sum_i weights[i] * (x[i, :] - shift)**2` as a new array of `x.shape[1]`
/// entries.
#[pyfunction]
fn transpose_square_dot_weights<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    shift: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    for_float!(x, "x", F => sums_of_squares::<F>(py, x.extract()?, weights, shift))
}

fn sums_of_squares<'py, F: PyFloat + SimdFloat>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, F>,
    weights: &Bound<'py, PyAny>,
    shift: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let (n, m) = (x.shape()[0], x.shape()[1]);
    let weights = vector::<F>(weights, n, "weights")?;
    let shift = vector::<F>(shift, m, "shift")?;
    let (weights, shift) = (ro_slice(&weights), ro_slice(&shift));
    let x = Centered {
        x: x.as_array(),
        center: Some(&shift),
    };
    let mut out = vec![F::default(); m];
    py.detach(|| kernels::transpose_square_dot_weights(x, &weights, &mut out));
    Ok(out.into_pyarray(py).into_any())
}

/// Adds the functions of this module to the submodule
/// `tabmat.crabmat.dense` (see `lib.rs`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sandwich, m)?)?;
    m.add_function(wrap_pyfunction!(matvec, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_matvec, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_square_dot_weights, m)?)?;
    Ok(())
}
