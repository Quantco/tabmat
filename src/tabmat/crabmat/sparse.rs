//! Python bindings of the sparse kernels, exposed as the submodule
//! `tabmat.crabmat.sparse`; the kernels themselves are in `kernels/sparse.rs`.
//!
//! The sparse matrices arrive as scipy `csr_matrix`/`csc_matrix` objects
//! (or anything with `data`, `indices`, `indptr` and `shape` attributes).
//! The floating point type (`float32` or `float64`) and the index type
//! (`int32` or `int64`) of a call are those of the matrix, as with Cython's
//! fused types; a dense `B` and the vector a product is taken with (`d`)
//! must match the floating point type, the other vectors are converted to
//! it if necessary ([`Arg`]). Row and column selections are `int32` index
//! arrays, `None` for all. The kernels check the structure of the matrices
//! and every index.

use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::boundary::{
    exact_vector, for_float, for_index, ro_slice, rw_array, vector, with_rw_slice, Arg, PyFloat,
};
use crate::kernels::sparse::{self as kernels, Compressed};
use crate::kernels::{Centered, Index, Indices};

/// The arrays of a scipy compressed sparse matrix, borrowed from Python.
struct SparseArrays<'py, I: Index + numpy::Element, F: PyFloat> {
    data: PyReadonlyArray1<'py, F>,
    indices: PyReadonlyArray1<'py, I>,
    indptr: PyReadonlyArray1<'py, I>,
    shape: (usize, usize),
}

impl<'py, I: Index + numpy::Element, F: PyFloat> SparseArrays<'py, I, F> {
    /// Reads `data`, `indices`, `indptr` and `shape` of `obj`, which must
    /// have the dtypes of the call.
    fn extract(obj: &Bound<'py, PyAny>, what: &str) -> PyResult<Self> {
        let attr = |name: &str| obj.getattr(name);
        let data = attr("data")?.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "{what}.data must be a 1d array of the floating point dtype of the call"
            ))
        })?;
        let index_err = |name: &str| {
            PyTypeError::new_err(format!(
                "{what}.{name} must be a 1d array of the index dtype of the call"
            ))
        };
        let indices = attr("indices")?
            .extract()
            .map_err(|_| index_err("indices"))?;
        let indptr = attr("indptr")?.extract().map_err(|_| index_err("indptr"))?;
        let shape = attr("shape")?.extract::<(usize, usize)>()?;
        Ok(Self {
            data,
            indices,
            indptr,
            shape,
        })
    }

    /// The arrays as slices (copies of them if they are strided).
    fn slices(&self) -> Slices<'_, I, F> {
        Slices {
            data: ro_slice(&self.data),
            indices: ro_slice(&self.indices),
            indptr: ro_slice(&self.indptr),
            shape: self.shape,
        }
    }
}

/// The (possibly copied) arrays behind a [`Compressed`] view.
struct Slices<'a, I: Index, F: Clone> {
    data: std::borrow::Cow<'a, [F]>,
    indices: std::borrow::Cow<'a, [I]>,
    indptr: std::borrow::Cow<'a, [I]>,
    shape: (usize, usize),
}

impl<I: Index, F: PyFloat> Slices<'_, I, F> {
    /// The matrix read as CSR: one compressed row per row.
    fn csr(&self) -> Compressed<'_, I, F> {
        self.compressed(self.shape.0, self.shape.1)
    }

    /// The matrix read as CSC: one compressed column per column.
    fn csc(&self) -> Compressed<'_, I, F> {
        self.compressed(self.shape.1, self.shape.0)
    }

    fn compressed(&self, n_major: usize, n_minor: usize) -> Compressed<'_, I, F> {
        Compressed {
            data: &self.data,
            indices: &self.indices,
            indptr: &self.indptr,
            n_major,
            n_minor,
        }
    }
}

/// The index array that determines the index dtype of a call about `obj`.
fn indices_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.getattr("indices")
}

/// The data array that determines the floating point dtype of a call about
/// `obj`.
fn data_of<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    obj.getattr("data")
}

// ---------------------------------------------------------------------------
// Sandwich products
// ---------------------------------------------------------------------------

/// `A[rows, cols].T @ diag(d[rows]) @ A[rows, cols]` as a new square array
/// of the dtype of `A`, for `A` in CSC and `AT` in CSR format.
///
/// `rows=None` and `cols=None` select all rows and columns; an array that
/// lists every row also counts as all rows, since the rows are summed over.
#[pyfunction]
#[pyo3(signature = (A, AT, d, rows = None, cols = None))]
#[allow(non_snake_case)]
fn sparse_sandwich<'py>(
    py: Python<'py>,
    A: &Bound<'py, PyAny>,
    AT: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
) -> PyResult<Bound<'py, PyAny>> {
    for_float!(&data_of(A)?, "A.data", F => for_index!(&indices_of(A)?, "A.indices", I => {
        let a = SparseArrays::<I, F>::extract(A, "A")?;
        let at = SparseArrays::<I, F>::extract(AT, "AT")?;
        if at.shape != a.shape {
            return Err(PyValueError::new_err("A and AT must have the same shape"));
        }
        let (n, m) = a.shape;
        let d = exact_vector::<F>(d, n, "d")?;
        let d = ro_slice(&d);
        let (a, at) = (a.slices(), at.slices());
        let rows = rows.as_ref().map(|r| ro_slice(r));
        let cols = cols.as_ref().map(|c| ro_slice(c));
        let rows = Indices::unordered(rows.as_deref(), n);
        let cols = Indices::ordered(cols.as_deref(), m);
        let out = py.detach(|| kernels::sandwich(a.csc(), at.csr(), &d, rows, cols))?;
        Ok(out.into_pyarray(py).into_any())
    }))
}

/// `A[rows, A_cols].T @ diag(d[rows]) @ (B - B_center)[rows, B_cols]` as a
/// new `(len(A_cols), len(B_cols))` array of the dtype of `A`, for `A` in
/// CSR format and `B` a dense array of the same dtype in any layout.
///
/// `None` selects all rows or columns. `B_center` is an optional vector with
/// one entry per column of `B` (`None` means no centering).
#[pyfunction]
#[pyo3(signature = (A, B, d, rows = None, A_cols = None, B_cols = None, B_center = None))]
#[allow(non_snake_case, clippy::too_many_arguments)]
fn csr_dense_sandwich<'py>(
    py: Python<'py>,
    A: &Bound<'py, PyAny>,
    B: &Bound<'py, PyAny>,
    d: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    A_cols: Option<Arg<'py, i32>>,
    B_cols: Option<Arg<'py, i32>>,
    B_center: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    for_float!(&data_of(A)?, "A.data", F => for_index!(&indices_of(A)?, "A.indices", I => {
        let a = SparseArrays::<I, F>::extract(A, "A")?;
        let b = B
            .extract::<PyReadonlyArray2<F>>()
            .map_err(|_| PyTypeError::new_err("B must be a 2d array of the dtype of A"))?;
        let (n, m) = a.shape;
        let r = b.shape()[1];
        if b.shape()[0] != n {
            return Err(PyValueError::new_err("B must have one row per row of A"));
        }
        let d = exact_vector::<F>(d, n, "d")?;
        let center = B_center.map(|c| vector::<F>(c, r, "B_center")).transpose()?;
        let (d, center) = (ro_slice(&d), center.as_ref().map(|c| ro_slice(c)));
        let a = a.slices();
        let rows = rows.as_ref().map(|x| ro_slice(x));
        let a_cols = A_cols.as_ref().map(|x| ro_slice(x));
        let b_cols = B_cols.as_ref().map(|x| ro_slice(x));
        let rows = Indices::unordered(rows.as_deref(), n);
        let a_cols = Indices::ordered(a_cols.as_deref(), m);
        let b_cols = Indices::ordered(b_cols.as_deref(), r);
        let b = Centered { x: b.as_array(), center: center.as_deref() };
        let out = py.detach(|| kernels::csr_dense_sandwich(a.csr(), b, &d, rows, a_cols, b_cols))?;
        Ok(out.into_pyarray(py).into_any())
    }))
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

/// `out[rows] += x[rows, cols] @ v[cols]`, in place, for `x` in CSR format.
///
/// `out` has one entry per row of `x` and its dtype, `v` one entry per
/// column and the same dtype; the entries of `out` for rows not in `rows`
/// are left as they are. `rows=None` and `cols=None` select all rows and
/// columns; an array that lists every column also counts as all of them,
/// since the columns are summed over.
#[pyfunction]
#[pyo3(signature = (x, v, out, rows = None, cols = None))]
fn matvec<'py>(
    x: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
) -> PyResult<()> {
    for_float!(&data_of(x)?, "x.data", F => for_index!(&indices_of(x)?, "x.indices", I => {
        product::<I, F>(x, v, out, rows, cols, false)
    }))
}

/// `out[cols] += x[rows, cols].T @ v[rows]`, in place, for `x` in CSC
/// format: `out` has one entry per column of `x`, and the same conventions
/// as `matvec` apply, with the rows summed over.
#[pyfunction]
#[pyo3(signature = (x, v, out, rows = None, cols = None))]
fn transpose_matvec<'py>(
    x: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
) -> PyResult<()> {
    for_float!(&data_of(x)?, "x.data", F => for_index!(&indices_of(x)?, "x.indices", I => {
        product::<I, F>(x, v, out, rows, cols, true)
    }))
}

/// `matvec` or, with `transpose`, `transpose_matvec`.
fn product<'py, I: Index + numpy::Element, F: PyFloat>(
    x: &Bound<'py, PyAny>,
    v: &Bound<'py, PyAny>,
    out: &Bound<'py, PyAny>,
    rows: Option<Arg<'py, i32>>,
    cols: Option<Arg<'py, i32>>,
    transpose: bool,
) -> PyResult<()> {
    let py = x.py();
    let x = SparseArrays::<I, F>::extract(x, "x")?;
    let (n, m) = x.shape;
    let (v_len, out_len) = if transpose { (n, m) } else { (m, n) };
    let v = exact_vector::<F>(v, v_len, "v")?;
    let v = ro_slice(&v);
    let x = x.slices();
    let rows = rows.as_ref().map(|r| ro_slice(r));
    let cols = cols.as_ref().map(|c| ro_slice(c));
    // The axis that is summed over is unordered; along the other one the
    // list says where the result goes.
    let (rows, cols) = (rows.as_deref(), cols.as_deref());
    let (rows, cols) = if transpose {
        (Indices::unordered(rows, n), Indices::ordered(cols, m))
    } else {
        (Indices::ordered(rows, n), Indices::unordered(cols, m))
    };
    let mut out = rw_array::<F>(out, "out")?;
    with_rw_slice(&mut out, |out| {
        if out.len() != out_len {
            return Err(PyValueError::new_err(format!(
                "out must have length {out_len}, got {}.",
                out.len()
            )));
        }
        if transpose {
            py.detach(|| kernels::transpose_matvec(x.csc(), &v, rows, cols, out))?;
        } else {
            py.detach(|| kernels::matvec(x.csr(), &v, rows, cols, out))?;
        }
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// transpose_square_dot_weights
// ---------------------------------------------------------------------------

/// `out[j] = sum_k weights[indices[k]] * data[k]**2` over the entries `k`
/// of column `j` of a CSC matrix given by its arrays, as a new array of
/// `len(indptr) - 1` entries of the dtype of `data`.
#[pyfunction]
fn transpose_square_dot_weights<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    indptr: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    for_float!(data, "data", F => for_index!(indices, "indices", I => {
        let data = data.extract::<PyReadonlyArray1<F>>()?;
        let indices = indices.extract::<PyReadonlyArray1<I>>()?;
        let indptr = indptr.extract::<Arg<'py, I>>()?;
        let weights = weights.extract::<Arg<'py, F>>()?;
        let weights = ro_slice(&weights);
        let n_cols = indptr.len().saturating_sub(1);
        let x = Slices {
            data: ro_slice(&data),
            indices: ro_slice(&indices),
            indptr: ro_slice(&indptr),
            shape: (weights.len(), n_cols),
        };
        let x = x.csc();
        let mut out = vec![F::default(); n_cols];
        py.detach(|| kernels::transpose_square_dot_weights(x, &weights, &mut out))?;
        Ok(out.into_pyarray(py).into_any())
    }))
}

/// Adds the functions of this module to the submodule
/// `tabmat.crabmat.sparse` (see `lib.rs`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sparse_sandwich, m)?)?;
    m.add_function(wrap_pyfunction!(csr_dense_sandwich, m)?)?;
    m.add_function(wrap_pyfunction!(matvec, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_matvec, m)?)?;
    m.add_function(wrap_pyfunction!(transpose_square_dot_weights, m)?)?;
    Ok(())
}
