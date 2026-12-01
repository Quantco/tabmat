//! The Rust extension module of tabmat, `tabmat.crabmat`.
//!
//! All Rust kernels are built into this one shared library so that they share
//! a single copy of rayon (and thus one thread pool, sized once at import) and
//! of PyO3. Each kernel family gets a binding module of its own that is a
//! submodule of this one (`tabmat.crabmat.<family>`), which the Python layer
//! imports the kernels from. No family is ported yet, so the module is empty.

use pyo3::prelude::*;

/// Creates the submodule `name` with the docstring `doc`, lets `register`
/// fill it, and makes it importable as `tabmat.crabmat.<name>` (a submodule
/// created from Rust is only an attribute of its parent until it is entered
/// into `sys.modules`).
// Unused until the first kernel family registers its submodule with it.
#[allow(dead_code)]
fn add_submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    doc: &str,
    register: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = parent.py();
    let qualname = format!("tabmat.crabmat.{name}");
    let module = PyModule::new(py, &qualname)?;
    module.setattr("__doc__", doc)?;
    register(&module)?;
    parent.add(name, &module)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(qualname, &module)?;
    Ok(())
}

/// The compiled kernels of tabmat that are written in Rust: one submodule
/// per matrix type. These functions are not part of the public API.
#[pymodule(gil_used = false)]
fn crabmat(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
