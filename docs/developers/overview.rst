Overview: the crate and its boundary
====================================

Where the code lives
--------------------

All Rust code is one crate, built as one shared library that Python imports as
``tabmat.crabmat`` (``Cargo.toml`` at the repository root, sources under
``src/tabmat/crabmat/``):

``lib.rs``
   The ``#[pymodule(gil_used = false)] fn crabmat``. On import it calls
   ``kernels::init_thread_pool`` and registers one submodule per kernel
   family (``add_submodule``), entering each into ``sys.modules`` so that
   ``from tabmat.crabmat.dense import sandwich`` works.

``dense.rs``, ``categorical.rs``
   The Python bindings of each family: ``#[pyfunction]``\ s that extract the
   arguments, call the kernel and convert the result. They compute nothing.

``boundary.rs``
   What the bindings share: dtype dispatch, argument coercion and the
   conversion of kernel errors into Python exceptions.

``kernels/``
   The kernels: plain Rust over slices and ``ndarray`` views, with no PyO3 or
   numpy types, so that they can be read, tested and benchmarked on their
   own. ``kernels/mod.rs`` is the shared layer (:doc:`vocabulary`),
   ``kernels/dense.rs`` and ``kernels/categorical.rs`` the two families.

There is one library rather than one per family so that every kernel shares
one copy of rayon, and so one thread pool, sized once at import
(``lib.rs``'s module doc).

The dependencies are ``pyo3`` and ``numpy`` (0.30) at the boundary, and
``ndarray`` (0.17, with its ``rayon`` feature), ``rayon`` and ``pulp`` (0.22,
with the ``x86-v4`` feature) in the kernels. ``pulp`` is portable SIMD with
run-time dispatch: a kernel written once against its ``Simd`` trait is
compiled for NEON on aarch64 and for AVX-512, AVX2 and scalar code on x86-64,
and ``Arch::new().dispatch(..)`` picks the instantiation for the CPU it runs
on. The ``x86-v4`` feature (AVX-512) is why ``rust-version`` is 1.89.

What crosses the boundary
-------------------------

A binding takes numpy arrays and turns them into what the kernels take:
slices, ``ArrayView2``\ s, :ref:`selections <selection>` and the
:ref:`dense operand <centered>`. In order:

**Dtype dispatch.** Each kernel is generic over its element type
(``F: Float``, ``f32`` or ``f64``) and is instantiated once per type, like a
Cython function over a fused type. The binding looks at the dtype of one
array and binds the type: ``for_float!(x, "x", F => body)`` evaluates
``body`` with ``F`` bound to ``f64`` or ``f32`` and raises ``TypeError``
for any other dtype; it is ``with_dtype!`` restricted to the two float
types. The dense bindings dispatch on ``x``; the categorical ones on ``v``
or ``d``, since a categorical matrix has no float data of its own.
``categorical.multiply`` dispatches on seven dtypes (``with_dtype!``
over ``f64, f32, i64, i32, i16, Complex64, Complex32``) because it only
copies values. ``with_may_skip!`` does the same for a ``bool``: it binds the
const generic ``MAY_SKIP`` of the categorical kernels (:doc:`categorical`).

**One-dimensional arguments** are extracted in one of three ways:

* ``Arg<'py, T>`` (``PyArrayLike1<T, AllowTypeChange>``): anything numpy can
  convert to ``T``. Used for the ``int32`` index arrays (``rows``, ``cols``,
  the categorical ``indices``). The conversion copies, but the Python layer
  already passes ``int32``.
* ``vector::<F>(arg, len, what)``: an ``Arg`` of the call's element type with
  a length check. Used for parameters that may be converted without loss of
  meaning: ``center``, the ``weights`` and ``shift`` of
  ``weighted_square_sums``.
* ``exact_vector::<F>(arg, len, what)``: no conversion at all; another dtype
  is a ``TypeError``. Used for the vector a dense product is taken with
  (``d`` of the sandwich, ``v`` of the matrix-vector products): converting it
  would silently compute in the precision of ``x``. ``DenseMatrix`` sends a
  vector of another dtype through numpy instead.

``ro_slice`` turns a read-only array into a slice, copying only if it is
strided. Outputs (``out`` of the matrix-vector products) are extracted with
``rw_array`` (exact dtype, writable) and handed to the kernel through
``with_rw_slice``, which copies a strided output out and back. The matrix
``x`` itself is extracted as a ``PyReadonlyArray2<F>`` of the exact dtype and
read in place through its ``ArrayView2``, whatever its strides: C order,
Fortran order or a non-contiguous view.

**Selections.** ``rows=None`` and ``cols=None`` mean every row or column. An
index array is turned into a ``Selection`` by one of two constructors, and
which one depends on the axis (:ref:`selection`):

.. list-table::
   :header-rows: 1

   * - binding
     - ``rows``
     - ``cols``
   * - ``dense.sandwich``
     - ``Selection::new`` (summed over)
     - ``Selection::from`` (order of the result)
   * - ``dense.matvec``
     - ``Selection::from`` (where the result goes)
     - ``Selection::new`` (summed over)
   * - ``dense.transpose_matvec``
     - ``Selection::new`` (summed over)
     - ``Selection::from`` (where the result goes)
   * - ``categorical.transpose_matvec``
     - ``Selection::new``
     - ``Selection::new`` (a column mask)

**The GIL.** Every binding runs its kernel inside ``py.detach(|| ..)``, which
releases the GIL; the module is declared ``gil_used = false`` for the
free-threaded build.

**Errors.** A kernel reports an index outside its axis as
``kernels::IndexError { what, len }``; ``boundary.rs`` converts it into
Python's ``IndexError`` (``impl From<IndexError> for PyErr``). Length
mismatches are checked by the bindings (``ValueError``) and asserted again by
the kernels.

**Results.** The dense sandwich and the sums of squares return a new array
(``into_pyarray``). The matrix-vector products, dense and categorical, *add*
to an ``out`` array the caller supplies, over the whole axis: entries for
rows or columns that are not selected are left alone.

How the Python classes call in
------------------------------

``DenseMatrix`` (``src/tabmat/dense_matrix.py``):

* ``sandwich`` and ``_centered_sandwich`` call ``dense.sandwich(self._array,
  d, rows, cols, center=center)``, with ``rows``/``cols`` either ``None`` or
  ``int32`` arrays from ``set_up_rows_or_cols``.
* ``_matvec_helper`` (behind ``matvec``, ``transpose_matvec`` and their
  ``_centered_`` forms) uses numpy's ``X.dot(v)`` when there is no center and
  no restriction. Otherwise, if ``vec`` has the matrix's dtype and is one
  vector (or there is a center), it calls ``dense.matvec`` or
  ``dense.transpose_matvec`` once per column of ``vec``, into a zeroed
  full-length buffer (or ``out`` itself), and returns the selected entries.
  ``_centered_matvec`` passes ``rows=None``, so ``dense.matvec`` never gets a
  row subset from Python. A centered product with a vector of another dtype is
  expanded as ``X @ v - center @ v`` in numpy (which can cancel; the comment
  in the code says so).
* ``_get_col_stds`` calls ``dense.weighted_square_sums(self._array, weights,
  col_means)``.

``StandardizedMatrix`` reaches the dense kernels through the ``_centered_``
methods of its inner matrix, passing its column shifts as ``center``: that is
what the centering in the kernels is for. ``CategoricalMatrix``
(``src/tabmat/categorical_matrix.py``) imports ``csr_structure``, ``matvec``,
``multiply``, ``sandwich_categorical`` and ``transpose_matvec`` from
``tabmat.crabmat.categorical``.

The thread pool
---------------

``kernels::init_thread_pool`` sizes rayon's global pool like OpenMP would:
``RAYON_NUM_THREADS`` wins (rayon reads it itself), then ``OMP_NUM_THREADS``,
then one thread per core. A pool that already exists, for example because
another Rust extension in the process built one first, is left alone. The
kernels never build pools of their own; the tests do
(``kernels::testing::with_threads``).

Building and testing
--------------------

``setup.py`` builds the crate with ``setuptools-rust``
(``RustExtension("tabmat.crabmat", ...)``), next to the remaining Cython
extensions. An editable install (``pixi run postinstall``, i.e. ``pip install
--no-build-isolation -e .``) is a release build unless ``TABMAT_DEBUG=1`` is
set. The release profile uses ``lto = "fat"`` and ``codegen-units = 1``, and
``strip = "none"`` because a stripped library was rejected by the dynamic
loader of macOS 27 (``Cargo.toml``).

The Rust tests are ``cargo test`` at the repository root (CI also runs
``cargo fmt --check`` and ``cargo clippy --all-targets -- -D warnings``).
Each kernel module has a ``#[cfg(test)]`` reference implementation written as
the plainest possible loops; the tests run the kernels against it over random
shapes, row and column subsets, C order, Fortran order and a view strided in
both directions, with and without a center, on pools of 1, 3 and 8 threads
(``testing::THREADS``), and check that two runs agree bit for bit. The Python
tests (``pixi run test``) cover the bindings through tabmat's public API;
``tests/test_fast_sandwich.py`` calls ``tabmat.crabmat.dense`` directly.

.. note::

   If the Python interpreter behind the build environment changes version,
   cargo may keep ``pyo3`` compiled for the old one and the extension crashes
   on import or in argument extraction. Delete ``target/`` before rebuilding.
