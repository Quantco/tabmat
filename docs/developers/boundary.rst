The crate and its Python boundary
=================================

All Rust code is one crate (``Cargo.toml`` at the repository root, sources
under ``src/tabmat/crabmat/``), built as one library that Python imports as
``tabmat.crabmat``. One library means one copy of rayon, and so one thread
pool for every kernel.

``lib.rs``
   The module. On import it sizes rayon's pool (``init_thread_pool``:
   ``RAYON_NUM_THREADS``, then ``OMP_NUM_THREADS``, then one thread per core)
   and registers the submodules ``dense`` and ``categorical``.

``dense.rs``, ``categorical.rs``
   The bindings: ``#[pyfunction]``\ s that extract the arguments and call a
   kernel. They compute nothing.

``boundary.rs``
   What the bindings share: dtype dispatch, argument extraction, errors.

``kernels/``
   The kernels: plain Rust over slices and ``ndarray`` views, with no PyO3
   types, so they can be tested on their own.

SIMD is written once against ``pulp``, which compiles each kernel for NEON,
AVX-512, AVX2 and scalar code and picks one at run time
(``Arch::new().dispatch(..)``).

What a binding does
-------------------

* **Dtype.** Kernels are generic over ``F: Float`` (``f32``, ``f64``).
  ``for_float!(x, "x", F => body)`` binds ``F`` from the dtype of one array
  and raises ``TypeError`` otherwise. ``with_may_skip!`` binds the
  categorical kernels' ``MAY_SKIP`` the same way.
* **Arrays.** ``x`` is read in place as an ``ArrayView2``, whatever its
  strides. Index arrays are ``Arg<i32>``; ``center`` and weights are
  ``vector::<F>`` (converted if needed); the vector of a dense product is
  ``exact_vector::<F>`` (another dtype is a ``TypeError``, rather than
  silently computing in the precision of ``x``). Outputs go through
  ``rw_array`` and ``with_rw_slice``.
* **Selections.** ``None`` is every row or column. An index array becomes
  ``Selection::ordered`` on an axis whose order is the order of the result
  (``cols`` of the sandwich, the output axis of a product), and
  ``Selection::unordered`` on an axis that is summed over, where an array
  listing every entry counts as all of them (:ref:`selection`).
* **GIL.** The kernel runs inside ``py.detach``; the module is ``gil_used =
  false``.
* **Errors.** An index outside its axis is a ``kernels::IndexError``, which
  becomes Python's ``IndexError``.
* **Results.** The sandwich and the sums of squares return a new array; the
  matrix-vector products *add* into an ``out`` the caller supplies.

The Python callers are ``DenseMatrix`` (``sandwich``, ``_matvec_helper``,
``_get_col_stds``) and ``CategoricalMatrix``. ``StandardizedMatrix`` reaches
the dense kernels through the ``_centered_`` methods, passing its shifts as
``center``.

Building and testing
--------------------

``setup.py`` builds the crate with ``setuptools-rust``; ``pixi run
postinstall`` is an editable release build (``TABMAT_DEBUG=1`` for a debug
one). ``cargo test`` runs the Rust tests: each kernel module checks the
kernels against plain reference loops over random shapes, subsets, layouts
and thread counts, and that repeated runs agree bit for bit. ``pixi run
test`` runs the Python tests.

.. note::

   If the Python version of the build environment changes, cargo may keep
   ``pyo3`` built for the old one and the extension crashes on import. Delete
   ``target/`` and rebuild.
