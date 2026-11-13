<!--
Versioning follows semantic versioning, see also
https://semver.org/spec/v2.0.0.html. The most important bits are:
* Update the major if you break the public API
* Update the minor if you add new functionality
* Update the patch if you fixed a bug
-->

# Changelog

## 4.3.3 - unreleased

**Bug fix:**

- [`tabmat.SparseMatrix.transpose_matvec`][tabmat.SparseMatrix.transpose_matvec] now returns the columns in the order of `cols` if `cols` lists all columns in a different order, like [`tabmat.DenseMatrix.transpose_matvec`][tabmat.DenseMatrix.transpose_matvec] and [`tabmat.StandardizedMatrix.transpose_matvec`][tabmat.StandardizedMatrix.transpose_matvec] since 4.3.2. It used to return them in their original order with a one-dimensional vector.
- [`tabmat.SparseMatrix.matvec`][tabmat.SparseMatrix.matvec] and [`transpose_matvec`][tabmat.SparseMatrix.transpose_matvec] take a vector of any dtype and promote like scipy: a vector whose dtype differs from the matrix's is multiplied by scipy, so that, for example, a `float64` vector and a `float32` matrix give a `float64` result. A one-dimensional vector (or a single column) of another floating point dtype used to raise, and so did an `out` of another dtype without row or column restrictions. Several columns of a vector of the matrix's dtype now go through the compiled kernels one column at a time instead of through scipy.
- [`tabmat.SparseMatrix.sandwich`][tabmat.SparseMatrix.sandwich] returns the right matrix when `cols` is not in increasing order or lists a column more than once, like [`tabmat.DenseMatrix.sandwich`][tabmat.DenseMatrix.sandwich]. It used to compute one triangle in the order of the column indices and mirror it in the order of `cols`, so that with any other order only the diagonal was right. [`tabmat.SparseMatrix.sandwich_dense`][tabmat.SparseMatrix.sandwich_dense] (and the cross sandwich of a sparse and a dense matrix) returned zeros for all but the last occurrence of a sparse column listed more than once.

**Other changes:**

- [`tabmat.CategoricalMatrix`][tabmat.CategoricalMatrix] validates indices passed together with `categories` with NumPy's `min` and `max` instead of Python's built-in functions, which makes construction faster for large inputs.
- The dense kernels (`tabmat.crabmat.dense`: the dense sandwich product, `matvec`, `transpose_matvec` and the weighted sums of squares used by [`tabmat.DenseMatrix.standardize`][tabmat.DenseMatrix.standardize], including their centered variants) are now written in Rust as well. Where threads add to the same result, each adds to a private copy and the copies are summed in a fixed order instead of with atomic adds, so results depend on the number of threads but no longer on their timing. Row and column index arrays are validated against the shape of the matrix, and a non-contiguous `X` is read in place instead of being rejected.
- The dense sandwich kernel keeps the blocked algorithm of the C++ kernel, with its register tile written against the `pulp` crate (portable SIMD with runtime dispatch). It gathers every entry of `X` at most once per call (its second panel is the first one times `d`), reads a Fortran-ordered `X` in place when all rows are used and there is no center, and chooses from the shape whether the threads split the rows of `X` or the rows of the result; tall, narrow matrices are up to 1.6x faster. The dense matrix-vector kernels and the weighted sums of squares are one implementation that works on four columns or rows at a time, whichever direction is contiguous, and splits the work between the threads along the axis whose blocks own their part of the result unless the other axis offers far more blocks: `transpose_matvec` on Fortran-ordered data and all restricted products are up to 2x faster on one thread, products on short, wide matrices several times faster on many threads, and the weighted column variances of [`tabmat.DenseMatrix.standardize`][tabmat.DenseMatrix.standardize] 4-6x faster on one thread.
- The categorical kernels (`tabmat.crabmat.categorical`) are now written in Rust (PyO3 + rayon) instead of Cython + C++, as the first step of moving the compiled kernels to Rust. Their results are unchanged, except that an out-of-range row, column or category index now raises `IndexError` instead of reading out of bounds; the kernels live in the extension module `tabmat.crabmat` (built to hold every Rust kernel family as a submodule, sharing one thread pool). Building from source now requires a Rust toolchain (`cargo`) in addition to a C++ compiler. The number of threads follows `RAYON_NUM_THREADS`, falling back to `OMP_NUM_THREADS` and then to the number of cores.
- The package is built from `pyproject.toml` alone: `setup.py` is gone, and the `TABMAT_DEBUG` switch for a debug build of the compiled extension is replaced by setuptools-rust's `SETUPTOOLS_RUST_CARGO_PROFILE=dev`.
- The internal interface between the Python layer and the compiled kernels was cleaned up: the kernels moved from the `tabmat.ext` package to the submodules of the extension module `tabmat.crabmat` (`categorical`, `dense`, `sparse` and `split`), the `_fast`/`_complex` pairs of the categorical kernels are one function each taking `drop_first` and `has_missings`, arguments that only existed to select a Cython fused type (`dtype`, `ncols`, `is_c_contiguous`, the index arrays of the unrestricted sparse products) are gone, the test-only `_sandwich_cat_cat_limited_rows_cols` is removed, the functions are named after the product they compute (`sandwich`, `sandwich_dense`, `matvec`, `transpose_matvec`, `weighted_square_sums`), the matrix-vector products add to an `out` with an entry for every row (or column) of the matrix, row and column selections are optional (`None` for all), index arrays are accepted as `int32` or `int64` everywhere, and every function has a docstring. These functions are not part of the public API.
- The split kernels (the categorical x dense cross product including its centered variant and the categorical x categorical and categorical x sparse cross products, now in `tabmat.crabmat.categorical`, and the column bookkeeping of [`tabmat.SplitMatrix`][tabmat.SplitMatrix] in `tabmat.crabmat.split`) are now written in Rust as well. The cross product of two categorical matrices with a result larger than the number of rows now runs on one thread instead of summing a per-thread copy of the result, which makes it up to 30x faster for many categories. With that, no Cython or C++ code is left in tabmat: Cython, xsimd, jemalloc and OpenMP are no longer build or run time dependencies, and building from source needs only a Rust toolchain (plus a C compiler as its linker).
- The sparse kernels (`tabmat.crabmat.sparse`: the sparse sandwich product, the sparse x dense cross product including its centered variant, the CSR/CSC matrix-vector products and the standardisation helper) are now written in Rust as well, with the same blocking and summation order as the C++ kernels; the per-thread partial results of the sparse x dense product are summed in a fixed order instead of with atomic adds, index arrays and the structure of the sparse matrices are validated where the kernels read them (a malformed matrix raises `IndexError`), and index subsets are accepted in either integer dtype. `jemalloc` is no longer needed.

## 4.3.2 - 2026-11-20

**Bug fix:**

- [`tabmat.StandardizedMatrix.sandwich`][tabmat.StandardizedMatrix.sandwich], [`matvec`][tabmat.StandardizedMatrix.matvec] and [`transpose_matvec`][tabmat.StandardizedMatrix.transpose_matvec] are now accurate for dense columns whose means are large relative to their standard deviations, in a [`tabmat.DenseMatrix`][tabmat.DenseMatrix] or in the dense part of a [`tabmat.SplitMatrix`][tabmat.SplitMatrix] ([#414](https://github.com/Quantco/tabmat/issues/414)). They used to expand the products into uncentered terms that nearly cancel, which could lose all significant digits. The kernels that read dense data now subtract the column means as they go, including the kernels for the products of the dense part with the sparse and categorical parts, so this costs no copy of the data. For a dense matrix the sandwich product also becomes 1.2-2x faster; the other products keep about their speed.
- [`tabmat.StandardizedMatrix.astype`][tabmat.StandardizedMatrix.astype] no longer drops the scaling factors (`mult`) of the matrix.
- [`tabmat.DenseMatrix.transpose_matvec`][tabmat.DenseMatrix.transpose_matvec] and [`tabmat.StandardizedMatrix.transpose_matvec`][tabmat.StandardizedMatrix.transpose_matvec] now return the columns in the order of `cols` if `cols` lists all columns in a different order. They used to return them in their original order.
- [`tabmat.CategoricalMatrix.matvec`][tabmat.CategoricalMatrix.matvec], [`transpose_matvec`][tabmat.CategoricalMatrix.transpose_matvec] and [`sandwich`][tabmat.CategoricalMatrix.sandwich] now accept vectors that are read-only or in non-native byte order ([#565](https://github.com/Quantco/tabmat/issues/565)). They used to raise Cython buffer errors. `transpose_matvec` also returned wrong results for non-contiguous vectors, such as `vec[::2]`; it now copies them to a contiguous array first.
- The matrix products of [`tabmat.DenseMatrix`][tabmat.DenseMatrix], [`tabmat.SparseMatrix`][tabmat.SparseMatrix], [`tabmat.SplitMatrix`][tabmat.SplitMatrix] and [`tabmat.StandardizedMatrix`][tabmat.StandardizedMatrix] now accept read-only vectors and vectors in non-native byte order as well, like those of `CategoricalMatrix`. `sandwich` returned wrong results for a non-contiguous `d` (e.g. `d[::2]`) and `SplitMatrix.transpose_matvec` for a non-contiguous vector; they now copy it first. [`tabmat.SparseMatrix`][tabmat.SparseMatrix] (and matrices that contain one) no longer raise for `transpose_matvec` and `sandwich` when built from read-only arrays, such as the arrays of a pandas DataFrame with copy-on-write. A non-contiguous `out` raises an error instead of giving wrong results.

**Other changes:**

- The dense matrix-vector kernels used for row or column restrictions are vectorized along the direction that is not restricted, which makes most restricted products on dense data faster, by up to 2x.
- The C++ kernels are now plain C++17 templates: template parameters and `if constexpr` replace the variants that used to be generated with Mako, so `mako` is no longer a build dependency and no source files are generated at build time. The generated code is unchanged in structure and the test suite is untouched.
- [`tabmat.StandardizedMatrix.sandwich`][tabmat.StandardizedMatrix.sandwich] forms one outer product for the terms from the shift, added in place, instead of four `n_cols x n_cols` temporaries, which makes it faster for wide matrices.
- [`tabmat.StandardizedMatrix.transpose_matvec`][tabmat.StandardizedMatrix.transpose_matvec] no longer copies the vector and the shift and scaling factors with fancy indexing when `rows` or `cols` is `None`, which makes it about 1.25x faster for a [`tabmat.SplitMatrix`][tabmat.SplitMatrix].
- The sandwich product of the categorical and the sparse parts of a [`tabmat.SplitMatrix`][tabmat.SplitMatrix] uses a dedicated parallel kernel instead of scipy sparse matrix products, which makes it about 3-30x faster, depending on the shapes.
- The documentation is now built with Zensical and mkdocstrings instead of Sphinx. The changelog and the docstrings are now written in Markdown. The documentation build treats warnings as errors and runs in CI.

## 4.3.1 - 2026-11-05

**Bug fix:**

- Fixed [`tabmat.CategoricalMatrix.multiply`][tabmat.CategoricalMatrix.multiply] for matrices with a single row, which failed because `np.squeeze` reduced the multiplier to a 0-d array.
- [`tabmat.CategoricalMatrix.unpack`][tabmat.CategoricalMatrix.unpack] no longer emits a `DeprecationWarning` caused by internally accessing the deprecated `cat` property.
- Slicing a [`tabmat.DenseMatrix`][tabmat.DenseMatrix] no longer emits a spurious warning about non-contiguous input.

**Other changes:**

- Require Python>=3.11, since conda-forge no longer supports Python 3.10. No Python 3.10 wheels are built or uploaded to PyPI any more.
- Added `py315` test environment and a conda package build for Python 3.15, and added the Python 3.14 and 3.15 classifiers.
- Removed the `py310` test environment and moved the `oldies` environment and the conda package builds from Python 3.10 to 3.11. The `oldies` pins for pandas (1.5.3), scipy (1.9.3) and setuptools (65) were raised to the oldest releases with Python 3.11 builds.
- Raised ruff's target version to Python 3.11 and modernized type annotations.


## 4.3.0 - 2026-10-30

**New feature:**

- Numerical factors now record formulaic's `spans_intercept` in the model spec's `encoder_state`. For example, this shows whether `bs()` dropped its first basis function.

**Bug fixes:**

- Fixed compatibility with polars 2.0, which removed `Series.cat.get_categories()`.

**Other changes:**

- Clarified that `sparse_threshold` is used to sparsify numerical columns and is not used to densify columns that are already sparse.
- Fixed the benchmark harness silently recording zero timings and memory under pandas 3, where the chained assignment it used is rejected by copy-on-write.
- [`from_df`][tabmat.from_df] now builds its sparse block directly from pandas sparse columns instead of densifying them first, which makes construction much faster and uses memory proportional to the number of stored values rather than to the full block. Sparse columns whose fill value is not 0 are now stored as dense with a warning, since [`SparseMatrix`][tabmat.SparseMatrix] only represents a fill value of 0.
- We disabled fast math to avoid invalid results (e.g., when dividing by zero).


## 4.2.1 - 2026-02-04

**Bug fixes:**

- Fixed methods `_cross_categorical`, `_cross_sandwich`,  `multiply`, `tocsr` of `CategoricalMatrix` and function `_sandwich_cat_cat_limited_rows_cols` to operate on read-only buffers as well.


## 4.2.0 - 2026-01-13

**New feature:**

- [`tabmat.from_formula`][tabmat.from_formula] now also supports any dataframe supported by narwhals.

**Other changes:**

- Require Python>=3.10.


## 4.1.5 - 2025-12-17

**Other changes:**

- Restore building wheels for Intel-based macOS systems.


## 4.1.4 - 2025-12-16

**Other changes:**

- [`tabmat.from_df`][tabmat.from_df] now avoids unnecessary copies of dense arrays, but still ensures that the results are contiguous (C or F order).
- We now use `narwhals`' v2 API for data frame handling.


## 4.1.3 - 2025-11-12

**Bug fixes:**

- Fixed [`CategoricalMatrix.transpose_matvec`][tabmat.CategoricalMatrix.transpose_matvec] to operate on read-only buffers as well.
- Fixed incorrect calculation of the shape of a [`CategoricalMatrix`][tabmat.CategoricalMatrix] when initialized with zero categories and `drop_first=True`.


## 4.1.2 - 2025-07-17

**Bug fixes:**

- Fixed a bug which caused issues when constructing tabmat matrices from existing `ModelSpec`\s when they contained categorical columns with all levels dropped.
- We can now treat dedicated pandas string series - which are the defaults for strings since pandas 2.3 - as categoricals.


## 4.1.1 - 2025-01-30

**Bug fix:**

- A more robust `DenseMatrix._get_col_stds` results in more accurate [`StandardizedMatrix.sandwich`][tabmat.StandardizedMatrix.sandwich] results.

**Other changes:**

- Build wheel for pypi on python 3.13.
- Build and test with python 3.13 in CI.


## 4.1.0 - 2024-11-07

**New feature:**

- Added a new function, [`tabmat.from_df`][tabmat.from_df], to convert any dataframe supported by narwhals into a [`tabmat.SplitMatrix`][tabmat.SplitMatrix].

**Other changes:**

- Allow [`CategoricalMatrix`][tabmat.CategoricalMatrix] to be initialized directly with indices and categories.
- Added checks for dimension and `dtype` mismatch in `MatrixBasesandwich.sandwich`.

**Bug fix:**

- Fixed a bug in [`tabmat.CategoricalMatrix.standardize`][tabmat.CategoricalMatrix.standardize] that sometimes returned `nan` values for the standard deviation due to numerical instability if using `np.float32` precision.


## 4.0.1 - 2024-06-25

**Other changes:**

- Removed reference to the `.A` attribute and replaced it with `.toarray()`.
- Add support between formulaic and pandas 3.0.
- Support pypi release for numpy 2.0

## 4.0.0 - 2024-04-23

**Breaking changes**:

- To unify the API, [`DenseMatrix`][tabmat.DenseMatrix] does not inherit from `np.ndarray` anymore. To convert a [`DenseMatrix`][tabmat.DenseMatrix] to a `np.ndarray`, use [`DenseMatrix.unpack`][tabmat.DenseMatrix.unpack].
- Similarly, [`SparseMatrix`][tabmat.SparseMatrix] does not inherit from `sps.csc_matrix` anymore. To convert a [`SparseMatrix`][tabmat.SparseMatrix] to a `sps.csc_matrix`, use [`SparseMatrix.unpack`][tabmat.SparseMatrix.unpack].

**New features:**

- Added column name and term name metadata to [`MatrixBase`][tabmat.MatrixBase] objects. These are automatically populated when initializing a [`MatrixBase`][tabmat.MatrixBase] from a `pandas.DataFrame`. In addition, they can be accessed and modified via the [`MatrixBase.column_names`][tabmat.MatrixBase.column_names] and [`MatrixBase.term_names`][tabmat.MatrixBase.term_names] properties.
- Added a formula interface for creating tabmat matrices from pandas data frames. See [`tabmat.from_formula`][tabmat.from_formula] for details.
- Added support for missing values in [`CategoricalMatrix`][tabmat.CategoricalMatrix] by either creating a separate category for them or treating them as all-zero rows.
- Added support for handling missing categorical values in pandas data frames.

**Bug fix:**

- Added cython compiler directive `legacy_implicit_noexcept = True` to fix performance regression with cython 3.

**Other changes:**

- Refactored the pre-commit hooks to use ruff.
- Refactored [`CategoricalMatrix.transpose_matvec`][tabmat.CategoricalMatrix.transpose_matvec] to be deterministic when using OpenMP.
- Adjusted transformation to sparse format in [`tabmat.from_pandas`][tabmat.from_pandas] to future changes in pandas.

## 3.1.13 - 2023-10-17

**Other changes:**

- Pypi release is now done using trusted publisher.
- Fix build and upload of `x86_64` wheels on Linux.

## 3.1.12 - 2023-10-16

**Other changes:**

- Fixed macos arm64 wheels with proper linkage.

## 3.1.11 - 2023-10-13

**Other changes:**

- Improve the performance of `from_pandas` in the case of low-cardinality categorical variables.
- Require Python>=3.9 in line with [NEP 29](https://numpy.org/neps/nep-0029-deprecation_policy.html#support-table)
- Build and test with Python 3.12 in CI.
- Fixed macos arm64 wheels with proper linkage.

## 3.1.10 - 2023-06-23

**Bug fixes:**

- We fixed a bug in the dense sandwich product, which would previously segfault for very large matrices.
- Fixed the column order when initializing a `SplitMatrix` from a list containing other `SplitMatrix` objects.
- Fixed `getcol` not respecting the `drop_first` attribute of a `CategoricalMatrix`.

## 3.1.9 - 2023-06-16

**Other changes:**

- Support building on architectures that are unsupported by xsimd.

## 3.1.8 - 2023-06-13

**Other changes:**

- The C++ types have been refactored. Loop indices are now using the `Py_ssize_t` type. Integers now have a templated type as well.
- The documentation for `matvec` and `matvec_transpose` has been updated to reflect actual behavior.
- Checks for dimension mismatch in `matvec` and `matvec_transpose` arguments have been added.
- Remove upper pin on xsimd.

## 3.1.7 - 2022-03-28

**Bug fix:**

- We fixed a bug in the cross sandwich product, which would previously segfault for very large matrices.

## 3.1.6 - 2022-03-27

**Bug fix:**

- We fixed a bug in the dense sandwich product, which would previously segfault for very large F-contiguous matrices.

## 3.1.5 - 2022-03-20

**Bug fix:**

- We fixed a bug in the dense matrix-vector and sandwich products, which would previously segfault for very large matrices.


## 3.1.4 - 2022-02-07

**Bug fix:**

- Fixed the loading of jemalloc in Apple Silicon wheels.


## 3.1.3 - 2022-01-26

**Other changes:**

- Build and upload wheels for Apple Silicon.


## 3.1.2 - 2022-07-01

**Other changes:**

- Next attempt to build wheel for PyPI without `march=native`.


## 3.1.1 - 2022-07-01

**Other changes:**

- Add Python 3.10 support to CI (remove Python 3.6).
- Build wheel for PyPI without `march=native`.


## 3.1.0 - 2022-03-07

**New feature**

- [`tabmat.CategoricalMatrix`][tabmat.CategoricalMatrix] now accepts a `drop_first` argurment. This allows the user to drop the first column of a CategoricalMatrix to avoid multicollinearity problems in unregularized models.
- [`tabmat.StandardizedMatrix`][tabmat.StandardizedMatrix] and [`tabmat.MatrixBase`][tabmat.MatrixBase] now support the `multiply` method.


## 3.0.8 - 2022-01-03

**Bug fix**

- Always use 64bit integers for indexing in `tabmat.ext.sparse.sparse_sandwich` to avoid segmentation faults on very wide problems.


## 3.0.7 - 2021-11-23

**Bug fix**

- Disable the use of static TLS in the Linux wheels to avoid issues with too small TLS on some distributions.

## 3.0.6 - 2021-11-11

**Bug fix**

- We fixed a bug in [`tabmat.SplitMatrix.matvec`][tabmat.SplitMatrix.matvec], where incorrect matrix vector products were computed when a `SplitMatrix` did not contain any dense components.


## 3.0.5 - 2021-11-05

**Other changes**

- We are now specifying the run time dependencies in `setup.py`, so that missing dependencies are automatically installed from PyPI when installing `tabmat` via pip.

## 3.0.4 - 2021-11-03

**Other changes**

- tabmat is now available on PyPI and will be automatically updated when a new release is published.

## 3.0.3 - 2021-10-15

**Bug fix**

- We now support `xsimd>=8` and support alternative jemalloc installations.


## 3.0.2 - 2021-10-14

**Bug fix**

- Allow to link to alternatively suffixed jemalloc installation to work around [#113](https://github.com/Quantco/tabmat/issues/113) .

## 3.0.1 - 2021-10-07

**Bug fix**

- The license was mistakenly left as proprietary. Corrected to BSD-3-Clause.

**Other changes**

- ReadTheDocs integration.
- CONTRIBUTING.md
- Correct pyproject.toml to work with PEP-517

## 3.0.0 - 2021-10-07

**Breaking changes**:

- The package has been renamed to `tabmat`. CELEBRATE!
- The `one_over_var_inf_to_val` function has been made private.
- The `csc_to_split` function has been re-named to [`tabmat.from_csc`][tabmat.from_csc] to match the [`tabmat.from_pandas`][tabmat.from_pandas] function.
- The `tabmat.MatrixBase.get_col_means` and `tabmat.MatrixBase.get_col_stds` methods have been made private.
- The `cross_sandwich` method has also been made private.

**Bug fix**

- [`StandardizedMatrix.transpose_matvec`][tabmat.StandardizedMatrix.transpose_matvec] was giving the wrong answer when the `out` parameter was provided. This is now fixed.
- `SplitMatrix.__repr__` now calls the `__repr__` method of component matrices instead of `__str__`.

**Other changes**

- Optimized the [`tabmat.SparseMatrix.matvec`][tabmat.SparseMatrix.matvec] and [`tabmat.SparseMatrix.transpose_matvec`][tabmat.SparseMatrix.transpose_matvec] for when `rows` and `cols` are None.
- Implemented `CategoricalMatrix.__rmul__`
- Reorganizing the documentation and updating the text to match the current API.
- Enable indexing the rows of a `CategoricalMatrix`. Previously `CategoricalMatrix.__getitem__` only supported column indexing.
- Allow creating a `SplitMatrix` from a list of any `MatrixBase` objects including another `SplitMatrix`.
- Reduced memory usage in [`tabmat.SplitMatrix.matvec`][tabmat.SplitMatrix.matvec].

## 2.0.3 - 2021-07-15

**Bug fix**

- In [`SplitMatrix.sandwich`][tabmat.SplitMatrix.sandwich], when a col subset was specified, incorrect output was produced if the components of the indices array were not sorted. `SplitMatrix.__init__` now checks for sorted indices and maintains sorted index lists when combining matrices.

**Other changes**

- `SplitMatrix.__init__` now filters out any empty matrices.
- [`StandardizedMatrix.sandwich`][tabmat.StandardizedMatrix.sandwich] passes `rows=None` and `cols=None` onwards to the underlying matrix instead of replacing them with full arrays of indices. This should improve performance slightly.
- `SplitMatrix.__repr__` now includes the type of the underlying matrix objects in the string output.

## 2.0.2 - 2021-06-24

**Bug fix**

Sparse matrices now accept 64-bit indices on Windows.


## 2.0.1 - 2021-06-20

**Bug fix**:

Split matrices now also work on Windows.


## 2.0.0 - 2021-06-17

**Breaking changes**:

We renamed several public functions to make them private. These include functions in `tabmat.benchmark` that are unlikely to be used outside of this package as well as

  - `tabmat.dense_matrix._matvec_helper`
  - `tabmat.sparse_matrix._matvec_helper`.
  - `tabmat.split_matrix._prepare_out_array`.


**Other changes**:

- We removed the dependency on `sparse_dot_mkl`. We now use `scipy.sparse.csr_matvec` instead of `sparse_dot_mkl.dot_product_mkl` on all platforms, because the former suffered from poor performance, especially on narrow problems. This also means that we removed the function `tabmat.sparse_matrix._dot_product_maybe_mkl`.
- We updated the pre-commit hooks and made sure the code is line with the new hooks.


## 1.0.6 - 2020-04-26

**Other changes**:

We are now also making releases for Windows.

## 1.0.5 - 2020-04-26

**Other changes**:

Still trying.

## 1.0.4 - 2020-04-26

**Other changes**:

We are trying to make releases for Windows.


## 1.0.3 - 2020-04-21

**Bug fixes:**

- Added a check that matrices are two-dimensional in the `SplitMatrix.__init__`
- Replace `np.int` with `np.int64` where appropriate due to NumPy deprecation of `np.int`.


## 1.0.2 - 2020-04-20

**Other changes:**

- Added Python 3.9 support.
- Use `scipy.sparse` dot product when MKL isn't available.

## 1.0.1 - 2020-11-25

**Bug fixes:**

- Handling for nulls when setting up a `CategoricalMatrix`
- Fixes to make several functions work with both row and col restrictions and out

**Other changes:**

- Added various tests and documentation improvements


## 1.0.0 - 2020-11-11

**Breaking change:**

- Rename `dot` to `matvec`. Our `dot` function supports matrix-vector multiplication for every subclass, but only supports matrix-matrix multiplication for some. We therefore rename it to `matvec` in line with other libraries.

**Bug fix:**

- Fix a bug in `matvec` for categorical components when the number of categories exceeds the number of rows.


## 0.0.6 - 2020-08-03

See git history.
