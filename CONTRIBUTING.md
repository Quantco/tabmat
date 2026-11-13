# Contributing and Development

Hello! And thanks for exploring tabmat more deeply. Please see the issue tracker and pull requests tabs on Github for information about what is currently happening. Feel free to post an issue if you'd like to get involved in development and don't really know where to start -- we can give some advice.

We welcome contributions of any kind!

- New features
- Feature requests
- Bug reports
- Documentation
- Tests
- Questions

## Pull request process

- Before working on a non-trivial PR, please first discuss the change you wish to make via issue, Slack, email or any other method with the owners of this repository. This is meant to prevent spending time on a feature that will not be merged.
- Please make sure that a new feature comes with adequate tests. If these require data, please check if any of our existing test data sets fits the bill.
- Please make sure that all functions come with proper docstrings. If you do extensive work on docstrings, please check if the documentation renders them correctly. ReadTheDocs builds on every commit to an open pull request. You can see whether the documentation has successfully built in the "checks" section of the PR. Once the build finishes, your documentation should be accessible by clicking the "details" link next to the check in the GitHub interface and will appear at a URL like: `https://tabmat--###.org.readthedocs.build/en/###/` where `###` is the number of your PR.
- Please make sure you have our pre-commit hooks installed.
- If you fix a bug, please consider first contributing a test that _fails_ because of the bug and then adding the fix as a separate commit, so that the CI system picks it up.
- Please add an entry to the change log and increment the version number according to the type of change. We use semantic versioning. Update the major if you break the public API. Update the minor if you add new functionality. Update the patch if you fixed a bug. All changes that have not been released are collected under the date `unreleased`.

## Releases

- We make package releases infrequently, but usually any time a new non-trivial feature is contributed or a bug is fixed. To make a release, just open a PR that updates the change log with the current date. Once that PR is approved and merged, you can create a new release on [GitHub](https://github.com/Quantco/tabmat/releases/new). Use the version from the change log as tag and copy the change log entry into the release description. New releases on GitHub are automatically deployed to the QuantCo conda channel.

## Install for development

We use [pixi](https://prefix.dev/) for setting up the project dependencies. [Install it](https://pixi.sh/latest/#installation) first if you do not have it already. The following commands will set up the project for development:

```bash
git clone git@github.com:Quantco/tabmat.git
cd tabmat

# Set up our pre-commit hooks for ruff, mypy and rustfmt.
pixi run pre-commit-install

# Set up a pixi environment with the dependencies and install the package in editable mode.
pixi run postinstall

# If you want to install the dependencies necessary for benchmarking against other GLM packages:
pixi run -e benchmark postinstall

# If you want to work on the documentation:
pixi run -e docs postinstall

# You can run any command in the pixi environment with `pixi run <command>`. For example:
pixi run [-e ENVIRONMENT] ipython

# Alternatively, you can create a shell with the pixi environment activated:
pixi shell

# A number of pixi tasks are available for commonly used commands.
# You can run them with `pixi run <task>`.
# To get a list of available tasks, run:
pixi task list
```

## Compiled extensions

The compiled kernels are written in Rust and built with [PyO3](https://pyo3.rs) and [setuptools-rust](https://setuptools-rust.readthedocs.io). All Rust code is one crate (the `Cargo.toml` at the repository root, sources in `src/tabmat/crabmat/`) that builds a single extension module, `tabmat.crabmat`, so that every kernel shares one rayon thread pool; the kernels are plain Rust functions over slices and `ndarray` views in `src/tabmat/crabmat/kernels/` (`kernels/mod.rs` holds what they share: element type traits, index validation, the thread pool setup and the deterministic parallel reductions; each kernel file carries a reference implementation that `cargo test` checks it against), and the binding modules next to that directory (`categorical.rs`, `dense.rs`, `sparse.rs`, `split.rs`, with the shared dtype dispatch and argument coercion in `boundary.rs`) only translate between numpy arrays and the kernels. Each binding module is a submodule of the extension (`tabmat.crabmat.categorical`, `tabmat.crabmat.dense`, `tabmat.crabmat.sparse` and `tabmat.crabmat.split`), and the rest of tabmat imports the kernels from there. Building from source needs a Rust toolchain (and a C compiler as its linker); the pixi environments provide both, and `pixi run postinstall` builds everything. The build is configured in `pyproject.toml` alone (setuptools with setuptools-rust and setuptools-scm, no `setup.py`); it always builds the optimised extension, also for an editable install, and `SETUPTOOLS_RUST_CARGO_PROFILE=dev pixi run postinstall` builds a debug one instead. If you build outside pixi, install Rust with [rustup](https://rustup.rs) and make sure `cargo` is on your `PATH`.

The kernels are parallelised with rayon. The number of threads follows `RAYON_NUM_THREADS`, then `OMP_NUM_THREADS`, then the number of cores. SIMD code uses the `pulp` crate, which detects the instruction set at run time.

`pixi run cargo fmt` and `pixi run cargo clippy --all-targets -- -D warnings` format and lint the Rust code, and `pixi run cargo test` runs the kernels' reference tests; CI runs all three.

If you have an editable install from before the kernels were moved to `tabmat.crabmat`, delete the leftover `src/tabmat/ext/` directory: git does not remove the compiled modules in it, since they are untracked.

## Testing and continuous integration
The test suite is in `tests/`. A pixi task is available to run the tests:

```bash
pixi run test
```

## Developing the documentation

The documentation is built with [Zensical](https://zensical.org/), using [mkdocstrings](https://mkdocstrings.github.io/) to render the API reference from the docstrings. To develop the documentation, run

```bash
pixi run -e docs docs
```

and navigate to <http://localhost:8000> to view the documentation. It is rebuilt automatically whenever a file changes. To build the documentation once and treat warnings as errors, as in CI, run `pixi run -e docs docs-build`.

Docstrings follow the [numpy docstring style guide](https://numpydoc.readthedocs.io/en/latest/format.html#docstring-standard) and use Markdown. Code is written as `` `code` `` and cross-references to other objects as ``[`DenseMatrix`][tabmat.DenseMatrix]``.

## Conda-forge packaging

See [the feedstock on GitHub here](https://github.com/conda-forge/tabmat-feedstock).

See the packaging and maintenance advice [here](https://conda-forge.org/docs/maintainer/adding_pkgs.html#the-staging-process) and [here](https://conda-forge.org/docs/maintainer/updating_pkgs.html).
