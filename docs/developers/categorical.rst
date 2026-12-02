The categorical kernels
=======================

The kernels of ``kernels/categorical.rs`` work on a ``CategoricalMatrix``.
A ``CategoricalMatrix`` is stored as ``indices``: one ``int32`` per row, the
column of that row's single nonzero entry (a one), or ``-1`` for a missing
value. With ``drop_first`` the first category is the dropped reference
level, and the columns are the categories shifted down by one. The kernels
never see a matrix, only this array.

Two kinds of kernel, ``MAY_SKIP``
---------------------------------

Every product exists in two flavours, specialised at compile time by the
const generic ``MAY_SKIP``:

* ``MAY_SKIP = false``: the category is the column, with no check at all.
* ``MAY_SKIP = true`` (``drop_first`` or ``has_missings``): the category is
  shifted by ``drop_first`` and a negative result (the dropped category, or
  ``-1``) skips the row.

``category_column::<MAY_SKIP>(index, drop_first)`` in ``kernels/mod.rs`` is
that rule. The bindings pick the flavour with ``with_may_skip!``. Keeping the
plain flavour free of the check was measured; see :ref:`h-may-skip`.

The column a category gives is not checked against the number of columns
separately: the kernels index ``out`` or ``v`` with it through
``get(col).ok_or(IndexError::new("category", n_cols))?``, so that one bounds
check per row is the error, on data the loop reads anyway. The other arrays
are sliced to the same length beforehand so that this one comparison also
covers their accesses.

``transpose_matvec``: a scatter
-------------------------------

``transpose_matvec::<F, MAY_SKIP>(indices, other, out, rows, cols,
drop_first)`` computes ``out[col(indices[r])] += other[r]`` over the selected
rows, skipping columns that are not in ``cols`` (a ``Vec<bool>`` mask built
by ``col_mask``, validated with ``check_indices``). The loop body is
``scatter``, ``#[inline(always)]`` over an iterator of ``(category, value)``
pairs: a zip of the two arrays for all rows, or a gather through the row
subset (each row index checked by ``get``).

Rows scatter into arbitrary columns, so threads cannot own parts of ``out``.
The kernel runs under ``row_partials``: every thread takes a contiguous range
of rows and scatters into its own copy of ``out``, and the copies are added
in thread order (:ref:`partial-sums`). It runs on one thread, directly on
``out``, below ``PARALLEL_MIN_ROWS`` rows or when ``out`` has more entries
than there are rows.

The categorical sandwich is this kernel too. With one nonzero per row,
``cat.T @ diag(d) @ cat`` is diagonal, and its diagonal is ``cat.T @ d``:
the binding ``sandwich_categorical`` calls ``transpose_matvec`` with ``d``
and the row selection, and returns the diagonal as a vector.

``matvec``: a gather
--------------------

``matvec::<F, MAY_SKIP>(indices, other, out, cols, drop_first)`` computes
``out[r] += other[col(indices[r])]`` for every row, skipping columns not in
``cols``. Each row writes only its own entry of ``out``, so the rows are
simply split between the threads: ``out`` and ``indices`` are cut into
chunks of ``VALIDATE_CHUNK`` (1024) rows, zipped, and handed to rayon with
``with_min_len(PARALLEL_MIN_ROWS / VALIDATE_CHUNK)``, i.e. at least 16384
rows per job. Each chunk is a plain loop in a ``move`` closure, so that the
compiler keeps ``other``, the mask and ``n_cols`` in registers.

.. figure:: /_static/developers/categorical.svg
   :width: 100%
   :target: ../_static/developers/categorical.svg
   :alt: The scatter of transpose_matvec with per-thread copies of out, and
         the gather of matvec with chunks of rows.

   The two traversals over the rows of a categorical matrix (12 rows, 4
   columns, 3 threads). Top: the scatter; each thread's rows go to arbitrary
   columns, so each thread has its own copy of ``out``. Bottom: the gather;
   each chunk of rows reads ``v`` at its categories and writes its own
   entries of ``out``.

The CSR helpers
---------------

``csr_structure(indices, drop_first)`` returns the CSR ``indices`` and
``indptr`` of the matrix with the dropped category and the missing rows
left out (one entry per row whose shifted category is non-negative), and
``kept_data(indices, d, drop_first)`` the entries of ``d`` at those rows:
together the CSR form of ``diag(d) @ cat`` that ``categorical.multiply``
returns. Both are serial and generic over the value type, which is why
``multiply`` dispatches on seven dtypes.
