The dense sandwich
==================

``sandwich(x, d, rows, cols)`` in ``kernels/dense.rs`` computes
``(X - center)[rows, cols].T @ diag(d[rows]) @ (X - center)[rows, cols]``.
Entry ``(i, j)`` is column ``i`` dotted with column ``j`` times ``d``. Only the
lower triangle is computed; ``mirror_lower_triangle`` fills the upper one.
The overview introduces the panels and the register tile.

The walk: ``Sandwich::walk``
----------------------------

.. code-block:: text

   for x_rows in x_row_blocks:                      // X_ROW_BLOCK = 512 rows
       L = every selected column over x_rows        // packed, or borrowed from X
       for out_cols in out_col_blocks:              // OUT_COL_BLOCK = 512 columns
           R = d * L[out_cols]
           for out_rows in blocks of OUT_ROW_BLOCK = 32 rows, from out_cols.start down:
               TriangleBlock { l: L[out_rows], r: R, out[out_rows, out_cols] }

``L`` is borrowed from ``X`` when ``reads_x_in_place``: all rows, no center,
Fortran order. Either way it is a ``Vec<&[F]>``, a slice per column, so the
rest of the walk does not know where the columns came from. ``R`` is
``d * L``, so every entry of ``X`` is gathered at most once per call.

The sandwich-walk figure in the overview shows this at toy sizes.

Inside a block: ``TriangleBlock``
---------------------------------

``TriangleBlock`` is what ``pulp`` dispatches. It covers its block of ``out``
in sweeps of ``SWEEP_COLS`` (128) columns; within a sweep, rows of 4, then 2,
then 1 (``tile_rows``), each row cut at the diagonal, and each row's columns
in the widest tile that fits, then narrower ones (``tile_cols``).
``whole_steps`` gives the starts of the tiles that fit and the rest.

.. figure:: /_static/developers/triangle-sweep.svg
   :width: 100%
   :target: ../_static/developers/triangle-sweep.svg
   :alt: A 14 x 24 block of out covered by numbered register tiles of widths
         6, 4, 2 and 1, in two sweeps, cut at the diagonal.

   The order of the tiles in one block (toy sizes, 32 registers). All rows
   of a sweep are done before the next sweep, so the sweep's ``R`` columns
   stay in cache. Hatched entries above the diagonal are overwritten by the
   mirror.

``dot_tile::<IB, JB>`` keeps one vector accumulator per entry of its
``IB x JB`` rectangle; ``tile_fits`` (``IB * JB + JB < REGISTER_COUNT``)
picks the widths. With 32 registers (NEON, AVX-512) every row height uses
widths 6, 4, 2, 1; with 16 (AVX2) rows of 4 use 3, 2, 1, rows of 2 use 4, 2,
1. Since every entry has its own accumulator, the tile shapes never change
the result.

Threads: ``Split``
------------------

``sandwich`` uses all threads above ``PARALLEL_MIN_TERMS`` (two million)
terms, ``n_rows * n_cols * (n_cols + 1) / 2``. ``Split::new`` then picks the
level the threads share:

``Split::XRows``
   Each worker takes a contiguous share of the row blocks of ``X``
   (``Blocks::part``) and walks it alone into a private ``out``;
   ``partial_sums`` adds them. Chosen when the copies of ``out`` are at most
   twice the part of ``X`` read (``workers * n_cols <= 2 * n_rows``) and there
   are enough row blocks (``2 * x_blocks >= min(out_blocks, threads)``), and
   always on one thread.

``Split::OutRows``
   One walk; the panel columns are packed in parallel and the
   ``TriangleBlock``\ s of a column block, which own disjoint rows of
   ``out``, are split between the threads.

.. figure:: /_static/developers/sandwich-split.svg
   :width: 100%
   :target: ../_static/developers/sandwich-split.svg
   :alt: Left: blocks of rows of X shared out to four workers, each with a
         private copy of out. Right: one walk with L, R and the row blocks of
         out split between threads.

   The two splits with four threads; colours are threads.

Either way each entry of ``out`` receives the row blocks of ``X`` in order,
so the result depends only on the number of workers. The measurements are in
:ref:`h-split`.

.. admonition:: Evaluation

   Centering happens when ``L`` is packed, so a centered product cannot
   borrow ``L`` from ``X``. Centering in the tile instead was measured on the
   Mac only: it pays on narrow matrices and costs on wide ones
   (:ref:`h-center`).
