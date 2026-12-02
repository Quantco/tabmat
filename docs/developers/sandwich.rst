The dense sandwich
==================

``sandwich`` in ``kernels/dense.rs`` computes

.. code-block:: text

   sandwich(x, d, rows, cols) = (X - center)[rows, cols].T @ diag(d[rows]) @ (X - center)[rows, cols]

The result is a square matrix with a row and a column per selected column of
``X``. Entry ``(i, j)`` is a dot product over the selected rows:

.. code-block:: text

   out[i, j] = sum_r  (X[r, i] - c[i]) * d[r] * (X[r, j] - c[j])

that is, column ``i`` of the centered ``X`` dotted with column ``j`` times
``d``. The kernel is a blocked one in the style of BLIS: the two sides of each
dot product are made contiguous in *panels*, and a *register tile* computes a
small rectangle of dot products at a time from them. Only the lower triangle
(``j <= i``) is computed; ``mirror_lower_triangle`` copies it into the upper
one at the end.

The panels: ``L`` and ``R``
---------------------------

For a block of rows of ``X``:

* the **L panel** holds every selected column of ``X - center`` over those
  rows, each as a contiguous slice: ``l[j]`` is column ``j`` of ``out``'s
  left factor;
* the **R panel** holds ``d * l[j]`` for the columns of one column block of
  ``out``.

So ``out[i, j] += l[i] . r[j]`` for each block of rows, and the two panels are
the same columns, once without and once with ``d``. That is what keeps the
packing cheap: ``L`` is packed from ``X`` once per block of rows (gathering
the selected rows, subtracting the center: ``Centered::pack_column``), and
``R`` is a contiguous, vectorised multiply of ``L`` by ``d``. Every entry of
``X`` is gathered at most once per call.

``L`` is not even packed when ``X`` already holds its columns like that:
``Sandwich::reads_x_in_place`` is true when all rows are selected, there is no
center and the columns of ``X`` are contiguous (Fortran order). Then ``l[j]``
is a slice of column ``cols[j]`` of ``X``. In both cases ``l`` is a
``Vec<&[F]>``, one pointer per column for the current block of rows, so the
code after this point does not know where its columns came from.

The walk: ``Sandwich::walk``
----------------------------

``Sandwich`` holds the operands and the block plan: ``x_row_blocks``
(``Blocks`` over the selected rows, step ``X_ROW_BLOCK`` = 512) and
``out_col_blocks`` (over the columns of ``out``, step ``OUT_COL_BLOCK`` =
512). ``walk(arch, x_row_blocks, split, out)`` is the loop nest:

.. code-block:: text

   for x_rows in x_row_blocks:                  // in order
       l = pack (or borrow) every selected column over x_rows
       d = d[x_rows]                            // IndexBlock::values
       for out_cols in out_col_blocks:          // left to right
           r = d * l[out_cols]
           for out_rows in out_row_blocks(out_cols):   // OUT_ROW_BLOCK = 32 rows,
                                                       // from out_cols.start down
               TriangleBlock { l: l[out_rows], r, out: out[out_rows, out_cols],
                               diag: out_rows.start - out_cols.start }

``out_row_blocks(out_cols)`` is ``Blocks::new(out_cols.start..n_cols,
OUT_ROW_BLOCK)``: the row blocks of ``out`` at or below the diagonal block of
the column block. Because ``OUT_COL_BLOCK`` is a multiple of ``OUT_ROW_BLOCK``,
every column block starts at a row block, so the row blocks are the same for
every column block. The walk slices ``out`` to ``out[out_cols.start.., out_cols]``
and cuts it into chunks of ``OUT_ROW_BLOCK`` rows, which it zips with the row
blocks: each ``TriangleBlock`` owns its rectangle of ``out``.

.. figure:: /_static/developers/sandwich-walk.svg
   :width: 100%
   :target: ../_static/developers/sandwich-walk.svg
   :alt: X with three blocks of rows, the L panel of the middle block, the R
         panel of the first column block, and out with its row blocks
         numbered in visiting order.

   The walk at toy sizes (8 selected columns, blocks of 4 rows of ``X``,
   column blocks of 4 and row blocks of 2). For the current block of rows of
   ``X``, ``L`` holds all 8 columns and ``R`` the 4 columns of the first
   column block, times ``d``. The numbers in ``out`` are the order in which
   the ``TriangleBlock``\ s are visited for this block of rows; block 3 takes
   ``L[4..6]`` and all of ``R``. Above the diagonal nothing is accumulated.

At the real sizes, the ``L`` columns of one row block of ``out`` are 32
columns of 512 rows (128 KiB of ``float64``) and the ``R`` panel of a column
block is 512 columns of 512 rows (2 MiB); see :ref:`h-sandwich-blocks`.

Inside one block: ``TriangleBlock``
-----------------------------------

``TriangleBlock { l, r, out, diag }`` adds ``l[i] . r[j]`` to ``out[i, j]``
for the entries at or below the diagonal, which passes through column ``diag``
of its row 0. It implements ``pulp::WithSimd``: this is the operation that is
dispatched to the instruction set of the machine, and everything below it is
``#[inline(always)]``, so the tiles are compiled once per instruction set.

``with_simd`` walks the block in *sweeps* of ``SWEEP_COLS`` = 128 columns. In
each sweep it covers the rows with register tiles: first in rows of 4
(``tile_rows::<4>``), then the rows left over in rows of 2 and of 1. Each row
of tiles is cut at the diagonal: the rows ``i..i + IB`` stop at column
``diag + i + IB``, the end of the tile that holds their diagonal entries. The
columns of a row of tiles are covered by ``tile_cols`` with the widest tile
that fits (6 or 4 columns, or 3 where 4 does not fit; see ``tile_fits``
below), then narrower ones (2, 1) for the remainder. ``tiles(range, width)``
is the helper behind both: the starts of the ``width``-wide tiles that fit,
and the rest of the range.

.. figure:: /_static/developers/triangle-sweep.svg
   :width: 100%
   :target: ../_static/developers/triangle-sweep.svg
   :alt: A 14 x 24 block of out covered by numbered register tiles of widths
         6, 4, 2 and 1, in two sweeps, cut at the diagonal.

   The order of the register tiles in one ``TriangleBlock`` (toy sizes: 14
   rows, sweeps of 12 columns, ``diag = 13``; 32 registers). Within a sweep,
   all rows of tiles are done before the next sweep starts, so the ``R``
   columns of a sweep are reused for every row of tiles. Next to the
   diagonal, tiles compute a few entries above it (hatched); they are
   overwritten by the mirror at the end.

The register tile: ``dot_tile``
-------------------------------

``dot_tile::<S, F, IB, JB>(simd, l, r)`` computes the ``IB x JB`` dot products
``l[ir] . r[jr]`` of columns that all have one length. It keeps one vector
accumulator per product. Each step ``k`` loads vector ``k`` of each of the
``IB + JB`` columns and issues ``IB * JB`` fused multiply-adds: 24 on 10
loads for the 4 x 6 tile, against 16 on 8 for a 4 x 4 one. After the loop the
accumulators are summed horizontally and the scalar tails that do not fill a
vector are added. ``tile_cols`` then adds the ``IB x JB`` sums to ``out``.

.. figure:: /_static/developers/register-tile.svg
   :width: 100%
   :target: ../_static/developers/register-tile.svg
   :alt: Four L columns and six R columns walked one vector at a time into a
         4 x 6 grid of accumulators, and the register budget per instruction
         set.

   One step of the 4 x 6 tile, and the register budget that ``tile_fits``
   checks for it and for the 16-register tiles.

A panel column is a lane (:ref:`lanes`), and ``dot_tile`` is the
lanes-by-lanes form of ``dot_lanes``, which takes lanes against one vector.
They stay separate kernels for two reasons given in the doc comment: the
panels are centered when they are packed, so the tile has no center to
subtract, and the tile's ``IB * JB`` independent sums already hide the
latency of the multiply-add, so it needs one accumulator per product where
``dot_lanes`` keeps two per lane.

``tile_fits::<S>(ib, jb)`` is ``ib * jb + jb < S::REGISTER_COUNT``: the
accumulators and the ``JB`` vectors of ``R`` of a step, with a register left
for one vector of ``L`` at a time. NEON and AVX-512 have 32 vector registers,
AVX2 and the scalar fallback 16 (``pulp``'s ``REGISTER_COUNT``), which gives
these ladders (widths tried in order per height of tile):

.. list-table::
   :header-rows: 1

   * - registers
     - rows of 4
     - rows of 2
     - rows of 1
   * - 32 (NEON, AVX-512)
     - 6, 4, 2, 1
     - 6, 4, 2, 1
     - 6, 4, 2, 1
   * - 16 (AVX2, scalar)
     - 3, 2, 1
     - 4, 2, 1
     - 6, 4, 2, 1

Every entry of ``out`` has its own accumulator, so the shape of the tile does
not change the result: the ladder is a pure speed choice
(:ref:`h-tile-fits`).

Threads: ``Split``
------------------

``sandwich`` first decides how many threads to use: all of rayon's if the
product has more than ``PARALLEL_MIN_TERMS`` (two million) *terms*, the
selected rows times the entries of the lower triangle
(``n_rows * n_cols * (n_cols + 1) / 2``), and one otherwise. It then asks
``Sandwich::split(threads)`` which level of the walk the threads share:

``Split::XRows``
   The blocks of rows of ``X``. There are ``n_workers = min(x_blocks,
   threads)`` workers; worker ``w`` takes the contiguous share
   ``x_row_blocks.part(w, n_workers)`` and walks it alone, serially, with its
   own panels and into its own copy of ``out``. ``partial_sums`` adds the
   copies in worker order. No coordination inside the walk, at the cost of
   one ``out``-sized buffer per worker. One thread is this split with one
   worker, working on ``out`` itself.

``Split::OutRows``
   One walk, parallel inside: for every block of rows of ``X`` the columns of
   ``L`` are packed in parallel, then those of ``R``, then the
   ``TriangleBlock``\ s of each column block are split between the threads
   (``for_each(.., parallel = true, ..)``); they own disjoint rows of
   ``out``, so no copies are needed. That is three fork-joins per step.

.. figure:: /_static/developers/sandwich-split.svg
   :width: 100%
   :target: ../_static/developers/sandwich-split.svg
   :alt: Left: blocks of rows of X shared out to four workers, each with a
         private copy of out. Right: one walk with L, R and the row blocks of
         out split between threads.

   The two splits, four threads. Colours are threads.

``split`` picks ``XRows`` when there is one thread, or when two conditions
hold (``workers = min(x_blocks, threads)``, ``out_blocks = ceil(n_cols /
OUT_ROW_BLOCK)``):

* the copies fit: ``workers * n_cols <= 2 * n_rows``, i.e. the workers'
  copies of ``out`` (``workers * n_cols**2`` entries) are at most twice the
  part of ``X`` that is read (``n_rows * n_cols``);
* there are enough blocks: ``2 * x_blocks >= min(out_blocks, threads)``,
  compared with the parallelism the rows of ``out`` would offer.

Otherwise it picks ``OutRows``. The measurements behind the rule are in
:ref:`h-split`.

Whatever the split, each entry of ``out`` receives the blocks of rows of ``X``
in order (within a worker's share, and the shares in worker order), so the
result depends only on the number of workers.

.. admonition:: Evaluation

   * Centering happens when ``L`` is packed, not in the tile. A centered
     product therefore cannot borrow its ``L`` columns from ``X`` and pays a
     packing pass that an uncentered Fortran-order product skips. Centering
     inside the tile was tried and measured on the Mac only; it pays on
     narrow matrices and costs on wide ones, so it would need a column
     threshold measured on more than one machine (:ref:`h-center`).
   * A ``Panel`` enum in place of the per-block ``Vec<&[F]>`` was tried and
     dropped: ``ArrayView`` is invariant in its lifetime, so a panel that
     borrows from ``X`` forces a second lifetime parameter through
     ``TriangleBlock``, for a saving of one pointer per column per 512 rows.
     The same invariance is why ``Sandwich`` and ``Product`` carry two
     lifetimes, ``'x`` and ``'a``.
