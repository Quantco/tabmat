How the Rust kernels work
=========================

tabmat's matrix classes spend nearly all of their time in a few compiled
kernels. On the ``crabmat-dense`` branch the dense and the categorical ones
are written in Rust, in the extension module ``tabmat.crabmat``. The sparse and
split ones are still the C++/Cython kernels in ``tabmat.ext`` and are not
covered here.

This page explains the handful of ideas the kernels are built on, in the order
you need them. Read it top to bottom once; the other pages of the developer
guide, linked at the end, hold the detail and the reference material. Click a figure to open it at full size.

What the kernels compute
------------------------

A generalized linear model fit asks a design matrix ``X`` for three things
over and over:

.. code-block:: text

   matvec:            X @ v              one number per row
   transpose_matvec:  X.T @ v            one number per column
   sandwich:          X.T @ diag(d) @ X  a square matrix, a row per column

Each may be restricted to a subset of rows and columns. ``StandardizedMatrix``
also needs them for ``X - center``, where ``center`` holds one shift per
column (the column means), and it needs the weighted sums of squares of the
centered columns to standardize them.

The kernels compute with ``X - center`` without ever forming it. They
subtract the center from each entry as they read it. The obvious shortcut,
``(X - center) @ v = X @ v - center @ v``, is not used, because when the
center is large compared with the spread of a column the two terms agree in
their leading digits and the subtraction cancels them.

A categorical matrix is the special case where every row has a single one, in
the column of its category; its kernels are short and come at the end.

Lanes: reading ``X`` in place
-----------------------------

``X`` arrives from numpy in whatever layout it has, and the kernels read it
where it is, without copying. What matters for speed is which direction is
contiguous in memory, because the processor reads consecutive addresses
fastest, and SIMD instructions load several consecutive entries at once.

Take a 4 x 3 matrix. In Fortran order its columns are contiguous: entry
``(i, j)`` is at offset ``4 j + i``, so column 1 occupies offsets 4 to 7. In C
order its rows are contiguous: entry ``(i, j)`` is at offset ``3 i + j``, so
row 1 occupies offsets 3 to 5.

.. figure:: /_static/developers/lanes.svg
   :width: 100%
   :target: ../_static/developers/lanes.svg
   :alt: The same 4 x 3 matrix in Fortran and in C order, each lane shaded,
         with the memory address of every entry.

   The same 4 x 3 matrix in both layouts. Each shade is a lane: three lanes
   of four entries in Fortran order, four lanes of three in C order.

The kernels call a contiguous run a **lane**: a column in Fortran order, a row
in C order. They are written in terms of lanes, not rows and columns, so the
same code serves both layouts. A view that is strided in both directions,
such as ``x[::2, ::3]``, has no contiguous direction; its rows are treated as
lanes and read one entry at a time.

The center goes with the lane. A lane that is a column has one center, the
shift of that column. A lane that is a row has one center per entry, since
its entries lie in different columns. In the 4 x 3 example, Fortran lane 1
subtracts ``c[1]`` from all four entries; C lane 1 subtracts ``c[0]``,
``c[1]``, ``c[2]`` from its three entries. The kernels take the center as a
type parameter (the ``Center`` trait), so "no center", "one per lane" and "one
per entry" each compile to their own loop.

Two ways to reduce lanes
------------------------

Now look at the products in terms of lanes. ``transpose_matvec`` of the
Fortran-ordered example needs, for each column, its dot product with ``v``:
three dot products, each running *along* one lane. ``matvec`` of the same
matrix needs ``v[0] * column 0 + v[1] * column 1 + v[2] * column 2``: the lanes
are scaled and added *across*, entry by entry.

In C order the roles swap. ``matvec`` is a dot product along each row, and
``transpose_matvec`` adds the scaled rows. So there are only two kernels, not
four:

* **along the lanes**: reduce every lane to one number, its dot product with
  a vector that all lanes share. The result has one number per lane.
* **across the lanes**: add the lanes up, each times its own scalar. The
  result has one number per position along a lane: ``out[k]`` sums entry
  ``k`` of every lane.

.. figure:: /_static/developers/reductions.svg
   :width: 100%
   :target: ../_static/developers/reductions.svg
   :alt: Four panels: matvec and transpose_matvec in Fortran and C order, with
         arrows along or across the shaded lanes.

   The four products. Along the lanes, each arrow is one contiguous stream.
   Across the lanes, each arrow crosses every lane. ``matvec`` on C order and
   ``transpose_matvec`` on Fortran order are the same kernel, and so are the
   other two.

Both kernels take four lanes at a time. A dot product of one lane with ``v``
reads ``v`` once per lane; four lanes against ``v`` together read each piece
of ``v`` once for all four. Adding lanes across, four at a time, loads and
stores each entry of the result once per four lanes instead of once per lane.

.. figure:: /_static/developers/lane-kernels.svg
   :width: 100%
   :target: ../_static/developers/lane-kernels.svg
   :alt: dot_lanes and axpy_lanes walking four lanes at once.

   The two lane kernels, ``dot_lanes`` and ``axpy_lanes``, on four lanes. A
   cell is one SIMD vector of entries. ``dot_lanes`` keeps two accumulators per
   lane so that eight independent multiply-adds are in flight.

The weighted sums of squares are ``transpose_matvec`` with each centered entry
squared before it is multiplied. That is one more compile-time switch
(``SQUARE``) on the same two kernels.

Blocks, and which axis owns the result
--------------------------------------

To share a product between threads it is cut into blocks. There are two ways
to cut: into groups of whole lanes, or into a range of positions ``k`` taken
from every lane (in Fortran order: a range of rows of every column). The code
calls the positions along a lane *entries*, hence ``BlockAxis::Lanes`` and
``BlockAxis::Entries``. The choice matters because of where each block's
contribution goes.

If each lane is reduced to one number, a block of lanes produces its own slice
of the result: blocks of lanes **own** their output, and threads can write it
without coordination. A block of positions, by contrast, contributes a partial
dot product to every lane, so every thread needs its own copy of the result,
and the copies are added at the end. For the sum across lanes it is the other
way round: blocks of positions own their slice of the result, blocks of lanes
all add into all of it.

.. figure:: /_static/developers/block-axes.svg
   :width: 100%
   :target: ../_static/developers/block-axes.svg
   :alt: A 2 x 2 grid of block axis against reduction; two cells own their
         output, two share it through private copies.

   Blocks of lanes or of positions, against a result per lane or per position, with
   three threads. Two combinations own their output; the other two need a
   private copy of the result per thread.

The kernels prefer the owning axis, and switch to the other only when it has
far more blocks to offer, for example a few very long lanes. A small product
runs on one thread altogether, since waking the threads costs more than it
saves. The thresholds are measured; :doc:`heuristics` lists them with their
measurements.

The sandwich: panels and register tiles
---------------------------------------

Entry ``(i, j)`` of the sandwich ``X.T @ diag(d) @ X`` is the dot product of
column ``i`` with column ``j`` times ``d``: a reduction *along* lanes, as in
``transpose_matvec`` on Fortran order, except that a column is no longer
dotted with one shared vector but with every other column. For ``m`` columns
that is ``m (m + 1) / 2`` dot products (the result is symmetric, so only the
lower triangle is computed and then mirrored).

This changes what limits the speed. A matrix-vector product uses each entry
of ``X`` once, so it can go no faster than memory delivers ``X``, and four
lanes at a time are enough. The sandwich uses each entry of ``X`` once per
column of the result, so the limit becomes how often the same data is loaded
into the processor's registers again. The sandwich therefore first makes the
columns into lanes it can reuse cheaply, and then reuses each loaded piece of
a lane for several dot products at once.

**Panels: the columns as lanes.** The kernel works on a block of 512 rows at
a time. For that block it copies every selected column, centered, into a
contiguous slice: the **panel** ``L``. A panel column is a lane, whatever the
layout of ``X``: in C order the copy gathers each column out of the rows. The
center is subtracted here, once, so nothing later has to. The same columns
times ``d`` form a second panel ``R``. (When ``X`` is in Fortran order, with
all rows and no center, ``X``'s columns already are such lanes and ``L`` is
simply a view of them.) Every block of the result is then a table of dot
products between the lanes of ``L`` and the lanes of ``R``.

.. figure:: /_static/developers/sandwich-walk.svg
   :width: 100%
   :target: ../_static/developers/sandwich-walk.svg
   :alt: X with blocks of rows, the L and R panels, and the lower triangle of
         out with its blocks numbered in visiting order.

   The walk at toy sizes. For each block of rows of ``X``: pack ``L``, then for
   each column block of the result pack ``R`` and visit the row blocks from the
   diagonal down. The numbers give the order of the visits.

**Register tiles: lanes against lanes.** The lane kernel of the products,
``dot_lanes``, takes four lanes against one shared vector: per step it loads
one vector of each lane and one of ``v``, 5 loads for 4 multiply-adds. The
sandwich's **register tile** takes several lanes of ``L`` against several
lanes of ``R``, for example 4 against 6. Each ``R`` lane plays the role of
``v`` for the 4 ``L`` lanes, and each ``L`` lane plays it for the 6 ``R``
lanes. Per step the tile loads one vector of each of the 10 lanes and does 24
multiply-adds, one for each pair; the 24 running sums, a 4 x 6 rectangle of
the result, all live in vector registers. Loads per multiply-add drop as the
tile grows, until it no longer fits in the registers; the largest tile that
fits depends on the instruction set (32 vector registers on ARM NEON and
AVX-512, 16 on AVX2).

In the 4 x 3 example, ``L`` is three lanes of 4 entries and ``R`` the same
three lanes times ``d``; the result has 6 entries in its lower triangle. The
kernel's tiles are 4, 2 or 1 rows high, so it covers them with a 2 x 2 tile
(rows 0-1, columns 0-1, one of whose entries lies above the diagonal and is
later overwritten by the mirror), a 1 x 2 tile and a 1 x 1 tile for row 2.
Each walks down its lanes once.

.. figure:: /_static/developers/register-tile.svg
   :width: 100%
   :target: ../_static/developers/register-tile.svg
   :alt: Four L columns and six R columns walked one vector at a time into a
         4 x 6 grid of accumulators.

   One step of the 4 x 6 register tile and its register budget.

Tiles cover a block of the result row by row, in sweeps of 128 columns so
that the ``R`` columns of a sweep are reused by every row of tiles while they
are in cache. Narrower tiles fill the remainders, and each row of tiles stops
at the diagonal.

.. figure:: /_static/developers/triangle-sweep.svg
   :width: 100%
   :target: ../_static/developers/triangle-sweep.svg
   :alt: One block of the result covered by numbered register tiles of
         decreasing widths, in two sweeps, cut at the diagonal.

   The order of the tiles in one block of the result (toy sizes).

The sandwich has two ways to use threads. If ``X`` is tall compared with the
width of the result, each thread takes its own share of the row blocks of
``X`` and computes a private copy of the whole result. Otherwise all threads
work through one walk together, splitting the packing and the blocks of the
result between them.

.. figure:: /_static/developers/sandwich-split.svg
   :width: 100%
   :target: ../_static/developers/sandwich-split.svg
   :alt: Left: shares of the row blocks of X with private results. Right: one
         walk with its packing and result blocks split between threads.

   The two thread splits of the sandwich, and the rule that picks one.

Deterministic parallel sums
---------------------------

Wherever threads add into the same result, each thread gets a private, zeroed
copy, and the copies are added in a fixed order: thread 0's, then thread 1's,
and so on, entry by entry. Which rows or blocks a thread handles is also fixed
in advance, not left to the scheduler. So a result depends on the number of
threads but never on their timing: two runs on the same machine agree bit for
bit, which the tests check. No kernel uses atomics.

.. figure:: /_static/developers/partial-sums.svg
   :width: 100%
   :target: ../_static/developers/partial-sums.svg
   :alt: Four private copies added to the result in thread order, chunk by
         chunk.

   Private copies, added in thread order. The addition itself is parallel over
   chunks of the result.

Categorical matrices
--------------------

A categorical matrix is stored as one category index per row. Its
``transpose_matvec`` is a scatter: each row adds its value to the entry of its
category. Rows in different threads may hit the same entry, so the threads use
private copies, as above. Its ``matvec`` is a gather: each row reads one entry
of ``v`` and writes only its own result, so threads need no copies. The
sandwich of a categorical matrix is diagonal, and its diagonal is just
``transpose_matvec`` of ``d``.

.. figure:: /_static/developers/categorical.svg
   :width: 100%
   :target: ../_static/developers/categorical.svg
   :alt: The scatter of transpose_matvec and the gather of matvec over the
         rows of a categorical matrix.

   Scatter and gather over the rows of a categorical matrix.

Where to go next
----------------

* :doc:`boundary`: where the code lives, what crosses the Python boundary,
  and how to build and test.
* :doc:`vocabulary`: the shared types and helpers of ``kernels/mod.rs``
  (selections, block plans, the ``Center`` trait, the lane kernels, the
  parallel sums), with exact names.
* :doc:`products`: the matrix-vector products in detail, including the rule
  that picks the block axis.
* :doc:`sandwich`: the sandwich kernel in detail: the walk, the tile ladder,
  the thread split.
* :doc:`categorical`: the categorical kernels.
* :doc:`heuristics`: every tuned constant and rule, with the measurements
  behind it and the open questions.

On these pages, paths are relative to ``src/tabmat/crabmat/``, and items are
named as in the code (``kernels/dense.rs``, ``Sandwich::split``). Judgments
of a design choice are kept apart from description, in boxes titled
*Evaluation*. Every timing names its machine: **Mac** is an Apple M-series
laptop with 12 threads, **Xeon** a Xeon Platinum 8488C virtual machine with 8
cores / 16 threads and AVX-512.
