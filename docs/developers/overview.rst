Overview
========

The dense and categorical kernels of tabmat are written in Rust, in the
extension module ``tabmat.crabmat``. This page gives the few ideas the code is
built on; the item names link the ideas to the code. Click a figure to open it
at full size.

What the kernels compute
------------------------

.. code-block:: text

   matvec:            X @ v              a number per row
   transpose_matvec:  X.T @ v            a number per column
   sandwich:          X.T @ diag(d) @ X  a square matrix, a row per column

each over optional subsets of rows and columns, and each also for ``X -
center`` (one shift per column, for ``StandardizedMatrix``). The center is
subtracted from each entry as it is read; ``X`` is never copied, and ``X @ v -
center @ v`` is avoided because it cancels when the center is large.

Lanes
-----

``X`` is read in place, in whatever layout numpy gives. A **lane** is a
contiguous run of ``X``: a column in Fortran order, a row in C order (and a row,
read entry by entry, for a view strided both ways). The dense code is written
in lanes, so one code path serves both layouts.

.. figure:: /_static/developers/lanes.svg
   :width: 100%
   :target: ../_static/developers/lanes.svg
   :alt: The same 4 x 3 matrix in Fortran and in C order, each lane shaded.

   The same 4 x 3 matrix in both layouts. Each shade is a lane.

In lanes there are only two matrix-vector products (``Reduce``):

* **along** the lanes: a dot product of every lane with a shared vector, a
  number per lane (``dot_lanes``);
* **across** the lanes: the lanes, each times a scalar, added up, a number
  per position along the lanes (``axpy_lanes``).

``transpose_matvec`` on Fortran order and ``matvec`` on C order are the first;
the other two are the second. Both kernels take four lanes at a time, so one
pass over the shared vector serves four lanes. The center goes with the lane:
one number per lane if lanes are columns, one per entry if they are rows (the
``Center`` trait, a compile-time parameter).

.. figure:: /_static/developers/reductions.svg
   :width: 100%
   :target: ../_static/developers/reductions.svg
   :alt: matvec and transpose_matvec in Fortran and C order, with arrows
         along or across the shaded lanes.

   The four products are two kernels.

Blocks, threads and owned results
---------------------------------

A product is cut into blocks of whole lanes or into blocks of positions taken
from every lane (``BlockAxis::Lanes`` / ``Entries``). Along one axis each block
**owns** a slice of the result and threads need no coordination; along the
other every block adds to all of the result, so each thread accumulates into
a private copy. ``BlockAxis::new`` takes the owning axis unless the other has
far more blocks to offer.

.. figure:: /_static/developers/block-axes.svg
   :width: 100%
   :target: ../_static/developers/block-axes.svg
   :alt: Block axis against reduction; two combinations own their output,
         two need private copies.

   Which blocks own their part of the result.

Private copies are always added in thread order (``partial_sums``), and each
thread's share of the work is fixed in advance. A result therefore depends on
the number of threads, never on their timing; no kernel uses atomics. Small
problems run on one thread, since waking the pool costs more than it saves.

The sandwich
------------

Entry ``(i, j)`` of the sandwich is column ``i`` dotted with column ``j`` times
``d``. Each entry of ``X`` is used once per column of the result, so the speed
limit is how often data is reloaded into registers, not memory bandwidth. The
kernel is blocked in the style of BLIS:

* **Panels.** For a block of 512 rows, every selected column, centered, is
  copied into a contiguous slice, the ``L`` panel (borrowed from ``X``
  instead when it is Fortran-ordered, complete and uncentered); ``R`` is the
  same columns times ``d``. Panel columns are lanes whatever the layout of
  ``X``.
* **Register tiles.** ``dot_tile`` takes, for example, 4 lanes of ``L``
  against 6 of ``R``: per step it loads 10 vectors and does 24 multiply-adds,
  one per entry of a 4 x 6 rectangle of the result held in registers. The
  largest tile that fits the vector registers is used (``tile_fits``).
* Only the lower triangle is computed, then mirrored.

.. figure:: /_static/developers/sandwich-walk.svg
   :width: 100%
   :target: ../_static/developers/sandwich-walk.svg
   :alt: X with blocks of rows, the L and R panels, and the lower triangle of
         out with its blocks numbered in visiting order.

   The walk at toy sizes: per block of rows of ``X``, pack ``L``; per column
   block of the result, pack ``R`` and visit the row blocks from the diagonal
   down.

.. figure:: /_static/developers/register-tile.svg
   :width: 100%
   :target: ../_static/developers/register-tile.svg
   :alt: Four L columns and six R columns walked one vector at a time into a
         4 x 6 grid of accumulators.

   One step of the 4 x 6 register tile.

Threads split either the blocks of rows of ``X``, each worker with a private
result, or the rows of the result inside one shared walk (``Split``).

Categorical matrices
--------------------

A categorical matrix is one category index per row. ``transpose_matvec`` is a
scatter (each row adds to the entry of its category), so threads use private
copies; ``matvec`` is a gather (each row reads one entry of ``v``), so threads
just split the rows. The sandwich is diagonal, and its diagonal is
``transpose_matvec`` of ``d``.

.. figure:: /_static/developers/categorical.svg
   :width: 100%
   :target: ../_static/developers/categorical.svg
   :alt: The scatter of transpose_matvec and the gather of matvec.

   Scatter and gather over the rows of a categorical matrix.

Where the code is
-----------------

Paths are relative to ``src/tabmat/crabmat/``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - File
     - What to read first
   * - ``lib.rs``, ``dense.rs``, ``categorical.rs``, ``boundary.rs``
     - The Python bindings: argument checks, dtype dispatch, then a call into
       ``kernels`` with the GIL released (:doc:`boundary`).
   * - ``kernels/mod.rs``
     - What the kernels share: ``Selection``, ``Centered``, the lane kernels,
       ``Blocks``, ``partial_sums`` (:doc:`vocabulary`).
   * - ``kernels/dense.rs``
     - ``sandwich`` and ``Sandwich::walk``, then ``product`` and
       ``Product::new`` (:doc:`sandwich`, :doc:`products`).
   * - ``kernels/categorical.rs``
     - ``transpose_matvec`` and ``matvec`` (:doc:`categorical`).

Every tuned constant and shape rule, with the measurements behind it, is in
:doc:`heuristics`.
