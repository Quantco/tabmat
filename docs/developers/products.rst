The dense products (``kernels/dense.rs``)
=========================================

Three kernels of ``kernels/dense.rs`` are matrix-vector products:

.. code-block:: text

   matvec:                out[rows] += (X - center)[rows, cols]   @ v[cols]
   transpose_matvec:      out[cols] += (X - center)[rows, cols].T @ v[rows]
   weighted_square_sums:  out[j]    += sum_i weights[i] * (X[i, j] - shift[j])**2

``out`` covers the whole axis and only the selected entries are touched.
The weighted sums of squares are ``transpose_matvec`` with the centered
entries squared. All three are one type, ``Product``, and one walk over the
:ref:`lanes <lanes>` of ``X``.

Two products in terms of lanes
------------------------------

``Product::new(x, v, rows, cols, per)`` first decides what a lane is:

* ``lanes_are_columns = x.col_contiguous()``. If the columns are contiguous
  (Fortran order), the lanes are the columns and ``Product::a`` is ``X``;
  otherwise the lanes are the rows and ``a`` is ``X.t()`` (``reversed_axes``,
  no copy). Either way, *the lanes are the columns of* ``a``.
* The selections follow. The code calls the positions along a lane its
  *entries*: entry ``k`` of a column lane is row ``k``, entry ``k`` of a row
  lane is column ``k``. ``lanes`` and ``entries`` are ``cols`` and
  ``rows`` (Fortran order) or ``rows`` and ``cols`` (otherwise), with
  ``n_lanes`` and ``n_entries`` their lengths.

``per`` says whether the product has a number per row of ``X`` (``matvec``,
``Per::Row``) or per column (``transpose_matvec``, ``Per::Column``). In terms
of lanes there are then only two products, ``Reduce``:

``Reduce::AlongLanes``
   one number per lane: every lane is reduced to its dot product with ``v``
   (``dot_lanes``). ``v`` has one weight per position along a lane and is
   shared by all lanes.

``Reduce::AcrossLanes``
   one number per position along the lanes: ``out[k]`` is the sum over all
   lanes of entry ``k`` of the lane, each lane times its own scalar ``v[t]``
   (``axpy_lanes``).

The rule is ``AlongLanes`` exactly when ``lanes_are_columns == (per ==
Per::Column)``:

.. list-table::
   :header-rows: 1

   * -
     - ``matvec`` (a number per row)
     - ``transpose_matvec`` (a number per column)
   * - Fortran order (lanes are columns)
     - ``AcrossLanes``: columns added up
     - ``AlongLanes``: a dot per column
   * - C order or strided (lanes are rows)
     - ``AlongLanes``: a dot per row
     - ``AcrossLanes``: rows added up

.. figure:: /_static/developers/reductions.svg
   :width: 100%
   :target: ../_static/developers/reductions.svg
   :alt: The four combinations of layout and product, with arrows along or
         across the shaded lanes.

   The four combinations. The shades are lanes, the arrows show what is
   summed into each entry of ``out``. Along the lanes, each arrow is one
   contiguous stream (a dot product). Across the lanes, each arrow crosses
   every lane, so the kernel streams four lanes side by side and adds them up.
   ``matvec`` on rows and ``transpose_matvec`` on columns are the same kernel,
   and so are the other two.

The centers of the lanes
------------------------

Within ``kernels/dense.rs`` the trait ``LaneCenters<F>`` gives the kernels
the ``Center`` of one lane, ``of(lane)``. There are three:

* ``PerLane(Option<&[F]>)`` for lanes that are columns: ``of(lane)`` is
  ``center[lane]``, or ``0`` without a center. Its ``Center`` is ``F``.
* ``PerEntry(&[F])`` for lanes that are rows with a center: every lane gets
  the whole center slice (entry ``k`` of a row is column ``k``). Its
  ``Center`` is ``&[F]``.
* ``Uncentered`` for lanes that are rows without a center: ``()``.

Column lanes without a center therefore subtract a zero center, which gives
exactly the uncentered values.

How big, and on how many threads
--------------------------------

``Product::new`` uses all of rayon's threads if the product has more than
``PARALLEL_MIN_WORK`` (one million) entries, ``n_rows * n_cols`` of the
selection, and one thread otherwise: starting the threads costs more than a
smaller product (:ref:`heuristics <h-parallel-min-work>`).

Two block axes, and which owns the result
-----------------------------------------

The walk over the lanes is cut into blocks, and the blocks are what the
threads share. A product can be cut along either axis:

``BlockAxis::Lanes``
   blocks of whole lanes. The step is computed so that there are about four
   blocks per thread (``n_lanes.div_ceil(4 * threads)``), rounded up to a
   multiple of four (so that the groups of four lanes do not depend on the
   thread count) and clamped to ``4..=LANE_BLOCK`` (1024). On one thread the
   step is ``n_lanes`` rounded up, clamped to ``LANE_BLOCK``.

``BlockAxis::Entries``
   blocks of ``ENTRY_BLOCK`` (4096) entries of every lane.

Along one of the two axes the blocks own disjoint parts of the result: the
lanes when each lane is reduced to a dot product, the entries when the lanes
are added up. Along the other axis every block contributes to all of the
result.

.. figure:: /_static/developers/block-axes.svg
   :width: 100%
   :target: ../_static/developers/block-axes.svg
   :alt: A 2 x 2 grid: blocks of lanes or blocks of entries, against a result
         per lane or per position. Two cells own their slice of out, two share it.

   The block axis against the reduction, with three blocks and three workers.
   Where the blocks own their slice of ``out`` (top left, bottom right) they
   are simply handed to the threads. Where they do not, every worker
   accumulates into its own copy of ``out``, and the copies are summed with
   :ref:`partial_sums <partial-sums>`.

``BlockAxis::new(reduce, n_lanes, n_entries, threads)`` takes the owning axis
unless the other one has far more blocks to offer:

* on one thread: ``Entries`` whenever a lane has at least ``ENTRY_BLOCK``
  entries (so the block of the vector that the lanes share stays in the
  first-level cache), ``Lanes`` otherwise;
* ``AcrossLanes`` (owning axis: entries): ``Entries`` if there are at least
  two blocks of entries and ``32 * entry_blocks >= lane_groups`` (groups of
  four lanes), else ``Lanes``;
* ``AlongLanes`` (owning axis: lanes): ``Entries`` only if
  ``entry_blocks > 2 * lane_groups``, else ``Lanes``.

The asymmetry follows from what the copies cost: summing lanes in blocks of
lanes needs a copy as long as a lane per worker, plus a second level of
buffers (below), while reducing lanes in blocks of entries needs only a copy
with one entry per lane. The measurements behind both thresholds are in
:ref:`heuristics <h-block-axis>`. ``n_workers`` is the number of blocks,
clamped to ``1..=threads``.

Running the product: ``Product::run``
-------------------------------------

``run(square, out)`` hands each block to the SIMD kernel through
``LaneBlock`` (below) and combines the blocks one of two ways:

* **The blocks own their slice** (``AlongLanes`` with ``Lanes``, or
  ``AcrossLanes`` with ``Entries``): ``blocks.par_iter()`` is zipped with
  ``out.par_chunks_mut(blocks.step())`` and ``for_each`` runs the pairs, in
  parallel if there is more than one worker. No copies, no reduction.
* **The blocks share out**: ``partial_sums(n_workers, out, ..)``, worker
  ``w`` taking the contiguous share ``blocks.part(w, n_workers)``.

  - Along the lanes, a block of entries adds one finished partial dot
    product per lane to the worker's copy.
  - Across the lanes, a block of lanes is first summed into a buffer of its
    own (``local``), which is then added to the worker's copy: a *two-level
    sum*. Adding lane after lane straight into ``out`` would put up to a
    million terms into one accumulator per entry; with ``float32`` that
    measured a relative error of 2e-4 where the two levels give 5e-7
    (:ref:`heuristics <h-two-level>`). A block has at most ``LANE_BLOCK``
    lanes, so ``local`` sums at most that many terms per entry, and the
    worker's copy one term per block.

Inside a block: ``LaneBlock``
-----------------------------

``LaneBlock`` is one block of a product: its lanes and the entries it reads
(two ``IndexBlock``\ s), the reduction, ``square``, and the slice ``res`` it
adds to. It implements ``pulp::WithSimd``, so ``Arch::new().dispatch`` runs
it with the instruction set of the machine. This is also where every choice
that was made at run time becomes a compile-time parameter of the kernels:

.. code-block:: text

   with_simd::<S>             match (lanes_are_columns, center)
     -> sweep(centers)          PerLane | PerEntry | Uncentered    (type parameter C)
     -> match (reduce, square)
        -> sweep_all::<S, C, DOT, SQUARE>                          (const parameters)
           -> sweep_by::<S, C, 4, DOT, SQUARE>(all lanes)          N = 4 ...
           -> sweep_by::<S, C, 1, DOT, SQUARE>(the rest)           ... then N = 1

Each kernel is therefore compiled once per kind of center, per product and
per group size, for each instruction set, and the innermost loops contain no
branch on any of them.

``sweep_by`` walks its lanes ``N`` at a time. For each group it takes the
lanes as columns of ``a`` (``index_axis_move``) and their centers, and then
reads them one of two ways:

* if the entries are a range and the lanes are contiguous (``to_slice()``
  succeeds; all lanes have the same stride), as slices, with ``dot_lanes`` or
  ``axpy_lanes``;
* otherwise (a selection of entries, or a view with a stride in both
  directions), entry by entry with ``dot_lanes_at`` or ``axpy_lanes_at``.

The dot products are added to ``res[p..p + N]`` (one per lane of the group);
the sums across add into ``res`` entry by entry, with ``w[t] = v[lane t]``.

.. figure:: /_static/developers/lane-block-walk.svg
   :width: 100%
   :target: ../_static/developers/lane-block-walk.svg
   :alt: A block of entries of ten lanes, walked in four passes: two groups
         of four lanes and two single lanes.

   One block of a product with ten lanes, cut along the entries. The block is
   walked in four passes over the same entries: lanes 0-3 and 4-7 with
   ``N = 4``, lanes 8 and 9 with ``N = 1``. The part of the vector the lanes
   share (``v`` for the dots, ``res`` for the sums across) is read by every
   pass; with ``ENTRY_BLOCK`` = 4096 entries it stays in the first-level
   cache.

Two worked examples
-------------------

``transpose_matvec`` of a Fortran-ordered 1 000 000 x 10 matrix on 12 threads:
the lanes are the 10 columns and the product is ``AlongLanes``. It has 10
million entries, so it uses all 12 threads. There are 245 blocks of entries
and 3 groups of lanes; ``245 > 2 * 3`` picks ``Entries``. The 245 blocks are
split statically into 12 shares; each worker keeps a 10-entry copy of
``out``, and for each of its blocks runs ``dot_lanes::<4>`` on columns 0-3,
then 4-7, then ``dot_lanes::<1>`` on columns 8 and 9, each over the same
4096-entry slice of ``v``. ``partial_sums`` adds the twelve copies.

The same product of a C-ordered matrix: the lanes are the 1 000 000 rows of
10 entries and the product is ``AcrossLanes``. There is one block of entries,
so ``Lanes`` is used, with blocks of ``LANE_BLOCK`` = 1024 rows (the formula
gives 20 836, clamped). Each worker sums each of its blocks of rows with
``axpy_lanes::<4>`` into a 10-entry ``local`` buffer, adds ``local`` to its
copy of ``out``, and ``partial_sums`` adds the copies.

Results for a subset of the output axis: ``add_at``
---------------------------------------------------

``matvec`` and ``transpose_matvec`` produce one number per selected entry of
the output axis, but ``out`` covers the whole axis. ``add_at(selection, out,
product)`` lets the product write straight into ``out`` when the selection is
``All``; for a subset it runs the product into a zeroed buffer with an entry
per selected index and then adds the buffer to ``out`` at the listed indices,
serially.

The weighted sums of squares
----------------------------

``weighted_square_sums(x, weights, out)`` is a ``Product`` with ``Per::Column``,
no selection, ``v = weights`` and the ``shift`` as center, run with
``square = true``: in Fortran order a dot product of each squared centered
column with the weights, in C order the squared centered rows added up, each
times its weight.

.. admonition:: Evaluation

   Lanes that are columns are always instantiated with a ``F`` center
   (``PerLane``), so an uncentered Fortran-order product subtracts a splatted
   zero in its inner loop. A separate ``Uncentered`` arm for columns would
   remove one vector subtraction per entry; no measurement says whether that
   matters for these memory-bound loops.
