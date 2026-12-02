The dense products
==================

``product(x, v, rows, cols, per, out)`` in ``kernels/dense.rs`` is both
matrix-vector products; ``per`` says which:

.. code-block:: text

   Per::Row      (matvec):            out[rows] += (X - center)[rows, cols]   @ v[cols]
   Per::Column   (transpose_matvec):  out[cols] += (X - center)[rows, cols].T @ v[rows]

``weighted_square_sums`` is ``Per::Column`` with the centered entries
squared. All of them build a ``Product`` and run it.

The plan: ``Product::new``
--------------------------

``Product::new`` makes every decision once, before any arithmetic:

1. **Lanes.** If ``x.col_contiguous()``, the lanes are the columns and ``a``
   is ``X``; otherwise they are the rows and ``a`` is ``X.t()`` (no copy).
   Either way the lanes are the columns of ``a``. The positions along a lane
   are called its *entries*; the selections become ``lanes`` and
   ``entries``.
2. **Reduce.** ``AlongLanes`` (a dot product per lane) when the lanes are
   columns and ``per`` is ``Column``, or rows and ``Row``; ``AcrossLanes``
   otherwise.
3. **Centers** (``LaneCenters``). ``PerLane`` for column lanes (one number
   each, zero without a center), ``PerEntry`` for row lanes with a center,
   ``Uncentered`` for row lanes without.
4. **Threads.** All of rayon's above ``PARALLEL_MIN_WORK`` (a million)
   selected entries of ``X``, else one.
5. **Block axis** (``BlockAxis::new``): the axis whose blocks own their part
   of the result (lanes for ``AlongLanes``, entries for ``AcrossLanes``),
   unless the other has far more blocks; on one thread, blocks of
   ``ENTRY_BLOCK`` (4096) entries whenever a lane is that long, so the shared
   part of ``v`` stays in L1. Blocks of lanes are a multiple of 4 lanes, at
   most ``LANE_BLOCK`` (1024), about four per thread.

The rules and their measurements are in :ref:`h-block-axis` and
:ref:`h-parallel-min-work`.

The run: ``Product::run``
-------------------------

If the blocks own their slice of ``out``, they are zipped with the matching
chunks of ``out`` and handed to the threads (``for_each``). Otherwise each
worker takes a contiguous share of the blocks (``Blocks::part``) into a
private copy of ``out``, and ``partial_sums`` adds the copies.

One detail: summing lanes across in blocks of lanes is done in **two
levels**. A block sums its lanes into a ``local`` buffer, and the buffers are
added to the worker's copy. Adding a million lanes straight into one
accumulator per entry drifts by about 1.5e-4 in ``float32``; two levels stay
below 1e-6 (the code comment; ``float32_sum_across_many_lanes_is_accurate``
tests it).

For a subset of the output axis, ``add_at`` runs the product into a buffer
with an entry per selected index and adds it to ``out`` at those indices.

Inside a block: ``LaneBlock``
-----------------------------

``LaneBlock`` is what ``pulp`` dispatches per block. Its chain of calls turns
the run-time choices into compile-time parameters, so the inner loops have no
branches on them:

.. code-block:: text

   with_simd::<S>   match centers          -> type parameter C
   sweep            match (reduce, square) -> const DOT, SQUARE
   sweep_all        sweep_by::<4> over the lanes, then sweep_by::<1> over the rest
   sweep_by         contiguous: dot_lanes / axpy_lanes on slices
                    otherwise:  dot_lanes_at / axpy_lanes_at entry by entry

.. figure:: /_static/developers/lane-block-walk.svg
   :width: 100%
   :target: ../_static/developers/lane-block-walk.svg
   :alt: A block of entries of ten lanes, walked in four passes: two groups
         of four lanes and two single lanes.

   One block of entries of a product with ten lanes: lanes 0-3 and 4-7 with
   ``N = 4``, lanes 8 and 9 with ``N = 1``, each pass over the same entries
   of the shared vector.

Example: ``transpose_matvec`` of a Fortran-ordered 1 000 000 x 10 matrix on 12
threads. The lanes are the 10 columns, so it is ``AlongLanes``. 245 blocks of
entries against 3 groups of lanes picks ``Entries``; each worker runs
``dot_lanes::<4>`` twice and ``dot_lanes::<1>`` twice per block into a
10-entry copy of ``out``, and ``partial_sums`` adds the twelve copies. In C
order the lanes are the million rows, ``AcrossLanes``: blocks of 1024 rows,
each summed with ``axpy_lanes::<4>`` into ``local``.
