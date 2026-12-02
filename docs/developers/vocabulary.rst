The shared module
=================

``kernels/mod.rs`` holds what the kernel families share. Its items, grouped
by what they are for:

Types
-----

``Float``, ``Index``
   The element types (``f32``, ``f64``) and index types (``i32``, ``i64``)
   the kernels are instantiated for, like Cython's fused types. A negative
   index becomes a huge ``usize`` that every bounds check rejects.

``SimdFloat``
   The vector operations of ``pulp`` under one name for ``f32`` and ``f64``
   (``mul_add``, ``reduce_sum``, ``as_simd``, ...), so one kernel serves
   both.

Every SIMD kernel is ``#[inline(always)]`` below a type implementing
``pulp::WithSimd`` (``TriangleBlock``, ``LaneBlock``), which
``Arch::dispatch`` calls for the detected instruction set.

.. _selection:

Selections and the dense operand
--------------------------------

``Selection``
   The rows or columns a kernel runs over: ``All`` or ``Subset(&[i32])``.
   Kernels match on it once, outside their loops. ``Selection::ordered``
   keeps exactly the listed entries (an axis whose order is the result's);
   ``Selection::unordered`` treats an array as long as the axis as ``All``
   (an axis that is summed over, which can then be read in place).
   ``check`` validates a subset in one vectorised min/max pass.

``IndexBlock``
   The indices of one block of a selection: ``Range`` or ``Selected``.
   ``pack`` copies centered entries at them into a contiguous slice (the
   sandwich's panels), ``gather`` the entries of a slice (``d``).

.. _centered:

``Centered``
   The operand ``X - center``: an ``ArrayView2`` with any strides plus an
   optional center per column, subtracted as entries are read.
   ``col_contiguous`` decides whether the lanes are columns.

Index errors: a subset is checked up front (``check_indices``); a category of
a categorical matrix is checked by the bounds check of the access that reads
it. The C++ kernels did not check.

.. _lanes:

Lanes and centers
-----------------

``Center``
   What a lane kernel subtracts: ``()`` (nothing, compiled away), ``F`` (one
   per lane, when lanes are columns) or ``&[F]`` (one per entry, when lanes
   are rows).

``dot_lanes``, ``axpy_lanes``
   The two lane kernels, ``N`` lanes at a time, with ``SQUARE`` squaring the
   centered entries (the sums of squares). ``dot_lanes`` keeps two
   accumulators per lane to hide the latency of the multiply-add;
   ``axpy_lanes`` loads and stores each vector of ``y`` once per ``N`` lanes.
   The ``_at`` forms do the same arithmetic entry by entry, for lanes that
   are not slices. A lane gets the same bits in a group of four as alone
   (tested by ``lane_grouping_does_not_change_results``).

.. figure:: /_static/developers/lane-kernels.svg
   :width: 100%
   :target: ../_static/developers/lane-kernels.svg
   :alt: dot_lanes and axpy_lanes walking four lanes at once.

   The two lane kernels on four lanes; a cell is one SIMD vector.

.. _partial-sums:

Blocks and parallel sums
------------------------

``Blocks``
   A range cut into blocks of ``step``: ``iter``, ``par_iter`` and
   ``part(w, n)``, the ``w``-th of ``n`` contiguous shares of whole blocks.

``for_each(iter, parallel, f)``
   One loop that runs on rayon's threads or serially, so a walk is written
   once for both.

``partial_sums(n_workers, out, work)``
   Every worker accumulates into its own zeroed copy of ``out``; the copies
   are then added in worker order (in parallel over chunks of the result).
   With one worker, ``work`` runs on ``out`` directly. ``row_partials`` is
   the same over contiguous row ranges, used by the categorical scatter.

.. figure:: /_static/developers/partial-sums.svg
   :width: 100%
   :target: ../_static/developers/partial-sums.svg
   :alt: Four private copies added to out chunk by chunk, in worker order.

   ``partial_sums`` with four workers.

``mirror_lower_triangle``
   Copies the sandwich's lower triangle into the upper one.
