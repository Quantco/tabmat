The shared vocabulary (``kernels/mod.rs``)
==========================================

``kernels/mod.rs`` holds what the kernel families share. This page goes
through it in the order the later pages need it. Nothing here is specific to
one matrix type.

Element and index types
-----------------------

``Float``
   The element types the floating point kernels are instantiated for:
   ``f32`` and ``f64`` (sealed, so no other type can implement it). It
   mirrors Cython's ``floating`` fused type and only asks for ``Copy``,
   ``Default`` (zero), ``Send + Sync`` and the arithmetic operators.

``Index``
   The index types of index arrays, ``i32`` and ``i64`` (Cython's
   ``win_integral``). Its one method, ``as_usize``, turns an index into a
   position; a negative index becomes a huge ``usize``, which every bounds
   check then rejects, so negative indices need no separate test.

``SimdFloat``
   What the SIMD kernels need from the element type, for any ``pulp``
   instruction set ``S: Simd``: the vector type ``Self::Vec<S>`` (a generic
   associated type: ``S::f64s`` or ``S::f32s``), and ``splat``, ``zero``,
   ``as_simd`` / ``as_mut_simd`` (split a slice into whole vectors and a
   scalar tail), ``vadd``, ``vsub``, ``vmul``, ``mul_add`` (fused where the
   hardware has FMA) and ``reduce_sum`` (horizontal sum). ``pulp`` names
   these per element type (``mul_add_e_f64s``, ...); the
   ``impl_simd_float!`` macro maps the names, so that one kernel serves both
   ``f32`` and ``f64``.

Every SIMD kernel is ``#[inline(always)]`` down from a type that implements
``pulp::WithSimd`` (``TriangleBlock`` for the sandwich, ``LaneBlock`` for the
products). ``Arch::new().dispatch(block)`` calls that type's
``with_simd::<S>`` for the instruction set detected at run time, so the whole
inlined body is compiled once per instruction set with that set's vector
width.

Index validation
----------------

A kernel that meets an index outside its axis returns
``IndexError { what, len }`` (Python's ``IndexError`` at the boundary)
instead of reading out of bounds; the C++ kernels did not check at all. The
module doc of ``kernels/mod.rs`` names three places where the check can
happen, chosen per kernel by what it costs there:

* **Up front, once:** ``check_indices(idx, len, what)`` takes the minimum
  and maximum of the array in one pass (``index_range``, a min/max fold that
  the compiler vectorises) and compares them with ``0`` and ``len``. Used
  where each index entry stands for a whole row or column of work, so the
  pass is negligible: every ``Selection`` of the dense kernels
  (``Selection::check``) and the column mask of the categorical kernels.
  The dense kernels still index with bounds checks after the pass.
* **In L1-sized sub-chunks** (``VALIDATE_CHUNK`` = 1024 entries) where a
  kernel does only a few operations per entry and a separate pass over the
  whole array would cost memory traffic. No kernel on this branch validates
  this way; ``VALIDATE_CHUNK`` is used only as the chunk length of the
  categorical ``matvec`` (see :doc:`categorical`).
* **In the loop**, as the bounds check of the access itself, where the index
  is part of the data the loop streams anyway: the categories of a
  categorical matrix (``get(col).ok_or(IndexError::new("category", ..))``).

``unsafe`` is reserved for unchecked loads that follow such a validation,
each with a ``SAFETY`` comment; the dense and categorical kernels on this
branch have none.

.. _selection:

Selections: ``Selection`` and ``IndexBlock``
--------------------------------------------

``Selection<'a>`` is the rows or the columns a product runs over:

.. code-block:: rust

   pub enum Selection<'a> {
       All,                // every entry of the axis, in order
       Subset(&'a [i32]),  // the listed entries, in that order
   }

The kernels match on it once per call, outside their loops, so that the loop
over all entries is a plain walk with no indirection and only the loop over a
subset gathers through the index array. The indices are ``i32`` because the
Python layer builds its index arrays as ``int32``, so a subset is borrowed
from numpy, not converted.

There are two constructors, and the bindings choose per axis:

``Selection::new(subset, axis_len)``
   For an axis that is **summed over**. ``None`` is ``All``, and so is an
   index array as long as the axis, judged by its length alone (as in the
   Cython original). Reading all rows lets the kernels read whole columns
   in place and vectorise along them.

``Selection::from(subset)``
   For an axis along which **the order of the result matters** (the columns
   of the sandwich, the output axis of a matrix-vector product): exactly the
   listed entries, since a full-length array may still permute them.

``len(axis_len)`` is the number of selected entries and ``check(axis_len,
what)`` validates a subset with ``check_indices``.

A blocked kernel never works with a whole selection at once but with one
block of it. ``IndexBlock<'a>`` is the indices of one block along one axis:

.. code-block:: rust

   pub enum IndexBlock<'a> {
       Range(Range<usize>),  // positions start..end of an unrestricted axis
       Selected(&'a [i32]),  // a run of the entries of a subset
   }

``IndexBlock::new(selection, block)`` makes it from the positions ``block``
of a selection, ``get(k)`` is its ``k``-th index and ``len()`` their number.
Two methods move data:

* ``pack(lane, center, dst)`` writes ``dst[k] = lane[get(k)] -
  center.at(get(k))``: the centered entries of a one-dimensional view at the
  block's indices, made contiguous. This is how the sandwich packs its
  panels.
* ``values(src, buf)`` returns the entries of a slice at the block's
  indices: borrowed for a range, gathered into ``buf`` for a selection (the
  weights ``d`` of the sandwich).

.. _centered:

The dense operand: ``Centered``
-------------------------------

.. code-block:: rust

   pub struct Centered<'a, F> {
       pub x: ArrayView2<'a, F>,       // X, any strides, read in place
       pub center: Option<&'a [F]>,    // one center per column of X
   }

``Centered`` is the operand ``X - center``. ``x`` is an ``ndarray`` view
with run-time strides, so C order, Fortran order and non-contiguous arrays
are all read without a copy. ``center``, when present, has an entry per
column of ``X`` (indexed by the original column index, like ``X``), and the
kernels subtract it as they read: ``StandardizedMatrix`` computes with
centered data this way without copying ``X``, and without expanding
``(X - c) @ v`` into ``X @ v - c @ v``, which cancels when the center is large
relative to the spread of a column. A zero center gives exactly the
uncentered values.

``col_contiguous()`` says whether the columns are contiguous (unit row
stride and more than one row); ``column_slice(col)`` then returns a column
as a slice, and ``pack_column(col, rows, dst)`` packs the rows ``rows``
(an ``IndexBlock``) of a centered column into ``dst``.

.. _lanes:

Lanes
-----

A *lane* is a contiguous run of a dense matrix: a column when ``X`` is in
Fortran order, a row when it is in C order. The matrix-vector products are
written in terms of lanes rather than rows and columns, because what decides
the inner loop is which direction is contiguous, not which product is asked
for (:doc:`products`). The sandwich's packed panel columns are lanes too.

.. figure:: /_static/developers/lanes.svg
   :width: 100%
   :target: ../_static/developers/lanes.svg
   :alt: The same 6 x 4 matrix in Fortran and in C order, with each lane
         shaded and its memory addresses.

   The same 6 x 4 matrix in both layouts. Each shade is one lane; the numbers
   are the offsets of the entries in memory, so a lane is a run of
   consecutive addresses. In Fortran order there are 4 lanes of 6 entries, in
   C order 6 lanes of 4.

``Centered::col_contiguous`` decides which way a dense product looks at
``X``. A view strided in both directions (``x[::2, ::3]``) has no contiguous
direction; it is treated like C order (lanes are rows) and read entry by
entry.

The ``Center`` of a lane
------------------------

The center a kernel subtracts depends on what a lane is. A lane that is a
column has one center for all its entries (the center of that column); a
lane that is a row has one center per entry (entry ``k`` is in column ``k``).
The trait ``Center<F>`` abstracts over this, and has three implementations:

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - type
     - meaning
     - ``vector(simd, k)`` / ``tail(k)`` / ``at(e)``
   * - ``()``
     - no center
     - a zero vector / ``0`` / ``0``: nothing is loaded
   * - ``F``
     - one center for the whole lane (a column)
     - the center splatted / the center / the center
   * - ``&[F]``
     - one center per entry (a row)
     - the ``k``-th vector of the slice / the ``k``-th tail entry / ``c[e]``

``slice(entries)`` restricts a center to the entries a kernel reads, so that
``vector`` and ``tail`` count from the start of that range (a no-op for
``()`` and ``F``).

The lane kernels
----------------

Two SIMD kernels do the arithmetic of every dense matrix-vector product, one
per direction a product can take over a set of lanes:

``dot_lanes::<S, F, C, N, SQUARE>(simd, x, c, w) -> [F; N]``
   reduces each of ``N`` lanes to one number:
   ``sum_k (x[t][k] - c[t][k]) * w[k]``. Every lane keeps two vector
   accumulators that take the vectors of entries in turn, so four lanes give
   eight independent multiply-add chains (one lane alone would be bound by
   the latency of the multiply-add).

``axpy_lanes::<S, F, C, N, SQUARE>(simd, x, c, a, y)``
   adds multiples of ``N`` lanes to one vector:
   ``y[k] += sum_t (x[t][k] - c[t][k]) * a[t]``, the lanes added in order.
   ``y[k]`` is loaded into a local, the ``N`` multiply-adds go into it, and it
   is stored once.

Both take ``N`` lanes at a time (the products use ``N = 4`` and then ``N =
1`` for the rest) so that one pass over the vector the lanes share, the
weights ``w`` or the result ``y``, serves ``N`` lanes. With ``SQUARE`` the
centered entry is squared before it is multiplied, which gives the weighted
sums of squares. Each first slices everything to one length, so the compiler
drops the bounds checks of the loop.

.. figure:: /_static/developers/lane-kernels.svg
   :width: 100%
   :target: ../_static/developers/lane-kernels.svg
   :alt: dot_lanes reading four lanes and a shared vector with two
         accumulators per lane; axpy_lanes adding four scaled lanes into y.

   How the two kernels walk four lanes. ``dot_lanes`` loads each vector of
   ``w`` once for all four lanes and alternates even and odd vectors between
   two accumulators per lane. ``axpy_lanes`` streams the four lanes side by
   side and updates each vector of ``y`` with one load and one store.

``dot_lanes_at`` and ``axpy_lanes_at`` are the same arithmetic for lanes that
cannot be read as slices, because they are not contiguous or because only
some of their entries are used: they take ``ArrayView1``\ s and an iterator
of entry indices, and go entry by entry, in entry order, without SIMD: the
same subtraction, optional square and multiply-add per entry.

``unzip`` turns an array of pairs into a pair of arrays; the kernels use it
to split ``N`` slices into their vector parts and their tails at once.

Block plans: ``Blocks`` and ``for_each``
----------------------------------------

The blocked kernels are written as a walk over a plan, a packing stage and an
arithmetic kernel that only ever sees slices. ``Blocks`` is the plan of one
axis: the range ``start..end`` cut into consecutive blocks of ``step``
indices, the last one possibly shorter.

* ``len()`` is the number of blocks, ``step()`` their length,
  ``len_indices()`` the number of indices, ``get(b)`` block ``b``.
* ``iter()`` walks the blocks in order; ``par_iter()`` is an indexed rayon
  iterator over them, which can be zipped with the matching chunks of an
  output.
* ``part(w, n_parts)`` is share ``w`` of a static split into ``n_parts``
  contiguous shares: the blocks ``[w * n / n_parts, (w + 1) * n / n_parts)``
  of the ``n`` blocks. The shares are adjacent, cover the plan once, and
  consist of whole blocks of the plan.

``for_each(iter, parallel, f)`` runs ``f`` on every item of an indexed rayon
iterator, split between the threads if ``parallel`` and in order on the
calling thread otherwise (it sets ``with_min_len(usize::MAX)``, which leaves
rayon one job). A walk whose level of parallelism depends on the shape is
written once with it, rather than once per case.

.. _partial-sums:

Deterministic reductions: ``partial_sums``
------------------------------------------

Where several threads add into the same result, none of the kernels uses
atomics or rayon's ``fold``/``reduce``. Instead:

``partial_sums(n_workers, out, work)``
   runs ``work(w, partial)`` for every worker ``w`` in parallel, each on its
   own zeroed copy of ``out`` (allocated in parallel, since faulting in the
   pages is a visible cost), then adds the copies to ``out``. The addition is
   parallel over chunks of ``REDUCE_BLOCK`` = 4096 entries, and within a chunk
   the copies are added in worker order. ``work`` must only accumulate into
   its buffer; with one worker it runs on ``out`` directly.
   ``try_partial_sums`` is the same for workers that can fail (the first
   error in worker order is returned).

``row_partials(n, out, accumulate)``
   is ``partial_sums`` over the rows ``0..n``: one contiguous range of rows
   per thread. It runs on one thread, directly on ``out``, when there are
   fewer than ``PARALLEL_MIN_ROWS`` (16384) rows, when the pool has one
   thread, or when ``out`` has more entries than there are rows. The
   categorical scatter uses it.

.. figure:: /_static/developers/partial-sums.svg
   :width: 100%
   :target: ../_static/developers/partial-sums.svg
   :alt: Four workers' private copies of out added to out chunk by chunk, in
         worker order.

   ``partial_sums`` with four workers. Any thread may take any chunk of the
   reduction, but inside a chunk every entry receives the partials in worker
   order.

Because each worker's share is fixed by a static split (``Blocks::part``, or
the row ranges of ``row_partials``) and the copies are added in a fixed
order, the result depends on the number of threads but never on their
timing: two runs on the same pool agree bit for bit, which the reference
tests check. Results on pools of different sizes may differ in the last bits.

Mirroring
---------

The sandwich computes only the lower triangle of its square result.
``mirror_lower_triangle(a)`` then copies it into the upper one: the matrix is
split into quadrants, the upper right one is assigned the transpose of the
lower left one with a parallel ``Zip`` over rows, and the two diagonal
quadrants are mirrored recursively under ``rayon::join``, down to blocks of
``LEAF`` = 64 rows done by one task.
