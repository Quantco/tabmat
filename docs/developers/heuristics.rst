Heuristics and the measurements behind them
===========================================

This page lists every tuned constant and shape rule of the Rust kernels, with
the measurements that justify it. It is the record: the source comments
state the rule and point here.

For each entry: **where** it lives (paths relative to
``src/tabmat/crabmat/``), **what** it decides, the **rule** in plain words,
the **measurements** per machine, where the machines **disagree**, and what is
**unmeasured**.

Machines and sources
--------------------

**Mac**
   Apple M-series laptop, 12 threads. Shared with other work and often
   under load; several runs were on battery. Ratios come from paired,
   alternating runs; absolute numbers are less reliable than ratios.

**Xeon**
   Xeon Platinum 8488C, 8 cores / 16 threads, KVM guest, AVX-512. Idle
   cores drop into the C6 sleep state (190 us exit latency) unless C6 is
   disabled. Memory-bound single-thread timings drifted by up to 2x within
   minutes there, so only large effects are solid.

The figures come from the doc comments of ``kernels/mod.rs``,
``kernels/dense.rs`` and ``kernels/categorical.rs`` as of commit ``32d85d5``,
the hand-over notes of the porting sessions (``crabmat-dense-idiomatic.md``,
``crabmat-dense-allcases.md``, ``crabmat-categorical-idiomatic.md``,
``crabmat-sparse-split-idiomatic.md``, ``crabmat-sparse-split-step3.md``) and
the raw files of ``dense-measurements/`` (``thresholds-mac12.txt``,
``thresholds16.txt``, ``thresholds8.txt``, ``wake.txt``, ``tiles.txt``,
``axis-x86.txt``, ``axis-rule-check-x86.txt``), all from December 2026. Where
a table is copied from a raw file, its numbers are as written there; the only
computed columns are what the current rule picks for a shape, worked out from
the code.

The simplification after review (``crabmat-dense`` up to ``37d5ad4``)
removed these records from the source, which now keeps each rule with at
most one number. It added two measurements, marked *(new)* below:
``SWEEP_COLS`` (``72f2248``) and the compile-time no-center path
(``6993dbe``). Both were paired runs on the Mac (12 threads) on AC power;
the commit messages give the load.

Timings written ``a/b`` are median/minimum. "Calls 0.3 ms apart" means the
benchmark paused between calls, so the thread pool was idle before each call,
as between the calls of a real fitting loop.

Summary
-------

.. list-table::
   :header-rows: 1
   :widths: 24 22 54

   * - constant or rule
     - where
     - decides
   * - :ref:`X_ROW_BLOCK <h-sandwich-blocks>` = 512
     - ``kernels/dense.rs``
     - selected rows of ``X`` per block: the length of a panel column
   * - :ref:`OUT_ROW_BLOCK <h-sandwich-blocks>` = 32
     - ``kernels/dense.rs``
     - rows of ``out`` per ``TriangleBlock``
   * - :ref:`OUT_COL_BLOCK <h-sandwich-blocks>` = 512
     - ``kernels/dense.rs``
     - columns of ``out`` per ``R`` panel
   * - :ref:`SWEEP_COLS <h-sandwich-blocks>` = 128
     - ``kernels/dense.rs``
     - columns of ``out`` a row block sweeps before it returns to its first row
   * - :ref:`tile_fits <h-tile-fits>`
     - ``kernels/dense.rs``
     - the register tile shapes per instruction set
   * - :ref:`PARALLEL_MIN_TERMS <h-parallel-min-terms>` = 2 000 000
     - ``kernels/dense.rs``
     - sandwiches of at most this many terms run on one thread
   * - :ref:`Split::new <h-split>`
     - ``kernels/dense.rs``
     - which level of the sandwich walk the threads split
   * - :ref:`centering at pack time <h-center>` (``Sandwich::reads_x_in_place``)
     - ``kernels/dense.rs``
     - where the sandwich subtracts the center
   * - :ref:`PARALLEL_MIN_WORK <h-parallel-min-work>` = 1 000 000
     - ``kernels/dense.rs``
     - products of at most this many entries run on one thread
   * - :ref:`BlockAxis::new <h-block-axis>`
     - ``kernels/dense.rs``
     - whether a product is cut into blocks of lanes or of entries
   * - :ref:`ENTRY_BLOCK <h-entry-lane-block>` = 4096
     - ``kernels/dense.rs``
     - entries per block of a product cut along the entries
   * - :ref:`LANE_BLOCK <h-entry-lane-block>` = 1024, and the lane block step
     - ``kernels/dense.rs`` (``Product::new``)
     - lanes per block of a product cut along the lanes
   * - :ref:`the two-level sum <h-two-level>`
     - ``kernels/dense.rs`` (``Product::run``)
     - a per-block buffer when lanes are summed in blocks of lanes
   * - :ref:`the compile-time no-center path <h-no-center>`
     - ``kernels/mod.rs`` (``impl Center for ()``)
     - no subtraction at all for uncentered row lanes
   * - :ref:`Selection::unordered's length rule <h-selection>`
     - ``kernels/mod.rs``
     - when an index array counts as "all entries"
   * - :ref:`index validation strategy, VALIDATE_CHUNK <h-validation>` = 1024
     - ``kernels/mod.rs``
     - where an index is checked
   * - :ref:`partial_sums, REDUCE_BLOCK <h-partial-sums>` = 4096
     - ``kernels/mod.rs``
     - how per-thread results are combined
   * - :ref:`row_partials, PARALLEL_MIN_ROWS <h-row-partials>` = 16384
     - ``kernels/mod.rs``
     - when the categorical scatter runs on one thread
   * - :ref:`mirror LEAF <h-mirror>` = 64
     - ``kernels/mod.rs``
     - block size of the recursive mirror
   * - :ref:`MAY_SKIP <h-may-skip>`
     - ``kernels/categorical.rs``
     - a separate kernel without the skip check
   * - :ref:`categorical loop forms <h-cat-loops>`
     - ``kernels/categorical.rs``
     - in-loop category check, chunk loop and ``move`` closure of ``matvec``

The dense sandwich
------------------

.. _h-sandwich-blocks:

Block sizes: ``X_ROW_BLOCK``, ``OUT_ROW_BLOCK``, ``OUT_COL_BLOCK``, ``SWEEP_COLS``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, the constants at the top; used by ``sandwich``
        and ``Sandwich::walk``.
:Decides: ``X_ROW_BLOCK`` = 512 selected rows of ``X`` per block (the length
          of a panel column). ``OUT_ROW_BLOCK`` = 32 rows of ``out`` per
          ``TriangleBlock`` (the ``L`` columns one task multiplies: 32
          columns of 512 rows are 128 KiB of ``float64``).
          ``OUT_COL_BLOCK`` = ``16 * OUT_ROW_BLOCK`` = 512 columns of ``out``
          per ``R`` panel (the ``R`` columns the tasks of one step share: 512
          columns of 512 rows are 2 MiB of ``float64``); a multiple of
          ``OUT_ROW_BLOCK`` so that every column block starts at a row block.
          ``SWEEP_COLS`` = 128 columns of ``out`` a row block sweeps before it
          returns to its first row, so that the ``R`` columns of a sweep are
          reused for every row of tiles.
:Measurements: None in the port. The values are the parameters of the C++
               kernel (``thresh1d``, ``kratio``, ``innerblock`` and its row
               step), which the port first kept as binding parameters and
               then turned into these named constants (hand-over note).
:Measurements (new): ``SWEEP_COLS`` against sweeping a whole column block
                     (bit-identical results), Mac: at one thread the
                     whole-block sweep was 1-2% faster on every wide shape
                     (2000 x 2000, 20000 x 500, 100000 x 600, 8000 x 600,
                     4000 x 300, 1000 x 400); at 12 threads it was 4-9%
                     slower on 100000 x 600 (both orders), up to 8% slower on
                     centered 20000 x 500 and 4% faster on 2000 x 2000.
                     Tall Fortran-ordered matrices matter most, so
                     ``SWEEP_COLS`` stays. Likely mechanism (not checked
                     with counters): those shapes split the rows of ``X``,
                     so every worker has its own ``R`` panel, 2 MiB in use
                     per worker with a whole-block sweep against 512 KiB.
:Unmeasured: ``X_ROW_BLOCK``, ``OUT_ROW_BLOCK`` and ``OUT_COL_BLOCK`` on both
             machines, ``SWEEP_COLS`` on the Xeon. The cache sizes quoted are
             arithmetic, not measurements.

.. _h-tile-fits:

The register tile: ``tile_fits``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``tile_fits`` and ``TriangleBlock::tile_rows``.
:Decides: The widest tile of each row of tiles.
:Rule: A tile of ``IB x JB`` fits if ``IB * JB + JB < S::REGISTER_COUNT``:
       its accumulators and the ``JB`` vectors of ``R`` of a step, with a
       register left for one vector of ``L``. With 32 registers (NEON,
       AVX-512) that is 4 x 6; with 16 (AVX2, SSE, scalar) 4 x 3. Narrower
       tiles cover the rest (:doc:`sandwich`).
:Measurements:
   * Mac (NEON), from the source comment: the 4 x 6 tile was 3-7% faster than
     4 x 4 on sandwiches of 100 to 2000 columns, at 1 and at 12 threads, and
     level with it on narrower ones: the 4 x 4 tile already keeps the
     multiply-add units busy, and the wider one needs fewer loads per
     multiply-add (24 on 10 loads against 16 on 8). 6 x 4 and 5 x 5 fit as
     well and gained nothing. (The hand-over note gives the range as 64-2000
     columns.)
   * AVX2, from the assembly (compiled for ``x86_64-apple-darwin`` on the Mac
     and read): the 4 x 4 tile kept 6 of its 16 accumulators on the stack, 44
     instructions with 12 stack moves per step, against none for 4 x 3 (23
     instructions). On NEON the 4 x 4 loop is 26 instructions with no stack
     moves. The AVX-512 build has a zmm 4 x 4 loop of 16 FMAs in 28
     instructions, no stack moves.
   * Xeon (``tiles.txt``), timings. Hand-over note: on AVX2 the 4 x 3 tile
     against a forced 4 x 4 was 0.66-0.87 on every shape (the register rule
     holds); on AVX-512, 4 x 6 against 4 x 4 was 0.72-1.00 at one thread and
     within noise at 8 and 16 threads. The tables below have exceptions to
     both summaries: on AVX2, ``1000000 x 10`` at one thread is level (1.01);
     on AVX-512 at one thread, ``1000000 x 10`` (1.31 best of, 0.97 median)
     and ``2000 x 2000`` (1.12, 1.09) are slower with the wider tile.

   .. list-table:: Xeon, AVX-512, 1 thread(s), best of 8 x 3, load 1.27
      :header-rows: 1

      * - shape
        - 4 x 4 (ms)
        - 4 x 6 (ms)
        - 4 x 6 / 4 x 4
        - median ratio
      * - 1000000x10
        - 9.293
        - 12.160
        - 1.31
        - 0.97
      * - 200000x100
        - 64.389
        - 64.450
        - 1.00
        - 0.95
      * - 20000x500
        - 128.990
        - 125.149
        - 0.97
        - 0.93
      * - 2000x2000
        - 170.682
        - 191.076
        - 1.12
        - 1.09
      * - 100000x600
        - 931.229
        - 667.613
        - 0.72
        - 0.71
      * - 600000x20
        - 16.826
        - 13.420
        - 0.80
        - 0.89
      * - 400000x32
        - 21.118
        - 18.583
        - 0.88
        - 0.96
      * - 300000x48
        - 30.980
        - 27.750
        - 0.90
        - 0.99
      * - 200000x64
        - 31.822
        - 28.265
        - 0.89
        - 0.95
      * - 2000x10
        - 0.011
        - 0.011
        - 0.97
        - 1.00
      * - 2000x100
        - 0.693
        - 0.646
        - 0.93
        - 0.95
      * - 4000x300
        - 9.565
        - 8.866
        - 0.93
        - 0.92
      * - 8000x600
        - 74.847
        - 69.238
        - 0.93
        - 0.95
      * - 1000x400
        - 4.343
        - 3.205
        - 0.74
        - 0.74

   .. list-table:: Xeon, AVX-512, 8 thread(s), best of 8 x 3, load 1.70
      :header-rows: 1

      * - shape
        - 4 x 4 (ms)
        - 4 x 6 (ms)
        - 4 x 6 / 4 x 4
        - median ratio
      * - 1000000x10
        - 2.159
        - 1.865
        - 0.86
        - 1.14
      * - 200000x100
        - 7.729
        - 8.005
        - 1.04
        - 1.03
      * - 20000x500
        - 14.836
        - 14.763
        - 1.00
        - 1.00
      * - 2000x2000
        - 42.385
        - 35.938
        - 0.85
        - 0.78
      * - 100000x600
        - 98.678
        - 99.024
        - 1.00
        - 0.98
      * - 600000x20
        - 2.774
        - 2.486
        - 0.90
        - 1.03
      * - 400000x32
        - 3.188
        - 3.303
        - 1.04
        - 1.00
      * - 300000x48
        - 4.943
        - 4.413
        - 0.89
        - 0.97
      * - 200000x64
        - 4.983
        - 4.704
        - 0.94
        - 1.00
      * - 2000x10
        - 0.013
        - 0.013
        - 0.98
        - 1.03
      * - 2000x100
        - 0.277
        - 0.247
        - 0.89
        - 1.03
      * - 4000x300
        - 1.603
        - 1.435
        - 0.90
        - 1.06
      * - 8000x600
        - 9.039
        - 8.763
        - 0.97
        - 1.03
      * - 1000x400
        - 1.481
        - 1.879
        - 1.27
        - 1.11

   .. list-table:: Xeon, AVX-512, 16 thread(s), best of 8 x 3, load 3.84
      :header-rows: 1

      * - shape
        - 4 x 4 (ms)
        - 4 x 6 (ms)
        - 4 x 6 / 4 x 4
        - median ratio
      * - 1000000x10
        - 1.449
        - 1.556
        - 1.07
        - 1.11
      * - 200000x100
        - 8.779
        - 7.834
        - 0.89
        - 0.92
      * - 20000x500
        - 21.122
        - 17.699
        - 0.84
        - 0.92
      * - 2000x2000
        - 46.853
        - 37.966
        - 0.81
        - 0.80
      * - 100000x600
        - 129.073
        - 118.612
        - 0.92
        - 0.91
      * - 600000x20
        - 1.919
        - 1.929
        - 1.01
        - 0.90
      * - 400000x32
        - 2.565
        - 2.899
        - 1.13
        - 1.08
      * - 300000x48
        - 4.119
        - 4.332
        - 1.05
        - 1.06
      * - 200000x64
        - 4.603
        - 4.516
        - 0.98
        - 1.04
      * - 2000x10
        - 0.014
        - 0.011
        - 0.83
        - 0.94
      * - 2000x100
        - 0.297
        - 0.308
        - 1.03
        - 0.99
      * - 4000x300
        - 2.716
        - 2.823
        - 1.04
        - 0.97
      * - 8000x600
        - 29.233
        - 25.470
        - 0.87
        - 0.97
      * - 1000x400
        - 1.490
        - 1.904
        - 1.28
        - 1.16

   .. list-table:: Xeon, AVX2 build, 1 thread(s), best of 8 x 3, load 1.36
      :header-rows: 1

      * - shape
        - 4 x 4 forced (ms)
        - 4 x 3 (ms)
        - 4 x 3 / 4 x 4
        - median ratio
      * - 1000000x10
        - 10.978
        - 11.056
        - 1.01
        - 0.95
      * - 200000x100
        - 89.303
        - 68.565
        - 0.77
        - 0.76
      * - 20000x500
        - 188.126
        - 135.890
        - 0.72
        - 0.72
      * - 2000x2000
        - 274.832
        - 197.306
        - 0.72
        - 0.70
      * - 100000x600
        - 1346.194
        - 969.292
        - 0.72
        - 0.73
      * - 600000x20
        - 17.139
        - 14.563
        - 0.85
        - 0.88
      * - 400000x32
        - 22.881
        - 18.824
        - 0.82
        - 0.84
      * - 300000x48
        - 34.192
        - 26.946
        - 0.79
        - 0.81
      * - 200000x64
        - 39.138
        - 29.782
        - 0.76
        - 0.78
      * - 2000x10
        - 0.014
        - 0.012
        - 0.87
        - 0.85
      * - 2000x100
        - 0.941
        - 0.704
        - 0.75
        - 0.77
      * - 4000x300
        - 12.490
        - 8.805
        - 0.70
        - 0.69
      * - 8000x600
        - 97.054
        - 68.159
        - 0.70
        - 0.71
      * - 1000x400
        - 6.255
        - 4.465
        - 0.71
        - 0.72

   .. list-table:: Xeon, AVX2 build, 8 thread(s), best of 8 x 3, load 2.10
      :header-rows: 1

      * - shape
        - 4 x 4 forced (ms)
        - 4 x 3 (ms)
        - 4 x 3 / 4 x 4
        - median ratio
      * - 1000000x10
        - 2.110
        - 1.826
        - 0.87
        - 0.91
      * - 200000x100
        - 13.284
        - 9.602
        - 0.72
        - 0.73
      * - 20000x500
        - 28.535
        - 18.919
        - 0.66
        - 0.69
      * - 2000x2000
        - 57.436
        - 41.506
        - 0.72
        - 0.73
      * - 100000x600
        - 196.202
        - 128.602
        - 0.66
        - 0.67
      * - 600000x20
        - 3.422
        - 2.588
        - 0.76
        - 0.84
      * - 400000x32
        - 4.121
        - 3.028
        - 0.73
        - 0.81
      * - 300000x48
        - 6.292
        - 4.853
        - 0.77
        - 0.78
      * - 200000x64
        - 6.607
        - 4.814
        - 0.73
        - 0.77
      * - 2000x10
        - 0.015
        - 0.012
        - 0.83
        - 0.84
      * - 2000x100
        - 0.315
        - 0.290
        - 0.92
        - 0.95
      * - 4000x300
        - 2.480
        - 1.924
        - 0.78
        - 0.80
      * - 8000x600
        - 17.034
        - 11.791
        - 0.69
        - 0.70
      * - 1000x400
        - 2.075
        - 1.526
        - 0.74
        - 0.90

:Disagreement: None in direction. The AVX-512 gain is smaller and noisier
               than the NEON one.
:Unmeasured: The AVX-512 and AVX2 paths cannot run on the Mac (Rosetta gives
             ``pulp`` neither), and CI runners only sometimes have AVX-512.
             Every entry has its own accumulator, so the tile shape never
             changes the result (checked bit-identical).

.. _h-parallel-min-terms:

One thread for small sandwiches: ``PARALLEL_MIN_TERMS``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``PARALLEL_MIN_TERMS``; used in ``sandwich``.
:Decides: Whether a sandwich uses all threads or one.
:Rule: A sandwich of at most 2 000 000 terms (selected rows times the
       entries of the lower triangle of ``out``, ``n_rows * n_cols *
       (n_cols + 1) / 2``) runs on one thread: waking the threads of an idle
       pool costs what this much work takes on one thread.
:Measurements: From the source comment, with calls 0.3 ms apart (medians, one
               thread against all):

   * Mac, 12 threads: the wake-up costs about 0.1 ms. ``20000 x 10`` (1.1M
     terms) took 103 us against 130; ``2000 x 50`` (2.6M) 129 against 90.
   * Xeon, 16 threads, idle cores in C6 (190 us to wake): 0.3-0.9 ms, and one
     thread still won at 6M terms (``5000 x 50``, 357 us against 504). With C6
     disabled that machine broke even near 1M terms.
   * The value is where the Mac breaks even, so the Xeon gives up to 0.3 ms
     on products between this and about 10M terms.

   The raw runs (``thresholds-mac12.txt``, ``thresholds16.txt``,
   ``thresholds8.txt``; Fortran order, threshold switched off, us). The last
   column is what the current rule does:

   .. list-table::
      :header-rows: 1

      * - shape
        - terms
        - Mac: 1 thread
        - Mac: 12 threads
        - Xeon: 1 thread
        - Xeon: 16 threads
        - Xeon (8-thread run): 1 thread
        - Xeon: 8 threads
        - parallel now
      * - 1000x10
        - 55,000
        - 7.6/6.2
        - 25.0/17.9
        - 7.8/7.0
        - 306.2/23.0
        - 7.8/6.9
        - 262.5/19.5
        - no
      * - 2000x10
        - 110,000
        - 14.0/12.2
        - 80.8/35.0
        - 13.2/10.9
        - 340.7/38.8
        - 12.5/10.8
        - 311.5/36.2
        - no
      * - 5000x10
        - 275,000
        - 29.8/25.7
        - 95.9/49.9
        - 30.1/25.4
        - 335.9/49.0
        - 30.2/25.4
        - 325.6/42.1
        - no
      * - 10000x10
        - 550,000
        - 56.8/47.9
        - 111.0/51.5
        - 58.4/50.5
        - 309.0/64.2
        - 57.1/50.0
        - 370.0/49.1
        - no
      * - 20000x10
        - 1,100,000
        - 102.5/92.7
        - 130.3/71.5
        - 139.9/121.5
        - 323.2/73.7
        - 136.5/120.1
        - 419.3/76.2
        - no
      * - 50000x10
        - 2,750,000
        - 266.7/229.8
        - 182.5/113.5
        - 374.9/335.3
        - 352.9/98.1
        - 357.2/326.6
        - 404.1/122.8
        - yes
      * - 2000x50
        - 2,550,000
        - 128.9/118.3
        - 89.6/64.7
        - 171.1/147.9
        - 445.7/85.4
        - 170.5/145.7
        - 505.1/120.6
        - yes
      * - 5000x50
        - 6,375,000
        - 350.6/305.6
        - 241.0/109.1
        - 331.0/283.2
        - 516.1/166.3
        - 323.3/282.6
        - 962.5/328.2
        - yes
      * - 20000x50
        - 25,500,000
        - 1422.2/1228.0
        - 472.5/317.0
        - 1818.5/1542.8
        - 1151.2/535.7
        - 1754.3/1541.3
        - 1271.2/647.2
        - yes
      * - 500x200
        - 10,050,000
        - 410.0/371.5
        - 393.2/273.0
        - 923.3/674.0
        - 1000.3/402.9
        - 910.4/675.5
        - 1185.1/346.5
        - yes
      * - 2000x200
        - 40,200,000
        - 1650.0/1570.1
        - 650.4/521.9
        - 2517.5/2168.7
        - 1463.0/754.9
        - 2546.8/2186.0
        - 1187.4/763.0
        - yes

   The cost of a parallel call after an idle pause on the Xeon is the C6 exit
   of the worker cores (16-30 C6 entries per call); with C6 on, the median
   parallel overhead was 250-950 us after a 0.05-3 ms pause, with C6
   disabled 80-200 us (``wake.txt``):

   .. list-table:: Xeon, C6 enabled: matvec, Fortran order, n x 10 (median/min, us)
      :header-rows: 1

      * - pause (us)
        - entries
        - 1 thread
        - 16 threads
        - C6 entries per call
        - 8 threads
        - C6 entries per call
      * - 0
        - 200,000
        - 37.2/35.7
        - 99.6/78.4
        - 0.8
        - 76.5/64.4
        - 0.5
      * - 0
        - 500,000
        - 169.6/150.1
        - 844.6/189.9
        - 24.0
        - 27.5/23.9
        - 0.5
      * - 0
        - 1,000,000
        - 333.1/301.2
        - 53.9/45.5
        - 0.3
        - 46.4/39.4
        - 0.6
      * - 0
        - 2,000,000
        - 620.7/604.6
        - 91.5/80.6
        - 0.8
        - 94.8/79.3
        - 1.1
      * - 50
        - 200,000
        - 39.2/37.6
        - 367.0/98.7
        - 16.6
        - 270.7/82.9
        - 9.8
      * - 50
        - 500,000
        - 168.4/150.7
        - 942.0/187.5
        - 25.8
        - 79.5/41.4
        - 5.7
      * - 50
        - 1,000,000
        - 342.7/303.2
        - 106.2/61.2
        - 9.1
        - 198.0/57.2
        - 7.6
      * - 50
        - 2,000,000
        - 622.4/604.8
        - 219.8/109.8
        - 11.7
        - 380.4/109.9
        - 9.3
      * - 300
        - 200,000
        - 39.0/36.3
        - 783.1/109.1
        - 19.7
        - 496.3/89.0
        - 16.0
      * - 300
        - 500,000
        - 167.8/150.2
        - 961.0/195.9
        - 29.8
        - 267.8/41.2
        - 10.9
      * - 300
        - 1,000,000
        - 308.8/301.2
        - 160.1/77.0
        - 15.8
        - 317.5/54.7
        - 10.9
      * - 300
        - 2,000,000
        - 628.1/604.0
        - 345.9/114.7
        - 16.1
        - 345.7/105.8
        - 11.4
      * - 3000
        - 200,000
        - 105.3/67.0
        - 919.3/418.1
        - 36.0
        - 841.1/90.1
        - 33.7
      * - 3000
        - 500,000
        - 324.4/221.9
        - 1320.9/679.3
        - 46.8
        - 356.7/88.4
        - 26.5
      * - 3000
        - 1,000,000
        - 396.2/325.4
        - 358.8/200.8
        - 31.9
        - 471.2/142.7
        - 27.6
      * - 3000
        - 2,000,000
        - 710.5/630.7
        - 434.8/265.2
        - 33.5
        - 320.4/167.2
        - 26.7

   .. list-table:: Xeon, C6 enabled: sandwich, Fortran order, 300 us pause (median/min, us)
      :header-rows: 1

      * - shape
        - terms
        - 1 thread
        - 16 threads
        - 8 threads
      * - 20000x10
        - 1,100,000
        - 146.9/143.6
        - 183.6/74.9
        - 404.2/68.9
      * - 50000x10
        - 2,750,000
        - 395.2/380.7
        - 397.1/94.7
        - 436.6/79.1
      * - 5000x50
        - 6,375,000
        - 356.7/338.0
        - 503.5/196.6
        - 833.0/148.4
      * - 20000x50
        - 25,500,000
        - 1952.8/1867.7
        - 1091.5/471.0
        - 943.6/470.5
      * - 500x200
        - 10,050,000
        - 927.2/704.9
        - 1035.4/449.9
        - 1012.4/361.0
      * - 2000x200
        - 40,200,000
        - 2639.3/2432.0
        - 1511.0/777.3
        - 1578.9/829.1

   .. list-table:: Xeon, C6 disabled: matvec, Fortran order, n x 10 (median/min, us)
      :header-rows: 1

      * - pause (us)
        - entries
        - 1 thread
        - 16 threads
        - C6 entries per call
        - 8 threads
        - C6 entries per call
      * - 0
        - 200,000
        - 39.3/38.5
        - 101.5/82.6
        - 0.0
        - 80.3/67.9
        - 0.0
      * - 0
        - 500,000
        - 176.4/154.4
        - 434.9/191.4
        - 0.0
        - 27.5/22.3
        - 0.0
      * - 0
        - 1,000,000
        - 310.9/309.0
        - 54.6/45.0
        - 0.0
        - 48.2/40.3
        - 0.0
      * - 0
        - 2,000,000
        - 734.7/621.8
        - 94.5/83.9
        - 0.0
        - 105.3/94.0
        - 0.0
      * - 50
        - 200,000
        - 38.8/37.0
        - 111.6/98.8
        - 0.0
        - 105.9/89.0
        - 0.0
      * - 50
        - 500,000
        - 172.4/154.9
        - 201.3/182.0
        - 0.0
        - 46.6/38.6
        - 0.0
      * - 50
        - 1,000,000
        - 373.4/311.9
        - 76.9/65.6
        - 0.0
        - 69.2/59.2
        - 0.0
      * - 50
        - 2,000,000
        - 636.6/617.8
        - 111.0/99.6
        - 0.0
        - 113.2/105.0
        - 0.0
      * - 300
        - 200,000
        - 39.6/36.8
        - 117.0/92.9
        - 0.0
        - 114.6/91.2
        - 0.0
      * - 300
        - 500,000
        - 169.2/155.4
        - 205.5/184.3
        - 0.0
        - 54.9/44.3
        - 0.0
      * - 300
        - 1,000,000
        - 330.3/312.8
        - 81.5/71.3
        - 0.0
        - 79.0/66.0
        - 0.0
      * - 300
        - 2,000,000
        - 646.8/621.3
        - 113.0/101.5
        - 0.0
        - 112.2/94.9
        - 0.0
      * - 3000
        - 200,000
        - 47.2/40.2
        - 141.1/112.4
        - 0.0
        - 117.2/93.2
        - 0.0
      * - 3000
        - 500,000
        - 229.0/182.1
        - 249.0/204.3
        - 0.0
        - 81.1/63.8
        - 0.0
      * - 3000
        - 1,000,000
        - 578.7/425.5
        - 139.5/88.7
        - 0.0
        - 135.5/99.9
        - 0.0
      * - 3000
        - 2,000,000
        - 1452.6/1125.7
        - 224.1/139.3
        - 0.0
        - 227.7/167.0
        - 0.0

   .. list-table:: Xeon, C6 disabled: sandwich, Fortran order, 300 us pause (median/min, us)
      :header-rows: 1

      * - shape
        - terms
        - 1 thread
        - 16 threads
        - 8 threads
      * - 20000x10
        - 1,100,000
        - 146.0/144.4
        - 84.5/75.4
        - 77.5/68.3
      * - 50000x10
        - 2,750,000
        - 396.1/393.8
        - 112.6/96.9
        - 155.4/101.9
      * - 5000x50
        - 6,375,000
        - 364.0/352.5
        - 191.1/167.8
        - 201.0/172.5
      * - 20000x50
        - 25,500,000
        - 2303.2/2015.2
        - 366.2/324.0
        - 404.8/323.8
      * - 500x200
        - 10,050,000
        - 761.5/716.0
        - 560.3/482.8
        - 463.3/409.3
      * - 2000x200
        - 40,200,000
        - 2595.4/2484.7
        - 855.1/772.2
        - 881.6/807.0

:Disagreement: Yes. Break-even is 1.5-2M terms on the Mac and 10M or more on
               the Xeon with C6 on (about 1M with C6 off). The value follows
               the Mac.
:Unmeasured: Other x86 machines, bare metal rather than a VM, and other
             C-state settings.

.. _h-split:

The thread split of the sandwich: ``Split::new``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``Split::new`` (``Sandwich::split`` before
        ``37d5ad4``).
:Decides: ``Split::XRows`` (workers take blocks of rows of ``X``, each with a
          private ``out``) or ``Split::OutRows`` (one walk, rows of ``out``
          split between the threads); see :doc:`sandwich`.
:Rule: ``XRows`` if there is one thread, or if both
       ``workers * n_cols <= 2 * n_rows`` (the copies of ``out`` are at most
       twice the part of ``X`` read) and ``2 * x_blocks >= min(out_blocks,
       threads)`` (enough blocks of rows of ``X``), with ``workers =
       min(x_blocks, threads)``, ``x_blocks = ceil(n_rows / X_ROW_BLOCK)``,
       ``out_blocks = ceil(n_cols / OUT_ROW_BLOCK)``. ``OutRows`` otherwise.
:Measurements: From the source comment. Splitting the rows of ``X`` needs no
               coordination inside the walk and is the faster of the two
               wherever it can use the threads; splitting the rows of ``out``
               forks and joins three times per step.

   * Mac, 12 threads: the rows of ``X`` were 3.6x faster on ``2000 x 100``,
     1.6x on ``4000 x 300`` and 1.2x on ``8000 x 600``.
   * Where the copies were more than twice the part of ``X`` read, the two
     were level or the rows of ``out`` ahead (1.15x on ``4000 x 2000``); up to
     it, the rows of ``X`` were level on the Mac and ahead on the Xeon with 16
     threads (2.3x on ``8000 x 600``, 1.2x on ``6000 x 1000``).
   * With two blocks of rows of ``X``, the rows of ``out`` were 2x faster
     (``1000 x 400``).
   * Hand-over note: on the Xeon the ``X`` split wins beyond ``workers *
     n_cols <= n_rows`` (``8000 x 600`` at 16 threads 2.3x, ``4000 x 1000`` at
     8 threads 1.35x), which is why the right-hand side has the factor 2; on
     the Mac the factor 2 flips three shapes, all level there.

   The raw runs (Fortran order, both splits forced, ms, calls 0.3 ms apart),
   with what the current rule picks at each thread count:

   .. list-table::
      :header-rows: 1

      * - shape
        - Mac 12: X rows
        - Mac 12: out rows
        - rule at 12
        - Xeon 16: X rows
        - Xeon 16: out rows
        - rule at 16
        - Xeon 8: X rows
        - Xeon 8: out rows
        - rule at 8
      * - 2000 x 100
        - 0.32/0.18
        - 0.80/0.71
        - X rows
        - 0.47/0.25
        - 0.76/0.70
        - X rows
        - 0.27/0.23
        - 0.57/0.52
        - X rows
      * - 4000 x 100
        - 0.36/0.31
        - 1.54/1.26
        - X rows
        - 0.56/0.28
        - 1.46/1.33
        - X rows
        - 0.46/0.43
        - 1.12/1.10
        - X rows
      * - 8000 x 100
        - 0.65/0.56
        - 2.98/2.50
        - X rows
        - 0.50/0.46
        - 2.79/2.62
        - X rows
        - 0.48/0.45
        - 2.31/1.98
        - X rows
      * - 30000 x 100
        - 1.87/1.56
        - 11.54/10.83
        - X rows
        - 1.46/1.39
        - 14.95/10.61
        - X rows
        - 1.70/1.54
        - 16.84/15.75
        - X rows
      * - 4000 x 300
        - 2.26/2.11
        - 3.14/3.04
        - X rows
        - 4.26/2.98
        - 7.23/5.62
        - X rows
        - 1.95/1.77
        - 6.10/3.95
        - X rows
      * - 8000 x 300
        - 3.92/3.43
        - 6.34/5.98
        - X rows
        - 3.67/3.01
        - 14.67/9.98
        - X rows
        - 7.22/7.01
        - 14.88/9.45
        - X rows
      * - 16000 x 300
        - 6.76/6.40
        - 12.20/11.61
        - X rows
        - 6.33/5.94
        - 27.16/25.13
        - X rows
        - 7.18/6.78
        - 30.19/27.64
        - X rows
      * - 8000 x 600
        - 13.50/12.49
        - 16.07/15.11
        - X rows
        - 12.87/11.99
        - 29.90/25.26
        - X rows
        - 13.59/13.10
        - 29.02/18.45
        - X rows
      * - 20000 x 600
        - 32.81/28.55
        - 45.22/41.97
        - X rows
        - 33.38/30.46
        - 80.42/75.20
        - X rows
        - 29.95/29.26
        - 73.92/64.81
        - X rows
      * - 40000 x 600
        - 168.86/67.26
        - 94.42/86.87
        - X rows
        - 57.82/55.78
        - 150.10/137.23
        - X rows
        - 57.67/56.29
        - 152.18/142.03
        - X rows
      * - 600 x 400
        - 2.22/1.91
        - 0.98/0.87
        - out rows
        - 4.51/3.10
        - 1.22/1.08
        - out rows
        - 3.78/3.32
        - 1.02/0.97
        - out rows
      * - 1000 x 400
        - 2.14/2.01
        - 1.52/1.36
        - out rows
        - 4.72/2.69
        - 1.72/1.45
        - out rows
        - 3.07/2.44
        - 1.91/1.63
        - out rows
      * - 2000 x 400
        - 2.55/2.37
        - 3.47/2.84
        - out rows
        - 6.62/3.79
        - 4.68/3.08
        - out rows
        - 3.03/2.81
        - 4.43/2.25
        - X rows
      * - 1000 x 1000
        - 13.21/12.45
        - 8.51/6.72
        - out rows
        - 25.42/15.72
        - 8.06/6.85
        - out rows
        - 15.74/14.90
        - 7.25/6.14
        - out rows
      * - 2000 x 1000
        - 16.01/12.66
        - 9.66/9.30
        - out rows
        - 33.86/18.40
        - 15.85/13.95
        - out rows
        - 18.29/17.13
        - 15.22/13.94
        - X rows
      * - 4000 x 1000
        - 20.17/18.94
        - 19.14/18.25
        - X rows
        - 39.59/30.19
        - 30.36/28.86
        - X rows
        - 19.56/18.92
        - 26.31/24.07
        - X rows
      * - 6000 x 1000
        - 27.82/25.50
        - 28.00/23.50
        - X rows
        - 37.32/34.16
        - 44.71/41.66
        - X rows
        - 33.61/33.08
        - 39.88/35.34
        - X rows
      * - 2000 x 2000
        - 63.92/45.16
        - 28.44/25.74
        - out rows
        - 69.78/62.30
        - 51.34/49.97
        - out rows
        - 67.05/65.27
        - 40.94/38.02
        - out rows
      * - 4000 x 2000
        - 95.98/62.30
        - 51.54/50.79
        - out rows
        - 128.81/102.47
        - 89.92/85.04
        - out rows
        - 75.33/71.08
        - 76.64/70.65
        - out rows
      * - 6000 x 2000
        - 120.12/96.11
        - 91.12/87.76
        - out rows
        - 138.83/129.13
        - 136.63/132.48
        - out rows
        - 130.47/127.39
        - 112.75/107.75
        - out rows
      * - 12000 x 2000
        - 189.61/168.17
        - 213.68/164.64
        - X rows
        - 206.48/193.74
        - 266.20/258.13
        - out rows
        - 191.55/187.47
        - 219.12/210.91
        - X rows

   The ratios in the source comment and the medians of these files come from
   different runs and differ in size (for example ``2000 x 100`` on the Mac:
   3.6x in the comment, 0.32 against 0.80 ms here; ``4000 x 2000``: 1.15x in
   the comment for the rows of ``out``, 95.98 against 51.54 ms here); they
   agree in direction.

:Disagreement: Shapes near the boundary (``4000 x 1000``, ``6000 x 1000``,
               ``12000 x 2000``) are level within noise on one machine and
               not on the other. The factor 2 suits the Xeon and is neutral
               on the Mac.
:Unmeasured: C order and row or column subsets (all runs are Fortran order,
             all rows), and parallel packing in the ``OutRows`` split.

.. _h-center:

Centering at pack time, not in the tile
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``Sandwich::reads_x_in_place`` (the comment
        records the decision) and ``Centered::pack_column``.
:Decides: Where the sandwich subtracts the center.
:Rule: The center is subtracted when the ``L`` panel is packed. ``L`` is
       borrowed from ``X`` only for all rows, no center and contiguous
       columns, so a centered product always packs ``L`` and pays a second
       pass over the packed data for ``R``.
:Measurements: From the source comment, on the Mac only: that costs 20-40% on
               narrow Fortran-ordered matrices and nothing on wide ones.
               Subtracting the center inside the register tile instead would
               let narrow centered products borrow ``L`` too, but costs 4-15%
               on wide ones, so it needs a threshold on the number of
               columns. The hand-over note: in-tile centering only pays below
               about 64 columns.

   The parked experiment (``crabmat-dense-allcases.md``; Mac, AC power, best
   of 3 rounds x 3, ms, Fortran order, all rows, centered). "committed" is the
   packing at the time (a predecessor of this branch's code), "fused" packs
   both panels in one pass, "in tile" borrows ``L`` and centers in the tile;
   ratios to the baseline (the line-by-line C++ port):

   .. list-table::
      :header-rows: 1

      * - shape
        - threads
        - baseline
        - committed
        - fused
        - in tile
        - committed / base
        - fused / base
        - in tile / base
      * - 1000000 x 10
        - 12
        - 2.37
        - 1.71
        - 1.58
        - 1.49
        - 0.72
        - 0.67
        - 0.63
      * - 200000 x 100
        - 12
        - 12.59
        - 9.92
        - 10.53
        - 10.23
        - 0.79
        - 0.84
        - 0.81
      * - 20000 x 500
        - 12
        - 28.38
        - 22.20
        - 23.60
        - 23.37
        - 0.78
        - 0.83
        - 0.82
      * - 2000 x 2000
        - 12
        - 45.71
        - 32.61
        - 32.32
        - 35.31
        - 0.71
        - 0.71
        - 0.77
      * - 100000 x 600
        - 12
        - 205
        - 143
        - 163
        - 150
        - 0.70
        - 0.79
        - 0.73
      * - 600000 x 20
        - 12
        - 3.29
        - 2.52
        - 2.33
        - 2.33
        - 0.77
        - 0.71
        - 0.71
      * - 400000 x 32
        - 12
        - 4.46
        - 3.06
        - 3.12
        - 3.04
        - 0.69
        - 0.70
        - 0.68
      * - 300000 x 48
        - 12
        - 5.16
        - 4.05
        - 4.18
        - 4.40
        - 0.78
        - 0.81
        - 0.85
      * - 200000 x 64
        - 12
        - 6.17
        - 4.88
        - 4.76
        - 4.66
        - 0.79
        - 0.77
        - 0.76
      * - 1000000 x 10
        - 1
        - 10.94
        - 8.05
        - 7.69
        - 6.84
        - 0.74
        - 0.70
        - 0.63
      * - 200000 x 100
        - 1
        - 57.70
        - 50.76
        - 51.44
        - 52.64
        - 0.88
        - 0.89
        - 0.91
      * - 20000 x 500
        - 1
        - 109
        - 106
        - 105
        - 114
        - 0.98
        - 0.96
        - 1.04
      * - 2000 x 2000
        - 1
        - 171
        - 161
        - 163
        - 182
        - 0.95
        - 0.96
        - 1.07
      * - 100000 x 600
        - 1
        - 785
        - 784
        - 753
        - 824
        - 1.00
        - 0.96
        - 1.05
      * - 600000 x 20
        - 1
        - 15.70
        - 12.15
        - 12.13
        - 11.04
        - 0.77
        - 0.77
        - 0.70
      * - 400000 x 32
        - 1
        - 19.58
        - 15.62
        - 15.60
        - 14.92
        - 0.80
        - 0.80
        - 0.76
      * - 300000 x 48
        - 1
        - 26.77
        - 22.10
        - 22.08
        - 22.08
        - 0.83
        - 0.82
        - 0.82
      * - 200000 x 64
        - 1
        - 27.65
        - 23.57
        - 23.65
        - 24.41
        - 0.85
        - 0.86
        - 0.88

   The fused packing was not adopted either: per the hand-over note it
   regresses C order (in the same file, for example ``600000 x 20`` C order
   with a row subset at one thread: 1.34 of the baseline fused against 0.90
   committed).

:Disagreement: Not known: only measured on the Mac.
:Unmeasured: Any x86 timing. The user's decision was to keep packing and
             leave in-tile centering out until there are x86 timings.

Other sandwich records
^^^^^^^^^^^^^^^^^^^^^^

* Scratch panels are plain ``Vec``\ s: the vector loads need no alignment,
  and a paired measurement showed 64-byte aligned buffers to make no
  difference (module doc of ``kernels/dense.rs``; the machine is not
  recorded there; the sparse port measured the same on the Mac, within noise
  and 2.34 -> 1.64 ms faster with a plain ``Vec`` on a wide ``csr x dense``
  shape at 12 threads).
* The dense packing still indexes with bounds checks after the up-front
  validation of the selections: dropping them measured nothing, except 8% on
  the row gather of the sandwich for a row subset of a C-ordered matrix, at 1
  and 12 threads on the Mac (two extra instructions in an 8-instruction loop
  of cache-missing loads; module doc of ``kernels/mod.rs`` and the hand-over
  note).

The dense products
------------------

.. _h-parallel-min-work:

One thread for small products: ``PARALLEL_MIN_WORK``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``PARALLEL_MIN_WORK``; used in ``Product::new``.
:Decides: Whether a matrix-vector product (or the sums of squares) uses all
          threads or one.
:Rule: Products of more than 1 000 000 entries (``n_rows * n_cols`` of the
       selection) run in parallel; below, waking the threads costs more than
       the product.
:Measurements: From the source comment, calls 0.3 ms apart, medians, one
               thread against all:

   * Mac, 12 threads: 500 000 entries took 60-150 us against 110-160 us in
     parallel, a million 120-160 us against 110-180 us, two million 270-470
     us against 190-260 us.
   * Xeon, 16 threads, C6 on: break-even at the same size. 170 us against
     270-960 us for 500 000 entries, 310 against 160-320 for a million, 630
     against 350 for two million. With C6 disabled parallel wins from 500 000
     on.

   The raw runs (us; the last column is what the current rule does):

   .. list-table::
      :header-rows: 1

      * - product
        - order
        - entries
        - Mac: 1 thread
        - Mac: 12 threads
        - Xeon: 1 thread
        - Xeon: 16 threads
        - Xeon (8-thread run): 1 thread
        - Xeon: 8 threads
        - parallel now
      * - matvec
        - F
        - 20,000
        - 9.1/3.3
        - 67.5/19.7
        - 4.2/4.0
        - 292.4/30.9
        - 4.2/4.0
        - 274.8/28.8
        - no
      * - matvec
        - F
        - 50,000
        - 11.8/7.2
        - 99.2/40.5
        - 7.6/6.8
        - 292.0/47.8
        - 8.2/7.4
        - 358.2/41.6
        - no
      * - matvec
        - F
        - 100,000
        - 12.2/10.8
        - 83.8/46.6
        - 14.9/12.7
        - 633.3/70.6
        - 15.8/14.1
        - 584.8/55.5
        - no
      * - matvec
        - F
        - 200,000
        - 25.9/21.8
        - 108.2/58.5
        - 37.1/32.4
        - 685.4/104.1
        - 32.0/28.6
        - 692.3/77.5
        - no
      * - matvec
        - F
        - 500,000
        - 60.3/53.0
        - 108.1/44.8
        - 164.1/143.0
        - 983.9/337.2
        - 151.5/141.8
        - 316.5/42.8
        - no
      * - matvec
        - F
        - 1,000,000
        - 123.3/108.8
        - 113.0/72.2
        - 337.3/293.7
        - 329.6/76.4
        - 306.7/280.1
        - 347.6/64.9
        - no
      * - matvec
        - F
        - 2,000,000
        - 308.9/257.4
        - 260.5/164.6
        - 608.4/557.5
        - 368.0/109.9
        - 610.3/556.5
        - 347.9/100.0
        - yes
      * - matvec
        - C
        - 20,000
        - 4.8/3.0
        - 116.5/47.6
        - 5.7/5.5
        - 275.8/38.8
        - 5.7/5.5
        - 293.7/25.4
        - no
      * - matvec
        - C
        - 50,000
        - 16.0/8.0
        - 141.6/50.0
        - 13.6/12.1
        - 258.8/40.6
        - 13.2/12.1
        - 30.9/22.7
        - no
      * - matvec
        - C
        - 100,000
        - 44.8/16.2
        - 123.2/66.4
        - 27.2/22.8
        - 286.2/47.6
        - 26.1/23.2
        - 316.0/32.5
        - no
      * - matvec
        - C
        - 200,000
        - 53.7/28.4
        - 139.2/56.2
        - 54.9/49.5
        - 329.6/56.9
        - 53.6/45.1
        - 318.5/38.3
        - no
      * - matvec
        - C
        - 500,000
        - 159.4/71.0
        - 157.2/72.1
        - 145.4/138.4
        - 255.9/63.7
        - 142.0/133.6
        - 280.6/45.9
        - no
      * - matvec
        - C
        - 1,000,000
        - 306.0/141.1
        - 181.0/92.2
        - 305.8/296.0
        - 338.0/83.4
        - 308.3/293.8
        - 306.9/68.9
        - no
      * - matvec
        - C
        - 2,000,000
        - 472.4/281.8
        - 231.1/127.7
        - 637.3/612.0
        - 386.4/137.7
        - 639.5/592.0
        - 412.8/123.1
        - yes
      * - transpose_matvec
        - F
        - 20,000
        - 6.9/2.7
        - 35.6/9.5
        - 3.1/3.0
        - 302.9/19.3
        - 2.9/2.7
        - 314.3/17.0
        - no
      * - transpose_matvec
        - F
        - 50,000
        - 16.0/6.2
        - 65.2/15.8
        - 7.5/7.1
        - 27.4/16.9
        - 6.9/6.5
        - 316.1/20.8
        - no
      * - transpose_matvec
        - F
        - 100,000
        - 22.8/12.3
        - 79.5/29.8
        - 14.5/13.0
        - 264.7/29.5
        - 12.5/11.6
        - 313.2/31.6
        - no
      * - transpose_matvec
        - F
        - 200,000
        - 62.2/24.3
        - 88.7/34.5
        - 31.9/29.6
        - 332.7/40.5
        - 30.7/28.8
        - 303.9/29.2
        - no
      * - transpose_matvec
        - F
        - 500,000
        - 153.5/59.8
        - 140.8/74.4
        - 139.8/130.4
        - 405.2/62.6
        - 174.1/136.3
        - 386.4/36.6
        - no
      * - transpose_matvec
        - F
        - 1,000,000
        - 159.0/121.3
        - 162.6/65.3
        - 284.3/259.2
        - 324.9/70.4
        - 274.4/262.1
        - 224.7/69.8
        - no
      * - transpose_matvec
        - F
        - 2,000,000
        - 269.2/244.4
        - 190.2/118.6
        - 566.4/530.1
        - 371.7/111.3
        - 680.2/516.7
        - 634.2/177.4
        - yes
      * - transpose_matvec
        - C
        - 20,000
        - 3.5/2.8
        - 109.0/38.2
        - 9.1/8.8
        - 274.3/37.2
        - 6.2/5.0
        - 316.5/22.9
        - no
      * - transpose_matvec
        - C
        - 50,000
        - 12.1/7.9
        - 115.9/49.0
        - 12.2/10.4
        - 274.9/45.1
        - 12.1/10.3
        - 320.3/26.8
        - no
      * - transpose_matvec
        - C
        - 100,000
        - 15.8/13.2
        - 101.6/57.2
        - 24.1/20.3
        - 199.7/40.5
        - 23.6/20.2
        - 322.4/32.2
        - no
      * - transpose_matvec
        - C
        - 200,000
        - 27.3/24.4
        - 90.2/41.0
        - 50.3/43.4
        - 221.7/51.4
        - 48.7/42.1
        - 374.7/39.4
        - no
      * - transpose_matvec
        - C
        - 500,000
        - 87.5/72.0
        - 126.8/63.0
        - 148.7/136.4
        - 328.5/64.9
        - 146.2/135.2
        - 383.9/49.9
        - no
      * - transpose_matvec
        - C
        - 1,000,000
        - 141.4/121.2
        - 145.6/88.5
        - 306.8/288.6
        - 333.1/84.7
        - 311.0/287.6
        - 522.9/67.1
        - no
      * - transpose_matvec
        - C
        - 2,000,000
        - 281.5/246.0
        - 207.2/145.3
        - 636.1/588.7
        - 460.7/122.7
        - 621.9/578.5
        - 943.5/154.0
        - yes

   The C6 tables under :ref:`h-parallel-min-terms` show the same effect for
   ``matvec`` on ``n x 10``.

:Disagreement: Little: both machines break even near a million entries with
               C6 on. With C6 off the Xeon would prefer about half that.
:Unmeasured: Row or column subsets, ``float32``, other x86 machines.

.. _h-block-axis:

The block axis of a product: ``BlockAxis::new``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``BlockAxis::new``.
:Decides: Whether a product is cut into blocks of lanes or of entries, and so
          how the threads share it (:doc:`products`).
:Rule: Along one axis the blocks own disjoint parts of the result (entries
       when lanes are added up, lanes when each is reduced to a dot product);
       along the other every worker accumulates into a copy of the whole
       result. The owning axis is used unless the other has far more blocks
       to offer:

       * one thread: entries whenever a lane has at least ``ENTRY_BLOCK``
         entries (keeps the block of the shared vector in L1), lanes
         otherwise;
       * ``AcrossLanes``: entries from two blocks of entries on, unless there
         are more than 32 times as many groups of four lanes
         (``entry_blocks >= 2 && 32 * entry_blocks >= lane_groups``);
       * ``AlongLanes``: lanes, unless there are more than twice as many
         blocks of entries as groups of lanes (``entry_blocks > 2 *
         lane_groups``).
:Measurements: From the source comment (in parallel; the shapes are rows x
               columns, Fortran order, so ``matvec`` adds lanes up and
               ``transpose_matvec`` takes dots):

   * Adding lanes up costs, along the lanes, a copy of a result as long as a
     lane per worker and three passes over it per block. Blocks of entries
     against blocks of lanes: 2.5-6.8x faster on ``45000 x 12`` to
     ``50000 x 100`` on the Xeon with 16 threads (where the blocks of lanes
     were slower than one thread) and 1.4-2.7x on the Mac with 12. From
     ``10000 x 500`` (3 blocks of entries, 125 groups) on, the lanes were up
     to 2x ahead on the Xeon.
   * Reducing lanes in blocks of entries only costs a copy with an entry per
     lane: the entries were 1.5-2.8x faster on 10 to 16 lanes of 40 000 to
     200 000 entries, the lanes 1.2-3.5x on 48 to 400 lanes of 8000 to 100 000.
   * Very long lanes are where the machines disagree: ``1000000 x 40``, the
     entries 1.5x ahead on the Xeon, the lanes 1.2x on the Mac.
   * Hand-over note: checked against both forced axes on 23 shapes x 2
     products, the rule was within about 15% of the better axis on the Mac
     (12 threads) and the Xeon (8 and 16), apart from noise where the rule's
     pick is the better axis anyway. At 12 threads on the Mac, only
     ``transpose_matvec`` and the sums of squares on ``100000 x 100`` changed
     axis among the 182 benchmark cases when the rule was introduced.

   The rule checked on the Xeon (``axis-rule-check-x86.txt``, us; "rule /
   best" is the rule's time over the better forced axis):

   .. list-table:: Xeon, 16 threads
      :header-rows: 1

      * - product
        - shape
        - current rule (us)
        - entries forced (us)
        - lanes forced (us)
        - rule / best
      * - matvec
        - 45000x12
        - 28.6
        - 28.4
        - 169.4
        - 1.01
      * - transpose_matvec
        - 45000x12
        - 32.2
        - 32.8
        - 49.2
        - 0.98
      * - matvec
        - 60000x10
        - 24.9
        - 25.4
        - 201.2
        - 0.98
      * - transpose_matvec
        - 60000x10
        - 35.2
        - 31.1
        - 55.5
        - 1.13
      * - matvec
        - 60000x30
        - 69.2
        - 66.8
        - 271.5
        - 1.04
      * - transpose_matvec
        - 60000x30
        - 88.0
        - 68.9
        - 100.8
        - 1.28
      * - matvec
        - 40000x16
        - 35.4
        - 36.1
        - 160.2
        - 0.98
      * - transpose_matvec
        - 40000x16
        - 37.5
        - 37.0
        - 48.3
        - 1.01
      * - matvec
        - 40000x32
        - 65.2
        - 67.0
        - 187.7
        - 0.97
      * - transpose_matvec
        - 40000x32
        - 68.9
        - 66.0
        - 71.8
        - 1.04
      * - matvec
        - 40000x48
        - 93.1
        - 100.4
        - 288.0
        - 0.93
      * - transpose_matvec
        - 40000x48
        - 85.0
        - 97.5
        - 81.7
        - 1.04
      * - matvec
        - 100000x32
        - 141.5
        - 133.1
        - 676.5
        - 1.06
      * - transpose_matvec
        - 100000x32
        - 145.7
        - 135.5
        - 162.5
        - 1.08
      * - matvec
        - 100000x64
        - 316.4
        - 319.8
        - 744.3
        - 0.99
      * - transpose_matvec
        - 100000x64
        - 268.3
        - 292.6
        - 267.1
        - 1.00
      * - matvec
        - 30000x100
        - 217.4
        - 159.0
        - 380.6
        - 1.37
      * - transpose_matvec
        - 30000x100
        - 117.6
        - 142.9
        - 119.0
        - 0.99
      * - matvec
        - 50000x100
        - 267.3
        - 272.0
        - 1413.2
        - 0.98
      * - transpose_matvec
        - 50000x100
        - 256.8
        - 250.3
        - 261.7
        - 1.03
      * - matvec
        - 100000x100
        - 495.5
        - 489.1
        - 1291.7
        - 1.01
      * - transpose_matvec
        - 100000x100
        - 519.9
        - 500.4
        - 615.3
        - 1.04
      * - matvec
        - 12000x100
        - 104.2
        - 104.7
        - 226.4
        - 1.00
      * - transpose_matvec
        - 12000x100
        - 46.2
        - 98.7
        - 47.0
        - 0.98
      * - matvec
        - 16000x100
        - 108.9
        - 104.1
        - 285.1
        - 1.05
      * - transpose_matvec
        - 16000x100
        - 62.8
        - 110.9
        - 58.1
        - 1.08
      * - matvec
        - 20000x200
        - 278.9
        - 273.8
        - 414.8
        - 1.02
      * - transpose_matvec
        - 20000x200
        - 147.0
        - 239.3
        - 148.7
        - 0.99
      * - matvec
        - 12000x400
        - 444.8
        - 503.8
        - 480.2
        - 0.93
      * - transpose_matvec
        - 12000x400
        - 197.5
        - 463.1
        - 191.5
        - 1.03
      * - matvec
        - 16000x400
        - 524.3
        - 520.6
        - 486.8
        - 1.08
      * - transpose_matvec
        - 16000x400
        - 263.4
        - 544.3
        - 296.5
        - 0.89
      * - matvec
        - 10000x500
        - 388.0
        - 794.9
        - 374.0
        - 1.04
      * - transpose_matvec
        - 10000x500
        - 168.2
        - 547.5
        - 190.6
        - 0.88
      * - matvec
        - 5000x1000
        - 374.6
        - 1186.5
        - 323.3
        - 1.16
      * - transpose_matvec
        - 5000x1000
        - 176.9
        - 1250.3
        - 171.4
        - 1.03
      * - matvec
        - 2000x2000
        - 224.3
        - 1542.7
        - 221.0
        - 1.01
      * - transpose_matvec
        - 2000x2000
        - 140.1
        - 1705.8
        - 143.9
        - 0.97
      * - matvec
        - 200000x10
        - 83.2
        - 81.3
        - 1231.5
        - 1.02
      * - transpose_matvec
        - 200000x10
        - 97.4
        - 95.6
        - 225.2
        - 1.02
      * - matvec
        - 1000000x10
        - 475.1
        - 480.4
        - 7053.9
        - 0.99
      * - transpose_matvec
        - 1000000x10
        - 523.1
        - 470.7
        - 2316.0
        - 1.11
      * - matvec
        - 1000000x40
        - 3541.5
        - 3335.0
        - 13435.1
        - 1.06
      * - transpose_matvec
        - 1000000x40
        - 2941.3
        - 2948.2
        - 4434.7
        - 1.00
      * - matvec
        - 400000x100
        - 2915.2
        - 2951.6
        - 7845.4
        - 0.99
      * - transpose_matvec
        - 400000x100
        - 3346.7
        - 3076.9
        - 3757.1
        - 1.09

   .. list-table:: Xeon, 8 threads
      :header-rows: 1

      * - product
        - shape
        - current rule (us)
        - entries forced (us)
        - lanes forced (us)
        - rule / best
      * - matvec
        - 45000x12
        - 24.6
        - 24.7
        - 123.8
        - 1.00
      * - transpose_matvec
        - 45000x12
        - 27.1
        - 28.2
        - 41.6
        - 0.96
      * - matvec
        - 60000x10
        - 26.2
        - 29.8
        - 184.1
        - 0.88
      * - transpose_matvec
        - 60000x10
        - 34.0
        - 32.8
        - 51.3
        - 1.04
      * - matvec
        - 60000x30
        - 74.8
        - 75.7
        - 351.2
        - 0.99
      * - transpose_matvec
        - 60000x30
        - 67.0
        - 71.3
        - 69.2
        - 0.97
      * - matvec
        - 40000x16
        - 30.0
        - 30.8
        - 123.5
        - 0.97
      * - transpose_matvec
        - 40000x16
        - 31.9
        - 29.1
        - 38.2
        - 1.10
      * - matvec
        - 40000x32
        - 60.2
        - 62.3
        - 151.1
        - 0.97
      * - transpose_matvec
        - 40000x32
        - 42.8
        - 63.5
        - 43.7
        - 0.98
      * - matvec
        - 40000x48
        - 99.0
        - 92.5
        - 336.0
        - 1.07
      * - transpose_matvec
        - 40000x48
        - 83.9
        - 105.6
        - 81.1
        - 1.03
      * - matvec
        - 100000x32
        - 149.0
        - 114.0
        - 679.0
        - 1.31
      * - transpose_matvec
        - 100000x32
        - 226.6
        - 228.6
        - 254.0
        - 0.99
      * - matvec
        - 100000x64
        - 311.2
        - 328.7
        - 584.3
        - 0.95
      * - transpose_matvec
        - 100000x64
        - 272.9
        - 544.0
        - 383.8
        - 0.71
      * - matvec
        - 30000x100
        - 185.4
        - 116.4
        - 283.9
        - 1.59
      * - transpose_matvec
        - 30000x100
        - 110.0
        - 119.1
        - 125.3
        - 0.92
      * - matvec
        - 50000x100
        - 288.1
        - 253.2
        - 726.7
        - 1.14
      * - transpose_matvec
        - 50000x100
        - 245.2
        - 446.6
        - 189.3
        - 1.30
      * - matvec
        - 100000x100
        - 497.2
        - 532.7
        - 1169.8
        - 0.93
      * - transpose_matvec
        - 100000x100
        - 613.1
        - 727.0
        - 544.5
        - 1.13
      * - matvec
        - 12000x100
        - 95.8
        - 102.1
        - 118.0
        - 0.94
      * - transpose_matvec
        - 12000x100
        - 41.2
        - 88.2
        - 44.0
        - 0.94
      * - matvec
        - 16000x100
        - 101.7
        - 103.4
        - 213.4
        - 0.98
      * - transpose_matvec
        - 16000x100
        - 60.2
        - 98.2
        - 59.6
        - 1.01
      * - matvec
        - 20000x200
        - 246.8
        - 270.9
        - 339.8
        - 0.91
      * - transpose_matvec
        - 20000x200
        - 174.1
        - 222.7
        - 166.0
        - 1.05
      * - matvec
        - 12000x400
        - 350.9
        - 552.2
        - 478.7
        - 0.73
      * - transpose_matvec
        - 12000x400
        - 225.7
        - 419.6
        - 201.8
        - 1.12
      * - matvec
        - 16000x400
        - 513.1
        - 506.4
        - 514.1
        - 1.01
      * - transpose_matvec
        - 16000x400
        - 314.6
        - 454.8
        - 262.8
        - 1.20
      * - matvec
        - 10000x500
        - 284.2
        - 674.8
        - 458.5
        - 0.62
      * - transpose_matvec
        - 10000x500
        - 197.2
        - 541.3
        - 188.1
        - 1.05
      * - matvec
        - 5000x1000
        - 277.7
        - 1258.8
        - 457.3
        - 0.61
      * - transpose_matvec
        - 5000x1000
        - 253.3
        - 1119.0
        - 222.0
        - 1.14
      * - matvec
        - 2000x2000
        - 378.8
        - 1138.4
        - 286.3
        - 1.32
      * - transpose_matvec
        - 2000x2000
        - 157.6
        - 1008.3
        - 159.9
        - 0.99
      * - matvec
        - 200000x10
        - 90.1
        - 92.3
        - 650.0
        - 0.98
      * - transpose_matvec
        - 200000x10
        - 120.9
        - 125.7
        - 223.4
        - 0.96
      * - matvec
        - 1000000x10
        - 595.0
        - 511.1
        - 4433.7
        - 1.16
      * - transpose_matvec
        - 1000000x10
        - 799.4
        - 932.1
        - 1503.7
        - 0.86
      * - matvec
        - 1000000x40
        - 2996.2
        - 3061.8
        - 10834.3
        - 0.98
      * - transpose_matvec
        - 1000000x40
        - 3273.6
        - 3265.2
        - 4828.6
        - 1.00
      * - matvec
        - 400000x100
        - 3148.4
        - 3279.0
        - 6700.7
        - 0.96
      * - transpose_matvec
        - 400000x100
        - 3298.3
        - 3234.2
        - 4047.0
        - 1.02

   The measurement that motivated the rule (``axis-x86.txt``, Xeon, us). The
   "old rule" column is the previous rule, ``n_entries >= threads *
   ENTRY_BLOCK``, which ignored which axis owns the result:

   .. list-table:: Xeon, 16 threads (median/min, us)
      :header-rows: 1

      * - product
        - shape
        - old rule picked
        - 1 thread
        - entries forced
        - lanes forced
      * - matvec
        - 20000x10
        - lanes
        - 40.8/38.1
        - 34.2/22.3
        - 98.3/81.8
      * - transpose_matvec
        - 20000x10
        - lanes
        - 30.6/29.1
        - 33.7/22.7
        - 34.7/20.8
      * - matvec
        - 45000x12
        - lanes
        - 182.7/160.9
        - 39.4/28.3
        - 709.2/167.5
      * - transpose_matvec
        - 45000x12
        - lanes
        - 149.9/145.0
        - 42.6/29.3
        - 63.1/44.9
      * - matvec
        - 60000x10
        - lanes
        - 208.5/184.2
        - 33.8/28.0
        - 347.8/189.3
      * - transpose_matvec
        - 60000x10
        - lanes
        - 174.0/168.2
        - 38.7/30.1
        - 70.3/56.0
      * - matvec
        - 60000x30
        - lanes
        - 618.7/536.0
        - 83.3/72.0
        - 709.5/387.1
      * - transpose_matvec
        - 60000x30
        - lanes
        - 486.2/471.0
        - 83.7/75.1
        - 135.6/89.7
      * - matvec
        - 30000x100
        - lanes
        - 970.7/939.9
        - 539.5/169.2
        - 953.6/417.1
      * - transpose_matvec
        - 30000x100
        - lanes
        - 807.8/769.9
        - 536.7/171.5
        - 147.1/127.0
      * - matvec
        - 50000x100
        - lanes
        - 1729.3/1433.2
        - 418.0/252.4
        - 2150.5/1342.5
      * - transpose_matvec
        - 50000x100
        - lanes
        - 1487.1/1308.3
        - 314.1/251.5
        - 327.4/248.2
      * - matvec
        - 20000x200
        - lanes
        - 1388.7/1120.8
        - 814.2/258.8
        - 515.2/378.0
      * - transpose_matvec
        - 20000x200
        - lanes
        - 1265.0/1039.9
        - 905.9/271.3
        - 163.2/143.2
      * - matvec
        - 10000x500
        - lanes
        - 1414.6/1384.9
        - 1035.0/768.1
        - 811.9/377.4
      * - transpose_matvec
        - 10000x500
        - lanes
        - 1327.1/1302.6
        - 900.8/549.2
        - 184.8/164.3
      * - matvec
        - 5000x1000
        - lanes
        - 1554.8/1534.0
        - 1472.3/1268.6
        - 360.7/315.8
      * - transpose_matvec
        - 5000x1000
        - lanes
        - 1542.4/1502.5
        - 1416.5/1322.8
        - 186.9/167.2
      * - matvec
        - 2000x2000
        - lanes
        - 1211.0/1138.2
        - 1205.1/1145.2
        - 228.2/208.2
      * - transpose_matvec
        - 2000x2000
        - lanes
        - 1136.0/1126.4
        - 1134.0/1129.7
        - 146.8/134.2
      * - matvec
        - 100000x10
        - entries
        - 335.3/303.4
        - 54.3/44.9
        - 788.1/338.4
      * - transpose_matvec
        - 100000x10
        - entries
        - 293.4/282.4
        - 57.4/44.8
        - 144.2/113.2
      * - matvec
        - 200000x10
        - entries
        - 682.9/606.9
        - 87.7/80.9
        - 1530.5/687.1
      * - transpose_matvec
        - 200000x10
        - entries
        - 584.1/565.2
        - 95.8/83.1
        - 521.4/230.3

   .. list-table:: Xeon, 8 threads (median/min, us)
      :header-rows: 1

      * - product
        - shape
        - old rule picked
        - 1 thread
        - entries forced
        - lanes forced
      * - matvec
        - 20000x10
        - lanes
        - 37.7/36.2
        - 22.2/16.2
        - 79.3/64.2
      * - transpose_matvec
        - 20000x10
        - lanes
        - 33.6/31.9
        - 19.0/15.0
        - 23.3/15.7
      * - matvec
        - 45000x12
        - entries
        - 161.4/155.7
        - 29.0/24.1
        - 474.6/136.2
      * - transpose_matvec
        - 45000x12
        - entries
        - 152.2/144.1
        - 36.0/23.8
        - 56.7/41.0
      * - matvec
        - 60000x10
        - entries
        - 208.0/181.9
        - 29.3/24.9
        - 268.4/184.2
      * - transpose_matvec
        - 60000x10
        - entries
        - 173.4/167.9
        - 31.8/24.9
        - 68.1/54.8
      * - matvec
        - 60000x30
        - entries
        - 592.5/552.5
        - 76.1/65.4
        - 257.0/227.6
      * - transpose_matvec
        - 60000x30
        - entries
        - 487.0/471.9
        - 145.6/85.5
        - 79.0/69.6
      * - matvec
        - 30000x100
        - lanes
        - 961.2/862.2
        - 136.7/112.2
        - 1150.8/392.5
      * - transpose_matvec
        - 30000x100
        - lanes
        - 789.4/771.9
        - 146.2/115.7
        - 275.4/121.9
      * - matvec
        - 50000x100
        - entries
        - 1607.1/1473.2
        - 493.3/259.6
        - 1181.8/502.2
      * - transpose_matvec
        - 50000x100
        - entries
        - 1505.4/1315.0
        - 972.4/438.5
        - 249.4/202.2
      * - matvec
        - 20000x200
        - lanes
        - 1203.1/1121.2
        - 407.0/242.1
        - 895.8/333.6
      * - transpose_matvec
        - 20000x200
        - lanes
        - 1057.6/1040.8
        - 810.4/234.7
        - 519.9/171.7
      * - matvec
        - 10000x500
        - lanes
        - 1586.4/1391.6
        - 967.5/619.7
        - 746.3/285.3
      * - transpose_matvec
        - 10000x500
        - lanes
        - 1323.3/1305.8
        - 859.0/539.1
        - 200.6/169.0
      * - matvec
        - 5000x1000
        - lanes
        - 1583.6/1564.9
        - 1474.9/1299.3
        - 762.9/282.8
      * - transpose_matvec
        - 5000x1000
        - lanes
        - 1509.7/1357.8
        - 1256.8/1084.4
        - 199.5/169.2
      * - matvec
        - 2000x2000
        - lanes
        - 1202.9/1120.9
        - 1224.8/1202.5
        - 358.2/201.4
      * - transpose_matvec
        - 2000x2000
        - lanes
        - 1043.3/1022.9
        - 1017.5/1008.8
        - 176.6/145.6
      * - matvec
        - 100000x10
        - entries
        - 333.5/301.3
        - 53.3/45.9
        - 391.0/312.2
      * - transpose_matvec
        - 100000x10
        - entries
        - 292.5/282.1
        - 78.2/56.2
        - 315.3/110.3
      * - matvec
        - 200000x10
        - entries
        - 676.6/606.2
        - 85.5/76.5
        - 1349.1/632.4
      * - transpose_matvec
        - 200000x10
        - entries
        - 581.3/563.5
        - 98.4/80.0
        - 519.2/238.0

:Disagreement: Very long lanes (``1000000 x 40``) as above. The Mac's raw
               files for the axis runs are not among the records.
:Unmeasured: On one thread the entries axis is used whenever a lane has 4096
             entries, also when a million lanes are summed per entry (C order
             with more than 4096 columns): unmeasured, including its
             ``float32`` accuracy (see :ref:`h-two-level`). Tall
             ``transpose_matvec`` with many lanes (``1M x 100``) was not
             measured for the second half of the rule.

.. _h-entry-lane-block:

Block lengths: ``ENTRY_BLOCK``, ``LANE_BLOCK`` and the lane step
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``ENTRY_BLOCK``, ``LANE_BLOCK``,
        ``Product::new``.
:Decides: ``ENTRY_BLOCK`` = 4096 entries per block when a product is cut
          along the entries: short enough for the block of the shared vector
          to stay in L1, long enough for few lane switches. ``LANE_BLOCK`` =
          1024 is the most lanes per block when it is cut along the lanes;
          the step is ``n_lanes.div_ceil(4 * threads)`` (about four blocks
          per thread; ``n_lanes`` on one thread), rounded up to a multiple of
          four and clamped to ``4..=LANE_BLOCK``.
:Measurements: Hand-over note, Mac: ``ENTRY_BLOCK`` = 4096 is not the best
               length for Fortran-ordered products with about 100 columns at
               one thread (16384-65536 were 25-30% faster), but it is
               entangled with the choice of block axis. ``LANE_BLOCK`` is
               flat from 64 to 4096.
:Unmeasured: ``ENTRY_BLOCK`` on the Xeon; the four-blocks-per-thread factor.
             Because entry blocks are 4096 long, a product with only 2-3 of
             them uses only 2-3 workers.

.. _h-two-level:

The two-level sum
^^^^^^^^^^^^^^^^^

:Where: ``kernels/dense.rs``, ``Product::run`` (the ``local`` buffer).
:Decides: When lanes are added up in blocks of lanes (``AcrossLanes`` along
          ``Lanes``), each block is summed into a buffer of its own first,
          which is then added to the worker's result.
:Measurements: From the source comment at ``32d85d5``: adding lane after
               lane straight into ``out`` puts a million terms into one
               ``float32`` accumulator per entry, with a measured relative
               error of 2e-4 (a million rows of positive data in C order;
               2e-3 for four million), where the two levels give 5e-7.
               Since ``c1d5cf7`` the comment gives the numbers of its test
               (``float32_sum_across_many_lanes_is_accurate``, a million
               rows of three columns): 1.5e-4 straight into ``out``, below
               1e-6 in two levels; the test asserts below 1e-5. (Accuracy,
               not speed: the machine does not matter.)
:Unmeasured: Speed cost of the buffer (it was introduced for accuracy only);
             the one-thread case that sums all lanes per entry block directly
             (:ref:`h-block-axis`).

.. _h-no-center:

The compile-time no-center path: ``impl Center for ()``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, ``impl Center<F> for ()``; ``kernels/dense.rs``,
        ``LaneCenters::Uncentered``.
:Decides: Whether an uncentered product of row lanes subtracts nothing at
          compile time or a zero at run time.
:Measurements (new): Mac, against a scalar zero center (bit-identical
                     results): at one thread, a C-ordered
                     ``transpose_matvec`` with a column subset was 13%
                     slower with the zero on 1000000 x 10 and 7-9% on
                     100000 x 100, ``matvec`` with a column subset 4-6%;
                     sandwiches that pack uncentered columns were level
                     (0.98-1.01). At 12 threads all within noise. The cost
                     is a subtraction per entry in the scalar indexed
                     kernels that a subset uses.
:Unmeasured: Column lanes without a center still subtract a zero
             (``LaneCenters::PerLane(None)``); the effect there is not
             measured.

Shared helpers
--------------

.. _h-selection:

``Selection::unordered``'s length rule
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, ``Selection::unordered`` (``Selection::new``
        before ``bb90984``).
:Decides: Whether an index array over a summed axis is treated as "all
          entries".
:Rule: ``None`` is all entries, and so is an index array as long as the
       axis, judged by its length alone, as in the Cython original. Treating
       it as all lets the kernels read whole lanes in place.
:Measurements: None: this is inherited semantics, not a tuned value.
:Note: It assumes the indices are unique. ``DenseMatrix`` says so in a
       comment ("We assume that rows are unique"), and the Python layer passes
       ``None`` for all entries anyway. A full-length array with repeats would
       be read as every entry once.

.. _h-validation:

Where indices are checked, and ``VALIDATE_CHUNK``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, module doc, ``check_indices``,
        ``VALIDATE_CHUNK`` = 1024.
:Rule: Up front with one vectorised pass where each index stands for a row
       or column of work; in L1-sized chunks of ``VALIDATE_CHUNK`` entries
       where a kernel does only a few operations per entry; in the loop where
       the index is part of the data the loop streams (categories).
:Measurements: From the module doc and the notes:

   * a separate validation pass over the whole index array cost 20% of the
     memory traffic for kernels with a few operations per entry (Mac, 12
     threads, bandwidth-bound ``cat x dense``/``cat x cat`` of the split
     kernels, which are not on this branch; a check per load cost up to 1.5x
     at one thread there);
   * dropping the bounds checks that the dense kernels keep after the up-front
     pass: see "Other sandwich records" above (8% in one case, nothing
     elsewhere, Mac);
   * validating chunks of categories up front instead of the in-loop check
     measured up to 2x slower (``category_column``'s doc; the categorical
     port was measured on the Mac).
:Unmeasured: ``VALIDATE_CHUNK`` itself; on this branch it is only the chunk
             length of the categorical ``matvec``, which does not validate in
             chunks.

.. _h-partial-sums:

``partial_sums`` and ``REDUCE_BLOCK``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, ``partial_sums``, ``try_partial_sums``,
        ``REDUCE_BLOCK`` = 4096.
:Decides: How per-thread results are combined: a static split, private
          copies, and an in-order sum, parallel over chunks of
          ``REDUCE_BLOCK`` entries.
:Measurements: The module doc says this costs nothing against rayon's
               ``fold``/``reduce`` and is deterministic by construction. The
               categorical port's comparison (Mac, 12 threads, 1M rows,
               ``float64``, best of 7 x 20, load about 6, us, 1k / 100k
               columns of output):

   .. list-table::
      :header-rows: 1

      * - strategy
        - 1k columns
        - 100k columns
      * - collect the per-thread copies, block-parallel in-order sum (the one used)
        - 113-190
        - 584-630
      * - ``fold`` over fixed 16k-row chunks
        - 87-193
        - 1310-1770
      * - ``fold`` with one chunk per thread (``with_min_len``)
        - 176-186
        - 498-620
      * - ``map`` + ``reduce_with``
        - 123-139
        - 564-735
      * - collect + serial in-order sum
        - 131-142
        - 738-742

   Determinism over 300 runs: at 7 / 5 / 3 threads the fixed-chunk ``fold``
   differed bitwise from the first run in 295 / 258 / 284 runs (1k columns)
   and 282 / 218 / 299 (100k); every other strategy in none. The sparse port
   found rayon ``fold``/``reduce_with`` in ``csr x dense`` not reproducible
   (9e-15 relative in ``float64``, 4e-6 in ``float32``) and 1.86x (200k x
   1000) to 5.3x (40k x 10k) slower at 12 threads on the Mac.
:Unmeasured: ``REDUCE_BLOCK`` itself.

.. _h-row-partials:

``row_partials`` and ``PARALLEL_MIN_ROWS``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, ``row_partials``, ``PARALLEL_MIN_ROWS`` =
        16384 (``1 << 14``).
:Rule: One thread, directly on ``out``, below ``PARALLEL_MIN_ROWS`` rows,
       with a one-thread pool, or when ``out`` has more entries than there are
       rows: zeroing and summing a copy of ``out`` per thread would then cost
       more than the rows themselves.
:Measurements: The last condition measured 30x on a 1e5 x 1e3 categorical
               cross product over 1e6 rows (source comment). That kernel is
               ``cat x cat`` of the split family, ported on another branch:
               1.2-1.75 s with the C++ against 50-53 ms at 12 threads on the
               Mac (sparse-split notes).
:Unmeasured: ``PARALLEL_MIN_ROWS`` itself (it matches the ``with_min_len`` of
             the categorical ``matvec``).

.. _h-mirror:

``mirror_lower_triangle``'s ``LEAF``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/mod.rs``, ``mirror_lower_triangle``, ``LEAF`` = 64.
:Measurements: The recursive quadrant mirror replaced a raw-pointer
               row-parallel one and was faster on large results (sparse
               sandwich 40k x 10k: 60.8 -> 39.2 ms, 200k x 1000: 11.7 -> 10.7
               ms, 12 threads, Mac; the old version wrote the upper triangle
               one element per row with a stride). ``LEAF`` itself is
               unmeasured.

The categorical kernels
-----------------------

.. _h-may-skip:

The ``MAY_SKIP`` specialisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:Where: ``kernels/categorical.rs`` (module doc), ``category_column`` in
        ``kernels/mod.rs``.
:Rule: Separate instantiations for matrices whose rows always have a column
       (no check at all) and for those that may skip a row.
:Measurements: From the module doc, paired runs, outputs identical: one
               kernel that always checks was, on the plain cases at one
               thread with 1000 columns, 1.34x slower for the transpose
               matvec over all rows, 1.27x for the sandwich, 1.1x with a
               column or row subset, and 1.1x for the sandwich at 12 threads;
               the ``drop_first`` cases were unchanged. The categorical
               session's earlier form of the same comparison (a runtime drop
               check instead of a const generic, 1 thread): 342 -> 442 us
               (+28%) with 1k columns, 915 -> 906 us (noise) with 100k
               columns; the fast path is L1-bound on small cardinalities and
               the branch costs there. All on the Mac.
:Unmeasured: The Xeon.

.. _h-cat-loops:

Loop forms of the categorical kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``matvec`` is a chunk loop inside ``par_chunks_mut(VALIDATE_CHUNK)``
  rather than rayon's zip of the two arrays with a closure per element:
  called per element, the closure reloaded ``other``, the mask and
  ``n_cols`` from its environment every time (in the assembly). The closure
  is ``move`` for the same reason: captured by reference they were reloaded
  on every row, 1.15-1.3x slower at one thread (Mac).
* ``scatter`` is ``#[inline(always)]``: compiled as a function of its own
  (which LLVM chose for the row-subset instantiation when a second caller
  shared it) the loop no longer saw that the gathered slices are cut to
  ``n_rows`` and kept a bounds check per load, two extra compare-and-branch
  per row in the assembly.
* In the row-subset arm of ``transpose_matvec`` both arrays are cut to
  ``n_rows`` inside the ``row_partials`` closure and moved into the ``map``
  closure, so that the two ``get``\ s compare against one length and fold
  into one check per row; through a reference to slices cut outside, they
  did not (assembly).
* The categorical port also compared ``ndarray`` 1-D views with slices (Mac,
  1 thread): free for the scatter, +12% and +8% for the ``matvec`` gather
  through a view, so strided 1-D inputs are copied to slices at the boundary
  (``ro_slice``) instead.

Code-generation records
-----------------------

Findings from reading the assembly that explain a code form. They are not
timings, but the forms would look arbitrary without them.

* ``axpy_lanes`` accumulates each vector of ``y`` in a local and stores it
  once. Updating ``*y`` once per lane compiled to a store per lane and a
  reload of the per-entry center per lane, because the loop keeps a (never
  taken) bounds-check branch across which every store has to be visible. The
  local gives one load and one store (17 instructions for four lanes, NEON).
* ``index_range`` is a min/max ``fold`` rather than an early-exit scan: the
  compiler vectorises it as it stands (vector min/max, unrolled); a
  hand-unrolled eight-accumulator version compiled no better.
* The lane kernels and ``dot_tile`` slice every input to one length first,
  so that the compiler drops the bounds checks of the inner loop.
* Packing selected entries into scratch and running the SIMD kernel lost to
  the four-lane indexed scalar loop (``axpy_lanes_at``) by 1.25-1.35x at one
  thread for the sums across and was no better for dots (Mac), which is why
  the ``_at`` kernels exist.

Open questions
--------------

From the hand-over notes, still open on this branch:

* ``transpose_matvec`` with a row subset is 1.2-1.4x slower than the
  line-by-line port (``d2de1bb``) at 8-16 threads on the Xeon (about 0.1 ms);
  the mechanism was not found.
* On one thread the entries axis is used whenever a lane has 4096 entries,
  also when a million lanes are summed per entry (``float32`` accuracy, C
  order with more than 4096 columns): unchanged and unmeasured.
* ``ENTRY_BLOCK`` = 4096 is not the best block length for Fortran-ordered
  products with about 100 columns at one thread on the Mac; entangled with
  the block axis. A product with 2-3 entry blocks uses only 2-3 workers.
* ``PARALLEL_MIN_TERMS`` and ``PARALLEL_MIN_WORK`` depend on how fast the
  machine wakes its idle cores; the values follow the Mac and cost up to
  0.3 ms on the Xeon with C6 on.
* Centering inside the register tile needs timings on x86 before a column
  threshold can be chosen.
* Parallel packing in the ``OutRows`` split was not examined.
* Uncentered column lanes subtract a run-time zero
  (``LaneCenters::PerLane(None)``), the cost that ``impl Center for ()``
  avoids for row lanes; not measured for columns.
* The module doc of ``kernels/mod.rs`` still describes index validation in
  L1-sized sub-chunks of ``VALIDATE_CHUNK``, which no kernel on this branch
  does.
* The AVX-512 and AVX2 paths have been timed on the one Xeon only; the Mac
  cannot run them, and CI runners only sometimes have AVX-512.
