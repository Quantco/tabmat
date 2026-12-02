Developer guide: the Rust kernels
=================================

These pages describe the compiled kernels of tabmat that are written in Rust,
the extension module ``tabmat.crabmat``, as they are on the ``crabmat-dense``
branch: the dense and the categorical kernel families. The sparse and split
kernels are still the C++/Cython ones in ``tabmat.ext`` and are not covered.

The kernels were not translated line by line from the C++. They are written
against a small vocabulary of types and helpers (lanes, selections, block
plans, centers, partial sums), and the code reads well once that vocabulary is
known. The pages introduce it in the order a reader needs it:

1. :doc:`overview`: where the code lives, what crosses the Python boundary,
   how to build and test.
2. :doc:`vocabulary`: the shared layer in ``kernels/mod.rs``. Every later page
   uses its terms.
3. :doc:`products`: the dense matrix-vector products and the weighted sums of
   squares, one walk over the *lanes* of ``X``.
4. :doc:`sandwich`: the dense sandwich product ``X.T @ diag(d) @ X``, a
   blocked kernel with panels and register tiles.
5. :doc:`categorical`: the categorical kernels in the same vocabulary.
6. :doc:`heuristics`: every tuned constant and shape rule, with the
   measurements behind it.

The figures show how each operation traverses its matrices: which entries
are read in which order, in which blocks, and by which thread. Most are drawn
at toy sizes; the caption says what each drawn size stands for. Click a
figure to open it at full size.

.. toctree::
   :maxdepth: 2

   overview
   vocabulary
   products
   sandwich
   categorical
   heuristics

Conventions on these pages
--------------------------

* Paths are relative to ``src/tabmat/crabmat/``; items are named as in the
  code, e.g. ``kernels/dense.rs``, ``Sandwich::split``.
* Description and evaluation are kept apart. Paragraphs that judge a design
  choice or recommend a change are in boxes titled *Evaluation*.
* Every timing names its machine. Two machines appear: **Mac** is an Apple
  M-series laptop with 12 threads (shared, often under load); **Xeon** is a
  Xeon Platinum 8488C KVM guest with 8 cores / 16 threads and AVX-512. The
  timings come from the hand-over notes and raw files of the porting sessions
  (December 2026); :doc:`heuristics` lists them in full.
