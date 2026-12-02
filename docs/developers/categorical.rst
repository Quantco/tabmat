The categorical kernels
=======================

A ``CategoricalMatrix`` reaches the kernels of ``kernels/categorical.rs`` as
``indices``: one ``int32`` per row, the column of its one, or ``-1`` for a
missing value.

``MAY_SKIP``
   Every kernel has two compile-time flavours. With ``MAY_SKIP = false`` the
   category is the column, with no check. With ``MAY_SKIP = true``
   (``drop_first`` or missing values) ``category_column`` shifts it by
   ``drop_first`` and skips negative results. A category outside ``out`` or
   ``v`` is caught by the bounds check of the access itself
   (``get(col).ok_or(IndexError ..)``).

``transpose_matvec``: a scatter
   ``out[col(indices[r])] += other[r]`` over the selected rows, for the
   columns in ``cols`` (a ``Vec<bool>`` mask). Rows hit arbitrary columns, so
   it runs under ``row_partials``: a contiguous range of rows per thread,
   each into a private copy of ``out``, added in thread order. The
   categorical sandwich is diagonal, and ``sandwich_categorical`` returns its
   diagonal: ``transpose_matvec`` of ``d``.

``matvec``: a gather
   ``out[r] += other[col(indices[r])]``. Each row writes only its own entry,
   so chunks of ``VALIDATE_CHUNK`` (1024) rows are simply split between the
   threads, at least 16384 rows per job.

``csr_structure``, ``kept_data``
   The CSR form of ``diag(d) @ cat`` without the dropped and missing rows,
   for ``categorical.multiply``.

The overview's figure shows the scatter and the gather.
