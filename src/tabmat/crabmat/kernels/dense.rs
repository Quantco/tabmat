//! Kernels for `tabmat.DenseMatrix`: the sandwich product
//! `X.T @ diag(d) @ X`, the matrix-vector products `X[rows, cols] @ v` and
//! `X[rows, cols].T @ v`, and the weighted column sums of squares used for
//! standardisation.
//!
//! `X` is read in place whatever its layout: the kernels index it through
//! an `ndarray` view with runtime strides, so C order, Fortran order and
//! non-contiguous arrays are all accepted without a copy. It may be
//! `float32` or `float64`, with `rows` and `cols` index arrays selecting a
//! row and column subset. All three products take an optional per-column
//! `center` and compute with `X - center` ([`Centered`]), subtracting it
//! as the data is read: `StandardizedMatrix` relies on this to stay accurate
//! for columns whose mean is large relative to their spread. A zero center
//! gives the uncentered product exactly.
//!
//! # The sandwich product
//!
//! `dense_sandwich` is a BLIS/GotoBLAS-style blocked kernel for
//! `out = X[rows, cols].T @ diag(d[rows]) @ X[rows, cols]`, computing only the
//! lower triangle of `out` and mirroring it at the end. With the defaults
//! `thresh1d = 32`, `kratio = 16`, `innerblock = 128` and
//! `kstep = kratio * thresh1d = 512`:
//!
//! - for each block `Rk` of `kstep` selected rows of `X`, the selected,
//!   centered columns over those rows are made contiguous: the `L` panel, one
//!   slice per column of `out`. A column is packed
//!   ([`Centered::pack_column`]), or simply borrowed from `X` when `X`
//!   already holds it like that (contiguous columns, all rows, no center);
//! - for each block `Cj` of `kstep` columns of `out`, the `L` columns of
//!   `Cj` times `d` are packed into the `R` panel, a contiguous multiply;
//! - for each block `Ci` of `thresh1d` rows of `out` at or below the diagonal
//!   (`Ci >= Cj`), [`DenseBase`] adds the dot products of the `L` columns of
//!   `Ci` with the `R` columns to `out[Ci, Cj]`, in `innerblock`-sized cache
//!   blocks;
//! - each cache block is tiled with register tiles of `IB x JB` accumulators
//!   (4x4 where it fits, 2 and 1 for the remainders), see [`dot_tile`]. The
//!   sweep over tile columns is clipped at the diagonal so that only the
//!   lower triangle is accumulated.
//!
//! That the two panels are the same columns, once with and once without
//! `d`, is what keeps the packing cheap: every entry of `X` is gathered at
//! most once per call (the C++ version that this replaces gathered each
//! panel from `X` separately, the `L` one again for every `Cj`). The
//! arithmetic and its order are the ones of the C++.
//!
//! The walk ([`Sandwich::walk`]) is the same whichever level the threads
//! split ([`Split`]), which depends on the shape: when `X` is tall and narrow
//! (`in_n / kstep > out_m / thresh1d`, "k-parallel") the threads split the
//! `Rk` blocks statically, each walking its share with its own panels into
//! its own partial `out`, and the partials are summed at the end in worker
//! order ([`partial_sums`]); otherwise ("column parallel") there is one walk
//! whose panels are packed in parallel and whose row blocks `Ci` are split
//! between the threads. The C++ accumulated the k-parallel partial sums into
//! one `out` with atomic adds; per-thread partials make the result
//! independent of thread timing at the cost of one `out`-sized buffer per
//! thread.
//!
//! The register tile is written against the `pulp` crate: portable SIMD
//! with runtime dispatch (NEON on aarch64, SSE/AVX2 chosen at run time on
//! x86-64, scalar otherwise) on stable Rust, so one tile serves every target
//! like the xsimd tile did. Scratch panels are plain `Vec`s: the vector
//! loads need no alignment, and a paired measurement showed 64-byte aligned
//! buffers to make no difference.
//!
//! # The matrix-vector products
//!
//! `dense_matvec` and `dense_rmatvec` take `rows` and `cols` as `None` for
//! "all of them". The inner loops run along the contiguous direction of `X`
//! (down a column for Fortran order, along a row for C order) and are
//! vectorised with the shared centered dot and axpy kernels when that
//! direction is not restricted; otherwise they fall back to indexed loads.
//! Row blocks are split between the threads (with partial results summed in
//! worker order for `rmatvec`, whose output is shared); small products run
//! on one thread, since starting the threads would cost more than the
//! product.

use std::iter::StepBy;
use std::ops::Range;

use ndarray::{s, ArrayViewMut2, Axis};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use super::{
    centered_axpy, centered_axpy4, centered_axpy_vc, centered_dot, centered_dot_vc, for_each,
    mirror_lower_triangle, partial_sums, Blocks, Centered, Float, RowBlock, SimdFloat,
};

// ---------------------------------------------------------------------------
// Sandwich: the register tile
// ---------------------------------------------------------------------------

/// The micro-kernel: the `IB x JB` dot products `l[ir] . r[jr]` of columns
/// that all have the same length.
///
/// `acc` is an `IB x JB` array of vector registers; the main loop loads one
/// vector of each of the `IB + JB` columns per step and issues `IB * JB`
/// fused multiply-adds (16 for the 4x4 tile, on 8 loads). The vectors are
/// then summed horizontally and the tails that do not fill a vector added.
#[inline(always)]
fn dot_tile<S: Simd, F: SimdFloat, const IB: usize, const JB: usize>(
    simd: S,
    l: [&[F]; IB],
    r: [&[F]; JB],
) -> [[F; JB]; IB] {
    let (lv, lt) = unzip(l.map(F::as_simd::<S>));
    let (rv, rt) = unzip(r.map(F::as_simd::<S>));
    // The columns have one length, so their vector parts and tails do too;
    // slicing them to it lets the compiler drop the bounds checks below.
    let (n_vec, n_tail) = (lv[0].len(), lt[0].len());
    let (lv, rv) = (lv.map(|v| &v[..n_vec]), rv.map(|v| &v[..n_vec]));
    let (lt, rt) = (lt.map(|t| &t[..n_tail]), rt.map(|t| &t[..n_tail]));

    let mut acc = [[F::zero(simd); JB]; IB];
    for k in 0..n_vec {
        for (acc, lv) in acc.iter_mut().zip(lv) {
            for (acc, rv) in acc.iter_mut().zip(rv) {
                *acc = F::mul_add(simd, lv[k], rv[k], *acc);
            }
        }
    }
    let mut sums = acc.map(|row| row.map(|v| F::reduce_sum(simd, v)));
    for k in 0..n_tail {
        for (sums, lt) in sums.iter_mut().zip(lt) {
            for (sum, rt) in sums.iter_mut().zip(rt) {
                *sum += lt[k] * rt[k];
            }
        }
    }
    sums
}

/// An array of pairs as a pair of arrays.
#[inline(always)]
fn unzip<A: Copy, B: Copy, const N: usize>(pairs: [(A, B); N]) -> ([A; N], [B; N]) {
    (pairs.map(|p| p.0), pairs.map(|p| p.1))
}

/// The starts of the `width`-wide tiles that fit in `range`, and the rest of
/// the range, which is left for a narrower tile.
#[inline(always)]
fn tiles(range: Range<usize>, width: usize) -> (StepBy<Range<usize>>, Range<usize>) {
    let end = range.start + range.len() / width * width;
    ((range.start..end).step_by(width), end..range.end.max(end))
}

/// `out[i..i + IB, cols] += l . r[cols]` in tiles `JB` columns wide; returns
/// the columns that are left over.
#[inline(always)]
fn tile_cols<S: Simd, F: SimdFloat, const IB: usize, const JB: usize>(
    simd: S,
    l: [&[F]; IB],
    r: &[&[F]],
    out: &mut ArrayViewMut2<'_, F>,
    i: usize,
    cols: Range<usize>,
) -> Range<usize> {
    let (tiled, rest) = tiles(cols, JB);
    for j in tiled {
        let r: [&[F]; JB] = std::array::from_fn(|jr| r[j + jr]);
        let sums = dot_tile(simd, l, r);
        for (ir, sums) in sums.iter().enumerate() {
            for (jr, &sum) in sums.iter().enumerate() {
                out[[i + ir, j + jr]] += sum;
            }
        }
    }
    rest
}

/// `out[rows, cols] += l[rows] . r[cols]` in tiles `IB` rows high, each row
/// of tiles in the widest tiles that fit; returns the rows that are left
/// over. Only the lower triangle is computed: column `diag` of `out` is on
/// the diagonal for its row 0, so the sweep over the columns of the rows
/// `i..i + IB` stops at `diag + i + IB`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tile_rows<S: Simd, F: SimdFloat, const IB: usize>(
    simd: S,
    l: &[&[F]],
    r: &[&[F]],
    out: &mut ArrayViewMut2<'_, F>,
    diag: usize,
    rows: Range<usize>,
    cols: Range<usize>,
) -> Range<usize> {
    let (tiled, rest) = tiles(rows, IB);
    for i in tiled {
        let l: [&[F]; IB] = std::array::from_fn(|ir| l[i + ir]);
        let cols = cols.start..cols.end.min(diag + i + IB);
        let cols = tile_cols::<S, F, IB, 4>(simd, l, r, out, i, cols);
        let cols = tile_cols::<S, F, IB, 2>(simd, l, r, out, i, cols);
        tile_cols::<S, F, IB, 1>(simd, l, r, out, i, cols);
    }
    rest
}

/// One block of the sandwich: `out[i, j] += l[i] . r[j]` for the entries of
/// `out` at or below the diagonal, which passes through column `diag` of its
/// row 0. `out` has a row per column of `l` and a column per column of `r`.
/// The block is walked in `innerblock`-sized cache blocks, each covered with
/// the largest register tiles that fit (4, 2 or 1 on a side).
///
/// This is the operation that `pulp` dispatches to the instruction set
/// detected at run time. Everything below the dispatch is
/// `#[inline(always)]`, so the tiles are compiled once per instruction set
/// with that set's vector width and FMA.
struct DenseBase<'a, F> {
    l: &'a [&'a [F]],
    r: &'a [&'a [F]],
    out: ArrayViewMut2<'a, F>,
    diag: usize,
    innerblock: usize,
}

impl<F: SimdFloat> WithSimd for DenseBase<'_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            l,
            r,
            mut out,
            diag,
            innerblock,
        } = self;
        for rows in Blocks::new(0..l.len(), innerblock).iter() {
            for cols in Blocks::new(0..r.len(), innerblock).iter() {
                let out = &mut out;
                let rows = tile_rows::<S, F, 4>(simd, l, r, out, diag, rows.clone(), cols.clone());
                let rows = tile_rows::<S, F, 2>(simd, l, r, out, diag, rows, cols.clone());
                tile_rows::<S, F, 1>(simd, l, r, out, diag, rows, cols);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sandwich: the panels and the block walk
// ---------------------------------------------------------------------------

/// The operands of the sandwich product and its block plan: the blocks
/// `Rk` of the selected rows of `X` and the column blocks `Cj` of `out`,
/// both `kstep` long, and, for each `Cj`, the row blocks `Ci` of `out` of
/// `thresh1d` rows from the diagonal down ([`Self::out_rows`]).
///
/// (`'x` is the lifetime of the view of `X`, `'a` that of the other arrays:
/// views are invariant in their lifetime, so the two cannot be merged.)
#[derive(Clone, Copy)]
struct Sandwich<'x, 'a, F> {
    x: Centered<'x, F>,
    d: &'a [F],
    rows: Option<&'a [i32]>,
    cols: &'a [i32],
    x_rows: Blocks,
    out_cols: Blocks,
    thresh1d: usize,
    innerblock: usize,
}

/// Which level of the sandwich walk the threads split.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    /// "k-parallel", for a tall and narrow `X`: every worker takes a
    /// static share of the `Rk` blocks ([`Blocks::part`]) and walks the
    /// rest of the plan alone, with its own panels and into its own copy
    /// of `out`; the copies are summed in worker order ([`partial_sums`]).
    XRows,
    /// "column parallel": one walk, in which the columns of the panels are
    /// packed in parallel and the `Ci` blocks of each `(Rk, Cj)` step,
    /// which own disjoint rows of `out`, are split between the threads.
    OutRows,
}

/// Packs one run of `len` entries per item into `buf` with `pack`, in
/// parallel if asked, and returns the runs.
fn pack_runs<'b, F: Float, T: Sync>(
    buf: &'b mut [F],
    len: usize,
    items: &[T],
    parallel: bool,
    pack: impl Fn(&T, &mut [F]) + Sync + Send,
) -> Vec<&'b [F]> {
    let buf = &mut buf[..items.len() * len];
    for_each(
        buf.par_chunks_mut(len).zip(items),
        parallel,
        |(run, item)| pack(item, run),
    );
    buf.chunks(len).collect()
}

impl<F: SimdFloat> Sandwich<'_, '_, F> {
    /// The row blocks `Ci` of `out` at or below the diagonal block of `cj`;
    /// `kstep` is a multiple of `thresh1d`, so they are the global
    /// `thresh1d`-blocks of the rows of `out` from `cj.start` on.
    fn out_rows(&self, cj: &Range<usize>) -> Blocks {
        Blocks::new(cj.start..self.cols.len(), self.thresh1d)
    }

    /// Whether the columns of a row block can be read from `X` in place:
    /// they are contiguous, complete and not centered.
    fn reads_x_in_place(&self) -> bool {
        self.rows.is_none() && self.x.center.is_none() && self.x.col_contiguous()
    }

    /// The walk of the sandwich over the `Rk` blocks `x_rows` (all of them,
    /// or one worker's share), accumulating into the lower triangle of
    /// `out`.
    ///
    /// For each `Rk`, the selected columns of `X - center` over its rows are
    /// made contiguous (`l`: packed, or borrowed from `X` where it holds
    /// them like that already). Then, for each `Cj`, the columns of `Cj`
    /// times `d` are packed (`r`), and every `Ci` from `Cj` down adds the
    /// products of its columns of `l` with `r` to `out[Ci, Cj]`
    /// ([`DenseBase`]). An entry of `out` gets its `Rk` contributions in
    /// order, whatever the split.
    fn walk(&self, arch: Arch, x_rows: Blocks, split: Split, mut out: ArrayViewMut2<'_, F>) {
        let Self { x, d, cols, .. } = *self;
        let parallel = split == Split::OutRows;
        let in_place = self.reads_x_in_place();
        let klen = x_rows.step().min(x_rows.len_indices());
        let mut l_buf = vec![F::default(); if in_place { 0 } else { cols.len() * klen }];
        let mut r_buf = vec![F::default(); self.out_cols.step().min(cols.len()) * klen];
        let mut d_buf = vec![F::default(); if self.rows.is_some() { klen } else { 0 }];
        for rk in x_rows.iter() {
            let klen = rk.len();
            let rows = RowBlock::new(self.rows, rk.clone());
            let l: Vec<&[F]> = if in_place {
                let column = |&j: &i32| &x.column_slice(j as usize)[rk.clone()];
                cols.iter().map(column).collect()
            } else {
                pack_runs(&mut l_buf, klen, cols, parallel, |&j, run| {
                    x.pack_column(j as usize, rows.clone(), run)
                })
            };
            let d: &[F] = match rows {
                RowBlock::Range(rows) => &d[rows],
                RowBlock::Selected(rows) => {
                    for (dk, &i) in d_buf.iter_mut().zip(rows) {
                        *dk = d[i as usize];
                    }
                    &d_buf[..klen]
                }
            };
            for cj in self.out_cols.iter() {
                let r = pack_runs(&mut r_buf, klen, &l[cj.clone()], parallel, |l, run| {
                    for ((r, &l), &d) in run.iter_mut().zip(*l).zip(d) {
                        *r = d * l;
                    }
                });
                // The `Ci` blocks own consecutive `thresh1d`-row slices of
                // the columns `Cj` of `out`, from row `cj.start` on.
                let mut out = out.slice_mut(s![cj.start.., cj.clone()]);
                let out_blocks = out.axis_chunks_iter_mut(Axis(0), self.thresh1d);
                let ci_blocks = self.out_rows(&cj).par_iter();
                for_each(ci_blocks.zip(out_blocks), parallel, |(ci, out)| {
                    arch.dispatch(DenseBase {
                        l: &l[ci.clone()],
                        r: &r,
                        out,
                        diag: ci.start - cj.start,
                        innerblock: self.innerblock,
                    })
                });
            }
        }
    }
}

/// `out[cols, cols] = (X - center)[rows, cols].T @ diag(d[rows]) @ (X - center)[rows, cols]`.
/// `out` is `out_m x out_m`, row-major and zeroed; `rows` is `None` for all
/// rows, and the indices have been checked against the shape of `X`, of
/// whose rows `d` has an entry each.
#[allow(clippy::too_many_arguments)]
pub fn sandwich<F: SimdFloat>(
    x: Centered<'_, F>,
    d: &[F],
    rows: Option<&[i32]>,
    cols: &[i32],
    out: &mut [F],
    thresh1d: usize,
    kratio: usize,
    innerblock: usize,
) {
    let (in_n, out_m) = (rows.map_or(x.nrows(), |r| r.len()), cols.len());
    if in_n == 0 || out_m == 0 {
        return;
    }
    let kstep = kratio * thresh1d;
    let plan = Sandwich {
        x,
        d,
        rows,
        cols,
        x_rows: Blocks::new(0..in_n, kstep),
        out_cols: Blocks::new(0..out_m, kstep),
        thresh1d,
        innerblock,
    };
    let (split, n_workers) = if in_n / kstep > out_m / thresh1d {
        let n_workers = plan.x_rows.len().min(rayon::current_num_threads());
        (Split::XRows, n_workers.max(1))
    } else {
        (Split::OutRows, 1)
    };
    let arch = Arch::new();
    partial_sums(n_workers, out, |w, out| {
        let out = ArrayViewMut2::from_shape((out_m, out_m), out).expect("out is square");
        plan.walk(arch, plan.x_rows.part(w, n_workers), split, out)
    });
    mirror_lower_triangle(ArrayViewMut2::from_shape((out_m, out_m), out).expect("out is square"));
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

/// Products of more entries than this run in parallel; below, starting the
/// threads costs more than the product.
const PARALLEL_MIN_WORK: usize = 100_000;

/// Rows per block of the matrix-vector kernels when the columns of `X` are
/// contiguous: longer blocks mean fewer column switches per block.
const ROW_BLOCK_F: usize = 4096;

/// Rows per block when the rows of `X` are contiguous.
const ROW_BLOCK_C: usize = 1024;

/// The index of the `k`-th selected row or column: `k` itself without a
/// selection.
#[inline(always)]
fn select(sel: Option<&[i32]>, k: usize) -> usize {
    sel.map_or(k, |s| s[k] as usize)
}

/// The shape of a matrix-vector product: the selected rows and columns
/// (`None` for all), and the row blocks that follow from the layout of `X`.
#[derive(Clone, Copy)]
struct MatvecShape<'a> {
    rows: Option<&'a [i32]>,
    cols: Option<&'a [i32]>,
    n_rows: usize,
    n_cols: usize,
    /// Whether the columns of `X` are contiguous (Fortran order), so that
    /// the kernels walk down the columns; otherwise they walk along the
    /// rows.
    col_contiguous: bool,
    /// The blocks of the selected rows, split between the threads.
    blocks: Blocks,
}

impl<'a> MatvecShape<'a> {
    fn new<F: Float>(x: Centered<'_, F>, rows: Option<&'a [i32]>, cols: Option<&'a [i32]>) -> Self {
        let col_contiguous = x.col_contiguous();
        let n_rows = rows.map_or(x.nrows(), |r| r.len());
        let row_block = if col_contiguous {
            ROW_BLOCK_F
        } else {
            ROW_BLOCK_C
        };
        Self {
            rows,
            cols,
            n_rows,
            n_cols: cols.map_or(x.ncols(), |c| c.len()),
            col_contiguous,
            blocks: Blocks::new(0..n_rows, row_block),
        }
    }

    /// Number of workers: one when the product is small.
    fn n_workers(&self) -> usize {
        if self.n_rows * self.n_cols > PARALLEL_MIN_WORK {
            self.blocks.len().min(rayon::current_num_threads()).max(1)
        } else {
            1
        }
    }
}

/// One selected column of a column-contiguous `X` as the matrix-vector
/// kernels read it: its data, its center and its entry of `v`.
#[derive(Clone, Copy)]
struct Column<'a, F> {
    x: &'a [F],
    mu: F,
    vj: F,
}

impl<'x, F: Float> Centered<'x, F> {
    /// The `cj`-th selected column of a column-contiguous `X`, with its
    /// entry of `v`; `v` has an entry per column of `X`.
    #[inline(always)]
    fn selected_column(&self, cols: Option<&[i32]>, cj: usize, v: &[F]) -> Column<'x, F> {
        let j = select(cols, cj);
        Column {
            x: self.column_slice(j),
            mu: self.center_of(j),
            vj: v[j],
        }
    }
}

/// `out[Cj] += sum_{Ci in block} (X - center)[rows[Ci], cols[Cj]] * v[rows[Ci]]`
/// for one row block, as the operation `pulp` dispatches.
struct RmatvecBlock<'x, 'v, 'o, F> {
    x: Centered<'x, F>,
    v: &'v [F],
    shape: MatvecShape<'v>,
    block: Range<usize>,
    out: &'o mut [F],
}

impl<F: SimdFloat> WithSimd for RmatvecBlock<'_, '_, '_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let RmatvecBlock {
            x,
            v,
            shape,
            block,
            out,
        } = self;
        // SAFETY (all unchecked loads below): `rows`, `cols` and the lengths
        // of `v` and `center` were checked at the Python boundary.
        if shape.col_contiguous {
            // One (centered) dot product per column; a column over all rows
            // is vectorised.
            for (cj, o) in out.iter_mut().enumerate() {
                let j = select(shape.cols, cj);
                let mu = x.center_of(j);
                let column = x.column_slice(j);
                *o += match shape.rows {
                    None => centered_dot(simd, &column[block.clone()], mu, &v[block.clone()]),
                    Some(rows) => {
                        let mut sum = F::default();
                        for &i in &rows[block.clone()] {
                            let i = i as usize;
                            sum += (unsafe { *column.get_unchecked(i) } - mu)
                                * unsafe { *v.get_unchecked(i) };
                        }
                        sum
                    }
                };
            }
        } else {
            // Scale each row by its v entry and add it to out; a contiguous
            // row over all columns is vectorised.
            let center = x.center_vec();
            for ci in block {
                let i = select(shape.rows, ci);
                let vi = unsafe { *v.get_unchecked(i) };
                let row = x.x.row(i);
                match (shape.cols, row.as_slice()) {
                    (None, Some(row)) => centered_axpy_vc(simd, row, &center, vi, out),
                    _ => {
                        for (cj, o) in out.iter_mut().enumerate() {
                            let j = select(shape.cols, cj);
                            *o += (unsafe { *row.uget(j) } - unsafe { *center.get_unchecked(j) })
                                * vi;
                        }
                    }
                }
            }
        }
    }
}

/// `out = (X - center)[rows, cols].T @ v[rows]`; `out` has `n_cols` zeroed
/// entries. The row blocks are split statically between the workers, each
/// accumulating its blocks' sums into its own copy of `out`.
pub fn rmatvec<F: SimdFloat>(
    x: Centered<'_, F>,
    v: &[F],
    rows: Option<&[i32]>,
    cols: Option<&[i32]>,
    out: &mut [F],
) {
    let shape = MatvecShape::new(x, rows, cols);
    let arch = Arch::new();
    let n_workers = shape.n_workers();
    partial_sums(n_workers, out, |w, out| {
        // Each row block is summed into its own buffer first, like the C++
        // (which added it to the shared result atomically): the two-level
        // sum keeps the rounding error of a long row range small.
        let mut local = vec![F::default(); out.len()];
        for block in shape.blocks.part(w, n_workers).iter() {
            local.fill(F::default());
            arch.dispatch(RmatvecBlock {
                x,
                v,
                shape,
                block,
                out: &mut local,
            });
            for (o, &l) in out.iter_mut().zip(&local) {
                *o += l;
            }
        }
    });
}

/// `out[Ci] = sum_Cj (X - center)[rows[Ci], cols[Cj]] * v[cols[Cj]]` for
/// one row block (`out` is that block's slice), as the operation `pulp`
/// dispatches.
struct MatvecBlock<'x, 'v, 'o, F> {
    x: Centered<'x, F>,
    v: &'v [F],
    shape: MatvecShape<'v>,
    block: Range<usize>,
    out: &'o mut [F],
}

impl<F: SimdFloat> WithSimd for MatvecBlock<'_, '_, '_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let MatvecBlock {
            x,
            v,
            shape,
            block,
            out,
        } = self;
        // SAFETY (all unchecked loads below): as in `RmatvecBlock`.
        if shape.col_contiguous {
            let column = |cj: usize| x.selected_column(shape.cols, cj, v);
            match shape.rows {
                // Add the columns to out, four at a time where possible.
                None => {
                    let mut cj = 0;
                    while cj + 4 <= shape.n_cols {
                        let cols: [Column<F>; 4] = std::array::from_fn(|t| column(cj + t));
                        let xs = cols.map(|c| &c.x[block.clone()]);
                        centered_axpy4(simd, xs, cols.map(|c| c.mu), cols.map(|c| c.vj), out);
                        cj += 4;
                    }
                    for cj in cj..shape.n_cols {
                        let c = column(cj);
                        centered_axpy(simd, &c.x[block.clone()], c.mu, c.vj, out);
                    }
                }
                Some(rows) => {
                    for cj in 0..shape.n_cols {
                        let c = column(cj);
                        for (&i, o) in rows[block.clone()].iter().zip(out.iter_mut()) {
                            let i = i as usize;
                            *o += (unsafe { *c.x.get_unchecked(i) } - c.mu) * c.vj;
                        }
                    }
                }
            }
        } else {
            // One (centered) dot product per row; a contiguous row over all
            // columns is vectorised.
            let center = x.center_vec();
            for (ci, o) in block.zip(out.iter_mut()) {
                let i = select(shape.rows, ci);
                let row = x.x.row(i);
                *o = match (shape.cols, row.as_slice()) {
                    // `v` may be longer than a row; the dot product needs
                    // all three slices of the same length
                    (None, Some(row)) => centered_dot_vc(simd, row, &center, &v[..row.len()]),
                    _ => {
                        let mut sum = F::default();
                        for cj in 0..shape.n_cols {
                            let j = select(shape.cols, cj);
                            sum += (unsafe { *row.uget(j) } - unsafe { *center.get_unchecked(j) })
                                * unsafe { *v.get_unchecked(j) };
                        }
                        sum
                    }
                };
            }
        }
    }
}

/// `out = (X - center)[rows, cols] @ v[cols]`; `out` has `n_rows` zeroed
/// entries. Every row block owns its slice of `out`, so the blocks are
/// simply split between the threads.
pub fn matvec<F: SimdFloat>(
    x: Centered<'_, F>,
    v: &[F],
    rows: Option<&[i32]>,
    cols: Option<&[i32]>,
    out: &mut [F],
) {
    let shape = MatvecShape::new(x, rows, cols);
    let arch = Arch::new();
    let run = |(block, out): (Range<usize>, &mut [F])| {
        arch.dispatch(MatvecBlock {
            x,
            v,
            shape,
            block,
            out,
        })
    };
    let out_blocks = shape.blocks.step();
    if shape.n_workers() > 1 {
        shape
            .blocks
            .par_iter()
            .zip(out.par_chunks_mut(out_blocks))
            .for_each(run);
    } else {
        shape
            .blocks
            .iter()
            .zip(out.chunks_mut(out_blocks))
            .for_each(run);
    }
}

/// `out[j] = sum_i weights[i] * (X[i, j] - shift[j])**2` over the first
/// `weights.len()` rows of `X`; `out` and `shift` have one entry per
/// column of `X`, `weights` at most one per row.
pub fn transpose_square_dot_weights<F: Float>(x: Centered<'_, F>, weights: &[F], out: &mut [F]) {
    out.par_iter_mut().enumerate().for_each(|(j, out)| {
        let shift = x.center_of(j);
        let column = x.x.column(j);
        let mut sum = F::default();
        for (i, &w) in weights.iter().enumerate() {
            // SAFETY: `i < weights.len() <= x.nrows()` and `j < out.len() == x.ncols()`.
            let centred = unsafe { *column.uget(i) } - shift;
            sum += w * centred * centred;
        }
        *out = sum;
    });
}

#[cfg(test)]
mod tests {
    //! The kernels against plain reference loops, over random shapes, both
    //! layouts and a non-contiguous view, row and column subsets, with and
    //! without a center, and several thread counts.

    use ndarray::{Array2, ArrayView2};

    use super::super::testing::{assert_close, with_threads, Rng, THREADS};
    use super::*;

    fn reference_sandwich(
        x: ArrayView2<'_, f64>,
        d: &[f64],
        rows: &[i32],
        cols: &[i32],
        center: Option<&[f64]>,
    ) -> Vec<f64> {
        let m = cols.len();
        let mut out = vec![0.0; m * m];
        let mu = |j: usize| center.map_or(0.0, |c| c[j]);
        for (ci, &i) in cols.iter().enumerate() {
            for (cj, &j) in cols.iter().enumerate() {
                let mut sum = 0.0;
                for &k in rows {
                    let k = k as usize;
                    sum += d[k]
                        * (x[[k, i as usize]] - mu(i as usize))
                        * (x[[k, j as usize]] - mu(j as usize));
                }
                out[ci * m + cj] = sum;
            }
        }
        out
    }

    fn reference_matvec(
        x: ArrayView2<'_, f64>,
        v: &[f64],
        rows: Option<&[i32]>,
        cols: Option<&[i32]>,
        center: Option<&[f64]>,
    ) -> Vec<f64> {
        let all_rows: Vec<i32> = (0..x.nrows() as i32).collect();
        let all_cols: Vec<i32> = (0..x.ncols() as i32).collect();
        let mu = |j: usize| center.map_or(0.0, |c| c[j]);
        rows.unwrap_or(&all_rows)
            .iter()
            .map(|&i| {
                cols.unwrap_or(&all_cols)
                    .iter()
                    .map(|&j| (x[[i as usize, j as usize]] - mu(j as usize)) * v[j as usize])
                    .sum()
            })
            .collect()
    }

    fn reference_rmatvec(
        x: ArrayView2<'_, f64>,
        v: &[f64],
        rows: Option<&[i32]>,
        cols: Option<&[i32]>,
        center: Option<&[f64]>,
    ) -> Vec<f64> {
        let all_rows: Vec<i32> = (0..x.nrows() as i32).collect();
        let all_cols: Vec<i32> = (0..x.ncols() as i32).collect();
        let mu = |j: usize| center.map_or(0.0, |c| c[j]);
        cols.unwrap_or(&all_cols)
            .iter()
            .map(|&j| {
                rows.unwrap_or(&all_rows)
                    .iter()
                    .map(|&i| (x[[i as usize, j as usize]] - mu(j as usize)) * v[i as usize])
                    .sum()
            })
            .collect()
    }

    /// The layouts a kernel is tested in: C order, Fortran order, and a
    /// view with a stride in both directions.
    fn layouts(data: &Array2<f64>) -> Vec<(&'static str, Array2<f64>)> {
        let f = data.t().as_standard_layout().t().to_owned();
        let mut padded = Array2::<f64>::zeros((data.nrows() * 2, data.ncols() * 3));
        padded.slice_mut(ndarray::s![..;2, ..;3]).assign(data);
        vec![("C", data.clone()), ("F", f), ("strided", padded)]
    }

    fn view<'a>(name: &str, a: &'a Array2<f64>) -> ArrayView2<'a, f64> {
        if name == "strided" {
            a.slice(ndarray::s![..;2, ..;3])
        } else {
            a.view()
        }
    }

    #[test]
    fn sandwich_matches_reference() {
        let mut rng = Rng::new(11);
        // (n, m): a tall k-parallel shape, a column-parallel one, odd sizes
        // that exercise the 2x2 and 1x1 remainder tiles, and one with several
        // cache blocks and column blocks of `out`.
        for &(n, m) in &[(3000usize, 7usize), (600, 70), (131, 37), (45, 531)] {
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            let d = rng.values(n, 1.5);
            let center: Vec<f64> = (0..m).map(|j| data.column(j).mean().unwrap()).collect();
            let all_rows: Vec<i32> = (0..n as i32).collect();
            let all_cols: Vec<i32> = (0..m as i32).collect();
            let sub_rows = rng.subset(n);
            let sub_cols = rng.subset(m);
            for (name, arr) in layouts(&data) {
                let x = view(name, &arr);
                for (rows, cols) in [(None, &all_cols), (Some(&sub_rows[..]), &sub_cols)] {
                    for center in [None, Some(&center[..])] {
                        let expected =
                            reference_sandwich(x, &d, rows.unwrap_or(&all_rows), cols, center);
                        let op = Centered { x, center };
                        for threads in THREADS {
                            let mut first = None;
                            for _ in 0..2 {
                                let mut out = vec![0.0; cols.len() * cols.len()];
                                with_threads(threads, || {
                                    sandwich(op, &d, rows, cols, &mut out, 32, 16, 128)
                                });
                                assert_close(
                                    &out,
                                    &expected,
                                    1e-11,
                                    &format!("sandwich {name} {n}x{m}"),
                                );
                                match &first {
                                    None => first = Some(out),
                                    Some(f) => assert!(
                                        *f == out,
                                        "run-to-run difference at {threads} threads"
                                    ),
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn matvec_kernels_match_reference() {
        let mut rng = Rng::new(12);
        for &(n, m) in &[(5000usize, 30usize), (300, 9), (2500, 257)] {
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            // `v` may be longer than the axis it is multiplied with (the
            // bindings only require "at least"): the extra entries are unused.
            let v_rows = rng.values(n + 3, 0.0);
            let v_cols = rng.values(m + 3, 0.0);
            let center: Vec<f64> = (0..m).map(|j| data.column(j).mean().unwrap()).collect();
            let sub_rows = rng.subset(n);
            let sub_cols = rng.subset(m);
            for (name, arr) in layouts(&data) {
                let x = view(name, &arr);
                for rows in [None, Some(&sub_rows[..])] {
                    for cols in [None, Some(&sub_cols[..])] {
                        for center in [None, Some(&center[..])] {
                            let op = Centered { x, center };
                            let what = format!(
                                "{name} {n}x{m} rows={} cols={}",
                                rows.is_some(),
                                cols.is_some()
                            );
                            let exp_m = reference_matvec(x, &v_cols, rows, cols, center);
                            let exp_r = reference_rmatvec(x, &v_rows, rows, cols, center);
                            for threads in THREADS {
                                let mut first = None;
                                for _ in 0..2 {
                                    let mut out_m = vec![0.0; exp_m.len()];
                                    let mut out_r = vec![0.0; exp_r.len()];
                                    with_threads(threads, || {
                                        matvec(op, &v_cols, rows, cols, &mut out_m);
                                        rmatvec(op, &v_rows, rows, cols, &mut out_r);
                                    });
                                    assert_close(&out_m, &exp_m, 1e-12, &format!("matvec {what}"));
                                    assert_close(&out_r, &exp_r, 1e-12, &format!("rmatvec {what}"));
                                    match &first {
                                        None => first = Some((out_m, out_r)),
                                        Some(f) => assert!(
                                            *f == (out_m, out_r),
                                            "run-to-run difference at {threads} threads"
                                        ),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transpose_square_dot_weights_matches_reference() {
        let mut rng = Rng::new(13);
        let (n, m) = (700, 11);
        let data = Array2::from_shape_vec((n, m), rng.values(n * m, 2.0)).unwrap();
        let w = rng.values(n, 1.0);
        let shift = rng.values(m, 2.0);
        let expected: Vec<f64> = (0..m)
            .map(|j| {
                (0..n)
                    .map(|i| w[i] * (data[[i, j]] - shift[j]).powi(2))
                    .sum()
            })
            .collect();
        for (name, arr) in layouts(&data) {
            let x = view(name, &arr);
            let mut out = vec![0.0; m];
            transpose_square_dot_weights(
                Centered {
                    x,
                    center: Some(&shift),
                },
                &w,
                &mut out,
            );
            assert_close(&out, &expected, 1e-12, &format!("tsdw {name}"));
        }
    }
}
