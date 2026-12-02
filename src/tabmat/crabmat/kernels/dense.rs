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
//! [`sandwich`] is a blocked kernel in the style of BLIS for
//! `out = X[rows, cols].T @ diag(d[rows]) @ X[rows, cols]`, computing only the
//! lower triangle of `out` and mirroring it at the end:
//!
//! - for each block of [`X_ROW_BLOCK`] selected rows of `X`, the selected,
//!   centered columns over those rows are made contiguous: the `L` panel, one
//!   slice per column of `out`. A column is packed
//!   ([`Centered::pack_column`]), or simply borrowed from `X` when `X`
//!   already holds it like that (contiguous columns, all rows, no center);
//! - for each block of [`OUT_COL_BLOCK`] columns of `out`, the `L` columns
//!   of the block times `d` are packed into the `R` panel, a contiguous
//!   multiply;
//! - for each block of [`OUT_ROW_BLOCK`] rows of `out` at or below the
//!   diagonal, [`TriangleBlock`] adds the dot products of the block's `L`
//!   columns with the `R` columns to its part of `out`, [`SWEEP_COLS`]
//!   columns at a time;
//! - each such stretch is tiled with register tiles of `IB x JB`
//!   accumulators, see [`dot_tile`]: as wide as the registers of the
//!   instruction set allow ([`tile_fits`]; 4 rows by 6 columns with 32
//!   registers, by 3 with 16), and narrower ones for the remainders. The sweep over tile columns is clipped at the diagonal
//!   so that only the lower triangle is accumulated.
//!
//! That the two panels are the same columns, once with and once without
//! `d`, is what keeps the packing cheap: every entry of `X` is gathered at
//! most once per call.
//!
//! The walk ([`Sandwich::walk`]) is the same whichever level the threads
//! split ([`Split`]), which depends on the shape ([`Split::new`]).
//! Where there are enough rows, the threads split the blocks of rows of `X`
//! statically, each walking its share with its own panels into its own
//! partial `out`, and the partials are summed at the end in worker order
//! ([`partial_sums`]): the result then depends on the number of threads but
//! not on their timing, at the cost of one `out`-sized buffer per thread.
//! Otherwise there is one walk whose panels are packed in parallel and
//! whose blocks of rows of `out` are split between the threads. A small
//! product runs on one thread.
//!
//! The register tile is written against the `pulp` crate: portable SIMD
//! with runtime dispatch (NEON on aarch64; AVX-512, AVX2 or scalar code
//! chosen at run time on x86-64) on stable Rust, so one tile serves every
//! target. Scratch panels are plain `Vec`s: the vector loads need no
//! alignment, and a paired measurement showed 64-byte aligned buffers to
//! make no difference.
//!
//! # The matrix-vector products
//!
//! [`matvec`], [`transpose_matvec`] and the weighted sums of squares are one
//! walk over
//! the *lanes* of `X`, its contiguous direction (the columns for Fortran
//! order, the rows for C order), with two kernels ([`Product`]): a dot
//! product along every lane, or the sum of the lanes across them, four lanes
//! at a time. `matvec` on rows is `transpose_matvec` on columns and the other
//! way round, and the sums of squares are `transpose_matvec` with squared
//! entries. Lanes
//! whose entries are a contiguous range are read as slices by the SIMD
//! kernels ([`dot_lanes`], [`axpy_lanes`]), others entry by entry
//! ([`dot_lanes_at`], [`axpy_lanes_at`]) with the same arithmetic per lane.
//!
//! The walk is cut into blocks along the longer direction of the lanes and
//! the blocks split between the threads; where the blocks all add to the same
//! result, the workers' partial results are summed in worker order. Small
//! products run on one thread, since starting the threads would cost more
//! than the product.

use std::iter::StepBy;
use std::ops::Range;

use ndarray::{s, Array2, ArrayView2, ArrayViewMut2, Axis};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use super::{
    axpy_lanes, axpy_lanes_at, dot_lanes, dot_lanes_at, for_each, mirror_lower_triangle,
    partial_sums, unzip, Blocks, Center, Centered, Float, Index, IndexBlock, IndexError, Selection,
    SimdFloat,
};

// ---------------------------------------------------------------------------
// Sandwich: block sizes
// ---------------------------------------------------------------------------

/// Selected rows of `X` per block: the length of a panel column.
const X_ROW_BLOCK: usize = 512;

/// Rows of `out` per block: the `L` columns that one task multiplies with
/// the `R` columns of a column block (32 columns of 512 rows are 128 KiB of
/// float64).
const OUT_ROW_BLOCK: usize = 32;

/// Columns of `out` per block: the `R` columns that the tasks of one step
/// share (512 columns of 512 rows are 2 MiB of float64). A multiple of
/// [`OUT_ROW_BLOCK`], so that every column block starts at a row block.
const OUT_COL_BLOCK: usize = 16 * OUT_ROW_BLOCK;
const _: () = assert!(OUT_COL_BLOCK.is_multiple_of(OUT_ROW_BLOCK));

/// Columns of `out` that a row block sweeps before it returns to its first
/// row: the `R` columns of a sweep are reused for every row of tiles.
/// Sweeping a whole column block was 4-9% slower on `100000 x 600` at 12
/// threads, where every worker has its own `R` panel.
const SWEEP_COLS: usize = 128;

/// A sandwich of at most this many terms (rows of `X` times entries of the
/// lower triangle of `out`) runs on one thread: waking the threads of an
/// idle pool costs what this much work takes on one thread.
///
/// That cost depends on the machine. Measured with calls 0.3 ms apart
/// (medians, one thread against all): on an Apple M-series with 12 threads
/// it is about 0.1 ms, `20000 x 10` (1.1M terms) took 103 us against 130
/// and `2000 x 50` (2.6M) 129 against 90. On a Xeon with 16 threads whose
/// idle cores drop into C6 (190 us to wake) it is 0.3-0.9 ms, and one
/// thread still won at 6M terms (`5000 x 50`, 357 us against 504); with C6
/// disabled that machine broke even near 1M terms. The value is where the
/// first machine breaks even, so the second gives up to 0.3 ms on products
/// between this and about 10M terms.
const PARALLEL_MIN_TERMS: usize = 2_000_000;

// ---------------------------------------------------------------------------
// Sandwich: the register tile
// ---------------------------------------------------------------------------

/// The micro-kernel: the `IB x JB` dot products `l[ir] . r[jr]` of columns
/// that all have the same length.
///
/// A panel column is a lane, and this is the lanes-by-lanes form of
/// [`dot_lanes`], which takes lanes against one vector. The two stay
/// separate kernels: the panels are centered when they are packed, so the
/// tile has no center to subtract, and it keeps one accumulator per
/// product where `dot_lanes` keeps two per lane, because its `IB * JB`
/// independent sums already cover the latency of the multiply-add.
///
/// `acc` is an `IB x JB` array of vector registers; the main loop loads one
/// vector of each of the `IB + JB` columns per step and issues `IB * JB`
/// fused multiply-adds (24 for the 4x6 tile, on 10 loads). The vectors are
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

/// Whether an `IB x JB` tile fits the vector registers of the instruction set
/// `S`: its `IB * JB` accumulators and the `JB` vectors of `R` of a step,
/// with a register left for one vector of `L` at a time.
///
/// NEON and AVX-512 have 32 registers, which take a tile of 4 rows and 6
/// columns. On NEON that tile was 3-7% faster than the 4x4 one on sandwiches
/// of 100 to 2000 columns, at one thread and at 12, and level with it on
/// narrower ones: the 4x4 tile already keeps the multiply-add units busy,
/// and the wider one needs fewer loads per multiply-add (24 on 10 loads
/// against 16 on 8). Six rows by four columns and 5x5 fit as well and
/// gained nothing.
///
/// AVX2 and SSE have 16 registers, where not even the 4x4 tile fits:
/// compiled for AVX2, its loop kept 6 of the 16 accumulators on the stack
/// (44 instructions with 12 stack moves per step), against none for the 4x3
/// tile (23 instructions).
///
/// Every entry of the result has its own accumulator, so the shape of the
/// tile does not change the result.
#[inline(always)]
const fn tile_fits<S: Simd>(ib: usize, jb: usize) -> bool {
    ib * jb + jb < S::REGISTER_COUNT
}

/// The starts of the whole steps of `width` indices that fit in `range`
/// (register tiles, or groups of lanes), and the rest of the range, which
/// is left for narrower steps.
#[inline(always)]
fn whole_steps(range: Range<usize>, width: usize) -> (StepBy<Range<usize>>, Range<usize>) {
    let end = range.start + range.len() / width * width;
    ((range.start..end).step_by(width), end..range.end.max(end))
}

/// One block of the sandwich: `out[i, j] += l[i] . r[j]` for the entries of
/// `out` at or below the diagonal, which passes through column `diag` of its
/// row 0. `out` has a row per column of `l` and a column per column of `r`.
/// The block is walked [`SWEEP_COLS`] columns at a time, each stretch
/// covered with the largest register tiles that fit (4, 2 or 1 rows of up
/// to 6 columns).
///
/// This is the operation that `pulp` dispatches to the instruction set
/// detected at run time. Everything below the dispatch is
/// `#[inline(always)]`, so the tiles are compiled once per instruction set
/// with that set's vector width and FMA.
struct TriangleBlock<'a, F> {
    l: &'a [&'a [F]],
    r: &'a [&'a [F]],
    out: ArrayViewMut2<'a, F>,
    diag: usize,
}

impl<F: SimdFloat> WithSimd for TriangleBlock<'_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(mut self, simd: S) {
        for cols in Blocks::new(0..self.r.len(), SWEEP_COLS).iter() {
            let rows = 0..self.l.len();
            let rows = self.tile_rows::<S, 4>(simd, rows, cols.clone());
            let rows = self.tile_rows::<S, 2>(simd, rows, cols.clone());
            self.tile_rows::<S, 1>(simd, rows, cols);
        }
    }
}

impl<F: SimdFloat> TriangleBlock<'_, F> {
    /// The rows `rows` of the columns `cols` of the block in tiles `IB` rows
    /// high, each row of tiles in the widest tiles that fit the columns and
    /// the registers ([`tile_fits`]); returns the rows that are left over. Only the lower triangle is computed: the
    /// sweep over the columns of the rows `i..i + IB` stops at the end of
    /// the tile that holds their diagonal entries.
    #[inline(always)]
    fn tile_rows<S: Simd, const IB: usize>(
        &mut self,
        simd: S,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Range<usize> {
        // The ladder below falls back to a 3-wide tile without asking.
        const {
            assert!(
                tile_fits::<S>(IB, 3),
                "a 3-wide tile fits every instruction set"
            )
        };
        let (tiled, rest) = whole_steps(rows, IB);
        for i in tiled {
            let cols = cols.start..cols.end.min(self.diag + i + IB);
            // From the widest tile that fits the registers down to one
            // column.
            let cols = if tile_fits::<S>(IB, 6) {
                self.tile_cols::<S, IB, 6>(simd, i, cols)
            } else {
                cols
            };
            let cols = if tile_fits::<S>(IB, 4) {
                self.tile_cols::<S, IB, 4>(simd, i, cols)
            } else {
                self.tile_cols::<S, IB, 3>(simd, i, cols)
            };
            let cols = self.tile_cols::<S, IB, 2>(simd, i, cols);
            self.tile_cols::<S, IB, 1>(simd, i, cols);
        }
        rest
    }

    /// The rows `i..i + IB` of the columns `cols` of the block in tiles `JB`
    /// columns wide; returns the columns that are left over.
    #[inline(always)]
    fn tile_cols<S: Simd, const IB: usize, const JB: usize>(
        &mut self,
        simd: S,
        i: usize,
        cols: Range<usize>,
    ) -> Range<usize> {
        let l: [&[F]; IB] = std::array::from_fn(|ir| self.l[i + ir]);
        let (tiled, rest) = whole_steps(cols, JB);
        for j in tiled {
            let r: [&[F]; JB] = std::array::from_fn(|jr| self.r[j + jr]);
            let sums = dot_tile(simd, l, r);
            for (ir, sums) in sums.iter().enumerate() {
                for (jr, &sum) in sums.iter().enumerate() {
                    self.out[[i + ir, j + jr]] += sum;
                }
            }
        }
        rest
    }
}

// ---------------------------------------------------------------------------
// Sandwich: the panels and the block walk
// ---------------------------------------------------------------------------

/// The operands of the sandwich product and its block plan: the blocks of
/// the selected rows of `X`, the column blocks of `out` and, for each
/// column block, the row blocks of `out` from the diagonal down.
///
/// (`'x` is the lifetime of the view of `X`, `'a` that of the other arrays:
/// views are invariant in their lifetime, so the two cannot be merged.)
#[derive(Clone, Copy)]
struct Sandwich<'x, 'a, F> {
    x: Centered<'x, F>,
    d: &'a [F],
    rows: Selection<'a>,
    cols: Selection<'a>,
    n_cols: usize,
    x_row_blocks: Blocks,
    out_col_blocks: Blocks,
}

/// Which level of the sandwich walk the threads split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Split {
    /// The blocks of rows of `X`, for a tall and narrow `X`: every worker
    /// takes a static share of them ([`Blocks::part`]) and walks the rest
    /// of the plan alone, with its own panels and into its own copy of
    /// `out`; the copies are summed in worker order ([`partial_sums`]).
    XRows,
    /// The blocks of rows of `out`: one walk, in which the columns of the
    /// panels are packed in parallel and the row blocks of each step, which
    /// own disjoint rows of `out`, are split between the threads.
    OutRows,
}

impl Split {
    /// Which level `threads` threads split in a sandwich of `n_rows`
    /// selected rows and `n_cols` selected columns.
    ///
    /// Splitting the rows of `X` needs no coordination inside the walk and
    /// is the faster of the two wherever it can use the threads; splitting
    /// the rows of `out` forks and joins three times per step. Measured on
    /// 12 threads, the rows of `X` were 3.6x faster on `2000 x 100`, 1.6x
    /// on `4000 x 300` and 1.2x on `8000 x 600`. Two things speak against
    /// it. Every worker needs its own copy of `out`, so the copies together
    /// should not be more than twice the part of `X` that is read: with
    /// more than that the two were level or the rows of `out` ahead (1.15x
    /// on `4000 x 2000`); up to it the rows of `X` were level on that
    /// machine and ahead on a Xeon with 16 threads (2.3x on `8000 x 600`,
    /// 1.2x on `6000 x 1000`). And there must be enough blocks of rows of `X` for
    /// the threads, compared with what the rows of `out` offer: with two
    /// blocks the rows of `out` were 2x faster (`1000 x 400`).
    fn new(n_rows: usize, n_cols: usize, threads: usize) -> Self {
        let x_blocks = n_rows.div_ceil(X_ROW_BLOCK);
        let out_blocks = n_cols.div_ceil(OUT_ROW_BLOCK);
        let workers = x_blocks.min(threads);
        let copies_fit = workers * n_cols <= 2 * n_rows;
        let enough_blocks = 2 * x_blocks >= out_blocks.min(threads);
        if threads == 1 || (copies_fit && enough_blocks) {
            Split::XRows
        } else {
            Split::OutRows
        }
    }
}

/// Packs `n_cols` panel columns of `len` entries into `buf`, column `j`
/// with `pack(j, column)`, in parallel if asked, and returns the columns.
fn pack_columns<F: Float>(
    buf: &mut [F],
    len: usize,
    n_cols: usize,
    parallel: bool,
    pack: impl Fn(usize, &mut [F]) + Sync + Send,
) -> Vec<&[F]> {
    let buf = &mut buf[..n_cols * len];
    let columns = buf.par_chunks_mut(len).enumerate();
    for_each(columns, parallel, |(j, column)| pack(j, column));
    buf.chunks(len).collect()
}

impl<F: SimdFloat> Sandwich<'_, '_, F> {
    /// Whether the columns of a row block can be read from `X` in place:
    /// they are contiguous, complete and not centered.
    ///
    /// A centered product cannot borrow its `L` columns, since they differ
    /// from `X` by the center, so it packs them and pays a second pass over
    /// the packed data for `R`: 20-40% on narrow Fortran-ordered matrices on
    /// the one machine this was measured on, nothing on wide ones.
    /// Subtracting the center inside the register tile instead would let
    /// narrow centered products borrow too, but it costs 4-15% on wide ones
    /// and so needs a threshold on the number of columns, which was only
    /// measured on one Apple Silicon machine. It was left out; there may be
    /// gains there once there are timings on x86.
    fn reads_x_in_place(&self) -> bool {
        matches!(self.rows, Selection::All) && self.x.center.is_none() && self.x.col_contiguous()
    }

    /// The walk of the sandwich over the blocks `x_row_blocks` of rows of
    /// `X` (all of them, or one worker's share), accumulating into the
    /// lower triangle of `out`; with `parallel`, the panels are packed and
    /// the row blocks of `out` walked by rayon's threads ([`Split::OutRows`]).
    ///
    /// For each block of rows of `X`, the selected columns of `X - center`
    /// over those rows are made contiguous (`l`: packed, or borrowed from
    /// `X` where it holds them like that already). Then, for each column
    /// block of `out`, its columns of `l` times `d` are packed (`r`), and
    /// every row block of `out` from the diagonal down adds the products of
    /// its columns of `l` with `r` to its part of `out`
    /// ([`TriangleBlock`]). An entry of `out` gets the contributions of the
    /// blocks of rows of `X` in order, whatever the split.
    fn walk(
        &self,
        arch: Arch,
        x_row_blocks: Blocks,
        parallel: bool,
        mut out: ArrayViewMut2<'_, F>,
    ) {
        let Self { x, d, n_cols, .. } = *self;
        let cols = IndexBlock::new(self.cols, 0..n_cols);
        let in_place = self.reads_x_in_place();
        let max_len = x_row_blocks.step().min(x_row_blocks.len_indices());
        let mut l_buf = vec![F::default(); if in_place { 0 } else { n_cols * max_len }];
        let mut r_buf = vec![F::default(); self.out_col_blocks.step().min(n_cols) * max_len];
        let mut d_buf = Vec::new();
        for x_rows in x_row_blocks.iter() {
            let len = x_rows.len();
            let rows = IndexBlock::new(self.rows, x_rows.clone());
            // The columns as a slice of slices, which a packed panel and
            // one borrowed from `X` both are: a pointer per column for a
            // block of up to `X_ROW_BLOCK` entries of it.
            let l: Vec<&[F]> = if in_place {
                let column = |j: usize| &x.column_slice(cols.get(j))[x_rows.clone()];
                (0..n_cols).map(column).collect()
            } else {
                pack_columns(&mut l_buf, len, n_cols, parallel, |j, column| {
                    x.pack_column(cols.get(j), &rows, column)
                })
            };
            let d = rows.gather(d, &mut d_buf);
            for out_cols in self.out_col_blocks.iter() {
                let r = pack_columns(&mut r_buf, len, out_cols.len(), parallel, |j, column| {
                    for ((r, &l), &d) in column.iter_mut().zip(l[out_cols.start + j]).zip(d) {
                        *r = d * l;
                    }
                });
                // The row blocks of `out` from the diagonal block of the
                // column block down (a column block starts at a row block)
                // own consecutive slices of its columns, from row
                // `out_cols.start` on.
                let mut out = out.slice_mut(s![out_cols.start.., out_cols.clone()]);
                let out_blocks = out.axis_chunks_iter_mut(Axis(0), OUT_ROW_BLOCK);
                let out_row_blocks = Blocks::new(out_cols.start..n_cols, OUT_ROW_BLOCK).par_iter();
                for_each(
                    out_row_blocks.zip(out_blocks),
                    parallel,
                    |(out_rows, out)| {
                        arch.dispatch(TriangleBlock {
                            l: &l[out_rows.clone()],
                            r: &r,
                            out,
                            diag: out_rows.start - out_cols.start,
                        })
                    },
                );
            }
        }
    }
}

/// `(X - center)[rows, cols].T @ diag(d[rows]) @ (X - center)[rows, cols]`,
/// a square matrix with a row per selected column. `d` has an entry per row
/// of `X`. An index outside `X` is an error.
pub fn sandwich<F: SimdFloat>(
    x: Centered<'_, F>,
    d: &[F],
    rows: Selection<'_>,
    cols: Selection<'_>,
) -> Result<Array2<F>, IndexError> {
    assert_eq!(d.len(), x.nrows(), "d has an entry per row of X");
    rows.check(x.nrows(), "row")?;
    cols.check(x.ncols(), "column")?;
    let (n_rows, n_cols) = (rows.len(x.nrows()), cols.len(x.ncols()));
    let mut out = Array2::from_elem((n_cols, n_cols), F::default());
    if n_rows == 0 || n_cols == 0 {
        return Ok(out);
    }
    let plan = Sandwich {
        x,
        d,
        rows,
        cols,
        n_cols,
        x_row_blocks: Blocks::new(0..n_rows, X_ROW_BLOCK),
        out_col_blocks: Blocks::new(0..n_cols, OUT_COL_BLOCK),
    };
    let terms = n_rows.saturating_mul(n_cols * (n_cols + 1) / 2);
    let threads = if terms > PARALLEL_MIN_TERMS {
        rayon::current_num_threads()
    } else {
        1
    };
    // With `XRows` the workers split the rows of `X`, each sums their terms
    // into a partial result, and the partials are added up. With `OutRows`
    // there is one worker over all the rows, and `walk` splits the rows of
    // the result between the threads instead.
    let split = Split::new(n_rows, n_cols, threads);
    let n_workers = match split {
        Split::XRows => plan.x_row_blocks.len().min(threads),
        Split::OutRows => 1,
    };
    let arch = Arch::new();
    let entries = out.as_slice_mut().expect("a new array is contiguous");
    partial_sums(n_workers, entries, |w, partial| {
        let x_row_blocks = plan.x_row_blocks.part(w, n_workers);
        let partial =
            ArrayViewMut2::from_shape((n_cols, n_cols), partial).expect("a partial is square");
        plan.walk(arch, x_row_blocks, split == Split::OutRows, partial)
    });
    mirror_lower_triangle(out.view_mut());
    Ok(out)
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

/// Products of more entries than this run in parallel; below, waking the
/// threads costs more than the product. Measured with calls 0.3 ms apart
/// (medians, one thread against all) on an Apple M-series with 12 threads:
/// a product of 500 000 entries took 60-150 us against 110-160 us in
/// parallel, one of a million 120-160 us against 110-180 us, one of two
/// million 270-470 us against 190-260 us. A Xeon with 16 threads whose idle
/// cores drop into C6 breaks even at the same size: 170 us against 270-960
/// us for 500 000 entries, 310 against 160-320 for a million, 630 against
/// 350 for two million (with C6 disabled it wins from 500 000 on).
const PARALLEL_MIN_WORK: usize = 1_000_000;

/// Entries per block when a product walks its lanes in blocks of entries:
/// short enough for the block of the vector that the lanes share to stay in
/// the first-level cache, long enough for few lane switches.
const ENTRY_BLOCK: usize = 4096;

/// Lanes per block when a product walks blocks of lanes, at most; a parallel
/// product on few lanes uses shorter blocks, several per thread.
const LANE_BLOCK: usize = 1024;

/// The centers of the lanes of a product, decided once from the layout of
/// `X` ([`Product::new`]) and turned into a function from a lane to its
/// [`Center`] where the block is dispatched ([`LaneBlock`]).
#[derive(Clone, Copy)]
enum LaneCenters<'a, F> {
    /// The lanes are columns of `X`: one number per lane, zero without a
    /// center.
    PerLane(Option<&'a [F]>),
    /// The lanes are rows of `X`: one number per entry, the same in every
    /// lane.
    PerEntry(&'a [F]),
    /// The lanes are rows of `X`, and there is no center.
    Uncentered,
}

/// What a product does with its lanes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reduce {
    /// A dot product of every lane with the vector: one number per lane.
    AlongLanes,
    /// The sum of the lanes, each times its entry of the vector: one number
    /// per entry.
    AcrossLanes,
}

/// One block of a matrix-vector product, in terms of the lanes of `X`: its
/// lanes `lanes`, of which it reads the entries `entries`, are reduced as
/// the product says, with the centered entries squared first if `square`, and
/// the result is added to `res`.
///
/// This is the operation `pulp` dispatches to the instruction set detected
/// at run time.
struct LaneBlock<'p, 'x, 'a, F> {
    product: &'p Product<'x, 'a, F>,
    lanes: IndexBlock<'a>,
    entries: IndexBlock<'a>,
    square: bool,
    res: &'p mut [F],
}

impl<F: SimdFloat> WithSimd for LaneBlock<'_, '_, '_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(mut self, simd: S) {
        match self.product.centers {
            LaneCenters::PerLane(centers) => {
                self.sweep(simd, move |lane| centers.map_or(F::default(), |c| c[lane]))
            }
            LaneCenters::PerEntry(centers) => self.sweep(simd, move |_| centers),
            LaneCenters::Uncentered => self.sweep(simd, |_| ()),
        }
    }
}

impl<F: SimdFloat> LaneBlock<'_, '_, '_, F> {
    /// The lanes of the block, `center_of(lane)` giving the center of a lane.
    /// This is where what the block computes becomes the compile-time
    /// parameters of the kernels, so that each kernel is compiled once per
    /// kind of center and per product.
    #[inline(always)]
    fn sweep<S: Simd, C: Center<F>>(&mut self, simd: S, center_of: impl Fn(usize) -> C + Copy) {
        match (self.product.reduce, self.square) {
            (Reduce::AlongLanes, false) => self.sweep_all::<S, C, true, false>(simd, center_of),
            (Reduce::AlongLanes, true) => self.sweep_all::<S, C, true, true>(simd, center_of),
            (Reduce::AcrossLanes, false) => self.sweep_all::<S, C, false, false>(simd, center_of),
            (Reduce::AcrossLanes, true) => self.sweep_all::<S, C, false, true>(simd, center_of),
        }
    }

    /// The lanes of the block, four at a time and then one by one: their
    /// dot products if `DOT`, their sum across otherwise, with the centered
    /// entries squared if `SQUARE`.
    #[inline(always)]
    fn sweep_all<S: Simd, C: Center<F>, const DOT: bool, const SQUARE: bool>(
        &mut self,
        simd: S,
        center_of: impl Fn(usize) -> C + Copy,
    ) {
        let all = 0..self.lanes.len();
        let rest = self.sweep_by::<S, C, 4, DOT, SQUARE>(simd, center_of, all);
        self.sweep_by::<S, C, 1, DOT, SQUARE>(simd, center_of, rest);
    }

    /// The lanes at `positions` of the block, `N` at a time; returns the
    /// positions that are left over.
    ///
    /// Lanes whose entries are a contiguous range in `X` are read as slices
    /// by the SIMD kernels; otherwise (a selection of entries, or a view
    /// with a stride in both directions) entry by entry, with the same
    /// arithmetic per lane. `v` is indexed like `X`: by entry for the dot
    /// products, by lane for the sums across.
    #[inline(always)]
    fn sweep_by<S: Simd, C: Center<F>, const N: usize, const DOT: bool, const SQUARE: bool>(
        &mut self,
        simd: S,
        center_of: impl Fn(usize) -> C + Copy,
        positions: Range<usize>,
    ) -> Range<usize> {
        let (a, v) = (self.product.a, self.product.v);
        let (lanes, entries, res) = (&self.lanes, &self.entries, &mut *self.res);
        let (groups, rest) = whole_steps(positions, N);
        for p in groups {
            let ids: [usize; N] = std::array::from_fn(|t| lanes.get(p + t));
            let x = ids.map(|lane| a.index_axis_move(Axis(1), lane));
            let c = ids.map(center_of);
            // The entries as slices, where they are a contiguous range in `X`
            // (the lanes all have the same stride).
            let slices = match entries {
                IndexBlock::Range(e) if x[0].to_slice().is_some() => {
                    let x = x.map(|x| &x.to_slice().expect("lanes have one stride")[e.clone()]);
                    Some((x, c.map(|c| c.slice(e.clone())), e.clone()))
                }
                _ => None,
            };
            let selected = |e: &i32| e.as_usize();
            if DOT {
                let sums = match (slices, entries) {
                    (Some((x, c, e)), _) => dot_lanes::<S, F, _, N, SQUARE>(simd, x, c, &v[e]),
                    (None, IndexBlock::Range(e)) => {
                        dot_lanes_at::<F, _, N, SQUARE>(x, e.clone(), c, v)
                    }
                    (None, IndexBlock::Selected(e)) => {
                        dot_lanes_at::<F, _, N, SQUARE>(x, e.iter().map(selected), c, v)
                    }
                };
                for (res, sum) in res[p..p + N].iter_mut().zip(sums) {
                    *res += sum;
                }
            } else {
                let w = ids.map(|lane| v[lane]);
                match (slices, entries) {
                    (Some((x, c, _)), _) => axpy_lanes::<S, F, _, N, SQUARE>(simd, x, c, w, res),
                    (None, IndexBlock::Range(e)) => {
                        axpy_lanes_at::<F, _, N, SQUARE>(x, e.clone(), c, w, res)
                    }
                    (None, IndexBlock::Selected(e)) => {
                        axpy_lanes_at::<F, _, N, SQUARE>(x, e.iter().map(selected), c, w, res)
                    }
                }
            }
        }
        rest
    }
}

/// Which way a product is cut into blocks, and with them split between the
/// threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockAxis {
    /// Blocks of lanes, each read whole.
    Lanes,
    /// Blocks of entries, of every lane.
    Entries,
}

impl BlockAxis {
    /// The axis along which `threads` threads split a product of `n_lanes`
    /// lanes of `n_entries` entries that is reduced as `reduce` says.
    ///
    /// Along one axis the blocks own disjoint parts of the result: the
    /// entries when the lanes are added up, the lanes when each is reduced
    /// to a dot product. Along the other axis every worker accumulates into
    /// a copy of the whole result. The owning axis is used unless the other
    /// one has far more blocks to offer, and how far depends on what the
    /// copies cost.
    ///
    /// Adding lanes up in blocks of lanes costs a copy of a result as long
    /// as a lane per worker and three passes over it per block, so the
    /// entries are split from two blocks of them on, unless there are more
    /// than 32 times as many groups of four lanes. Measured in parallel
    /// against the blocks of lanes: 2.5-6.8x faster on `45000 x 12` to
    /// `50000 x 100` on a Xeon with 16 threads (where the blocks of lanes
    /// were slower than one thread) and 1.4-2.7x on an Apple M-series with
    /// 12; from `10000 x 500` (3 blocks of entries, 125 groups) on, the
    /// lanes were up to 2x ahead on the Xeon.
    ///
    /// Reducing lanes in blocks of entries only costs a copy of a result
    /// with an entry per lane, so there the lanes are split unless there
    /// are more than twice as many blocks of entries as groups of lanes:
    /// the entries were 1.5-2.8x faster on 10 to 16 lanes of 40 000 to
    /// 200 000 entries, the lanes 1.2-3.5x on 48 to 400 lanes of 8000 to
    /// 100 000. Very long lanes are where the machines disagree
    /// (`1000000 x 40`: the entries 1.5x ahead on the Xeon, the lanes 1.2x
    /// on the M-series).
    ///
    /// One thread walks blocks of entries wherever a lane has a block of
    /// them, which keeps the block of the vector that the lanes share in
    /// the first-level cache.
    fn new(reduce: Reduce, n_lanes: usize, n_entries: usize, threads: usize) -> Self {
        let entry_blocks = n_entries.div_ceil(ENTRY_BLOCK);
        let lane_groups = n_lanes.div_ceil(4);
        let entries = if threads == 1 {
            n_entries >= ENTRY_BLOCK
        } else {
            match reduce {
                Reduce::AcrossLanes => entry_blocks >= 2 && 32 * entry_blocks >= lane_groups,
                Reduce::AlongLanes => entry_blocks > 2 * lane_groups,
            }
        };
        if entries {
            BlockAxis::Entries
        } else {
            BlockAxis::Lanes
        }
    }
}

/// What a product has a number for: every row of `X`, as `matvec`, or every
/// column, as `transpose_matvec`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Per {
    Row,
    Column,
}

/// A matrix-vector product with `X - center`, set up along the lanes of
/// `X`: its columns if they are contiguous, its rows otherwise.
///
/// In terms of lanes there are only two products. Along the lanes, every
/// lane is reduced to a dot product with the vector: that is
/// `transpose_matvec` when
/// the lanes are columns and `matvec` when they are rows. Across them, the
/// lanes are added up, each times its entry of the vector: `matvec` for
/// columns, `transpose_matvec` for rows. Both take four lanes at a time, so that one
/// pass over the vector they share serves four lanes.
///
/// Either product can be cut into blocks along either axis, and
/// [`BlockAxis::new`] picks one from the shape and the product: along one
/// axis the blocks own disjoint parts of the result (the lanes of the dot
/// products, the entries of the sum across), along the other they all add
/// to the whole of it.
///
/// (`'x` is the lifetime of the view of `X`, `'a` that of the other arrays:
/// views are invariant in their lifetime, so the two cannot be merged.)
#[derive(Clone, Copy)]
struct Product<'x, 'a, F> {
    /// `X`, or its transpose when the rows of `X` are its lanes: the lanes
    /// are the columns of this view.
    a: ArrayView2<'x, F>,
    centers: LaneCenters<'x, F>,
    v: &'a [F],
    /// The selected lanes and the selected entries of each (`None` for
    /// all), and how many they are.
    lanes: Selection<'a>,
    entries: Selection<'a>,
    n_lanes: usize,
    n_entries: usize,
    /// How the lanes are reduced.
    reduce: Reduce,
    /// The blocks, of the selected lanes or of the selected entries.
    axis: BlockAxis,
    blocks: Blocks,
    /// The number of threads to use: one when the product is small.
    n_workers: usize,
}

impl<'x, 'a, F: SimdFloat> Product<'x, 'a, F> {
    fn new(
        x: Centered<'x, F>,
        v: &'a [F],
        rows: Selection<'a>,
        cols: Selection<'a>,
        per: Per,
    ) -> Self {
        let lanes_are_columns = x.col_contiguous();
        // A number per lane is a dot product along it; a number per entry
        // is the sum across the lanes.
        let reduce = if lanes_are_columns == (per == Per::Column) {
            Reduce::AlongLanes
        } else {
            Reduce::AcrossLanes
        };
        let (n_rows, n_cols) = (rows.len(x.nrows()), cols.len(x.ncols()));
        let (a, lanes, entries, n_lanes, n_entries) = if lanes_are_columns {
            (x.x, cols, rows, n_cols, n_rows)
        } else {
            (x.x.reversed_axes(), rows, cols, n_rows, n_cols)
        };
        let centers = match (lanes_are_columns, x.center) {
            (true, center) => LaneCenters::PerLane(center),
            (false, Some(center)) => LaneCenters::PerEntry(center),
            (false, None) => LaneCenters::Uncentered,
        };
        let threads = if n_rows * n_cols > PARALLEL_MIN_WORK {
            rayon::current_num_threads()
        } else {
            1
        };
        let axis = BlockAxis::new(reduce, n_lanes, n_entries, threads);
        let blocks = match axis {
            BlockAxis::Entries => Blocks::new(0..n_entries, ENTRY_BLOCK),
            BlockAxis::Lanes => {
                // Several blocks per thread, each a whole number of groups
                // of four lanes, so that the grouping does not depend on
                // the number of threads.
                let per_thread = if threads > 1 { 4 * threads } else { 1 };
                let step = n_lanes.div_ceil(per_thread).next_multiple_of(4);
                Blocks::new(0..n_lanes, step.clamp(4, LANE_BLOCK))
            }
        };
        Self {
            a,
            centers,
            v,
            lanes,
            entries,
            n_lanes,
            n_entries,
            reduce,
            axis,
            blocks,
            n_workers: blocks.len().clamp(1, threads),
        }
    }

    /// The product, with the centered entries squared first if `square`.
    /// It is added to `out`, which has an entry per selected lane or per
    /// selected entry.
    fn run(&self, square: bool, out: &mut [F]) {
        let reduce = self.reduce;
        let arch = Arch::new();
        let block = |block: Range<usize>, res: &mut [F]| {
            let (lanes, entries) = match self.axis {
                BlockAxis::Lanes => (block, 0..self.n_entries),
                BlockAxis::Entries => (0..self.n_lanes, block),
            };
            arch.dispatch(LaneBlock {
                product: self,
                lanes: IndexBlock::new(self.lanes, lanes),
                entries: IndexBlock::new(self.entries, entries),
                square,
                res,
            })
        };
        let n_workers = self.n_workers;
        let along_lanes = reduce == Reduce::AlongLanes;
        if along_lanes == (self.axis == BlockAxis::Lanes) {
            // Every block owns its slice of `out`: the blocks are simply
            // split between the threads.
            let blocks = self.blocks.par_iter();
            let out_blocks = out.par_chunks_mut(self.blocks.step());
            for_each(blocks.zip(out_blocks), n_workers > 1, |(b, out)| {
                block(b, out)
            });
        } else {
            // Every block adds to the whole of `out`: the blocks are split
            // statically between the workers, each accumulating into its
            // own copy of `out`.
            partial_sums(n_workers, out, |w, out| {
                let blocks = self.blocks.part(w, n_workers);
                if along_lanes {
                    // A block adds one finished dot product per lane.
                    blocks.iter().for_each(|b| block(b, out));
                    return;
                }
                // The lanes of a block are summed into a buffer of their
                // own first, and the buffers are then added up. Adding lane
                // after lane straight into `out` puts a million terms into
                // one float32 accumulator per entry, with a measured
                // relative error of 2e-4 (a million rows of positive data
                // in C order, 2e-3 for four million) where the two levels
                // give 5e-7.
                let mut local = vec![F::default(); out.len()];
                for b in blocks.iter() {
                    local.fill(F::default());
                    block(b, &mut local);
                    for (o, &l) in out.iter_mut().zip(&local) {
                        *o += l;
                    }
                }
            });
        }
    }
}

/// `out[rows] += (X - center)[rows, cols] @ v[cols]`; `out` has an entry
/// per row of `X` and `v` an entry per column. The entries of `out` for
/// rows that are not selected are left as they are. An index outside `X` is
/// an error.
pub fn matvec<F: SimdFloat>(
    x: Centered<'_, F>,
    v: &[F],
    rows: Selection<'_>,
    cols: Selection<'_>,
    out: &mut [F],
) -> Result<(), IndexError> {
    assert_eq!(v.len(), x.ncols(), "v has an entry per column of X");
    assert_eq!(out.len(), x.nrows(), "out has an entry per row of X");
    add_product(x, v, rows, cols, Per::Row, out)
}

/// `out[cols] += (X - center)[rows, cols].T @ v[rows]`; `out` has an entry
/// per column of `X` and `v` an entry per row. The entries of `out` for
/// columns that are not selected are left as they are. An index outside `X`
/// is an error.
pub fn transpose_matvec<F: SimdFloat>(
    x: Centered<'_, F>,
    v: &[F],
    rows: Selection<'_>,
    cols: Selection<'_>,
    out: &mut [F],
) -> Result<(), IndexError> {
    assert_eq!(v.len(), x.nrows(), "v has an entry per row of X");
    assert_eq!(out.len(), x.ncols(), "out has an entry per column of X");
    add_product(x, v, rows, cols, Per::Column, out)
}

/// The body of [`matvec`] (`per` a row) and [`transpose_matvec`] (`per` a
/// column), once the lengths are checked.
fn add_product<F: SimdFloat>(
    x: Centered<'_, F>,
    v: &[F],
    rows: Selection<'_>,
    cols: Selection<'_>,
    per: Per,
    out: &mut [F],
) -> Result<(), IndexError> {
    rows.check(x.nrows(), "row")?;
    cols.check(x.ncols(), "column")?;
    let selection = match per {
        Per::Row => rows,
        Per::Column => cols,
    };
    let product = Product::new(x, v, rows, cols, per);
    add_at(selection, out, |out| product.run(false, out));
    Ok(())
}

/// Lets `product` add its result, which has an entry per selected entry of
/// an axis, to the entries of `out` that `selection` lists: to `out` itself
/// for a selection of everything, by way of a buffer otherwise.
fn add_at<F: Float>(selection: Selection<'_>, out: &mut [F], product: impl FnOnce(&mut [F])) {
    match selection {
        Selection::All => product(out),
        Selection::Subset(indices) => {
            let mut selected = vec![F::default(); indices.len()];
            product(&mut selected);
            for (&i, value) in indices.iter().zip(selected) {
                out[i.as_usize()] += value;
            }
        }
    }
}

/// `out[j] += sum_i weights[i] * (X[i, j] - shift[j])**2`, with `shift` the
/// center of `x`; `out` has an entry per column of `X`, `weights` an entry
/// per row. This is `transpose_matvec` with the centered entries
/// squared.
pub fn weighted_square_sums<F: SimdFloat>(x: Centered<'_, F>, weights: &[F], out: &mut [F]) {
    assert_eq!(
        weights.len(),
        x.nrows(),
        "weights has an entry per row of X"
    );
    let product = Product::new(x, weights, Selection::All, Selection::All, Per::Column);
    product.run(true, out)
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
        let mu = |j: usize| center.map_or(0.0, |c| c[j]);
        // The selected rows of the centered columns, gathered once.
        let columns: Vec<Vec<f64>> = cols
            .iter()
            .map(|&j| {
                let j = j as usize;
                rows.iter().map(|&k| x[[k as usize, j]] - mu(j)).collect()
            })
            .collect();
        let d: Vec<f64> = rows.iter().map(|&k| d[k as usize]).collect();
        let mut out = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let terms = columns[i].iter().zip(&columns[j]).zip(&d);
                let sum = terms.map(|((&a, &b), &d)| d * a * b).sum();
                (out[i * m + j], out[j * m + i]) = (sum, sum);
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

    /// What a product added to the selected entries of an output that was
    /// all ones; checks that it left the other entries alone.
    fn added(out: &[f64], selection: Option<&[i32]>, expected: &[f64]) -> Vec<f64> {
        let Some(selection) = selection else {
            return out.iter().map(|&o| o - 1.0).collect();
        };
        assert_eq!(selection.len(), expected.len());
        let mut untouched = out.to_vec();
        for &i in selection {
            untouched[i as usize] = 1.0;
        }
        assert!(
            untouched.iter().all(|&o| o == 1.0),
            "wrote outside the selection"
        );
        selection.iter().map(|&i| out[i as usize] - 1.0).collect()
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
        // (n, m): a tall shape that splits the rows of `X`, one that splits
        // the rows of `out`, odd sizes that exercise the 2x2 and 1x1
        // remainder tiles, and one with several sweeps and column blocks of
        // `out`.
        for &(n, m) in &[(80000usize, 7usize), (600, 70), (131, 37), (45, 531)] {
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            let d = rng.values(n, 1.5);
            let center: Vec<f64> = (0..m).map(|j| data.column(j).mean().unwrap()).collect();
            let all_rows: Vec<i32> = (0..n as i32).collect();
            let all_cols: Vec<i32> = (0..m as i32).collect();
            let sub_rows = rng.subset(n);
            let sub_cols = rng.subset(m);
            for (name, arr) in layouts(&data) {
                let x = view(name, &arr);
                for (rows, cols) in [(None, None), (Some(&sub_rows[..]), Some(&sub_cols[..]))] {
                    for center in [None, Some(&center[..])] {
                        let expected = reference_sandwich(
                            x,
                            &d,
                            rows.unwrap_or(&all_rows),
                            cols.unwrap_or(&all_cols),
                            center,
                        );
                        let op = Centered { x, center };
                        for threads in THREADS {
                            let mut first = None;
                            for _ in 0..2 {
                                let out = with_threads(threads, || {
                                    sandwich(
                                        op,
                                        &d,
                                        Selection::ordered(rows),
                                        Selection::ordered(cols),
                                    )
                                    .unwrap()
                                });
                                let out = out.into_raw_vec_and_offset().0;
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
        for &(n, m) in &[(5000usize, 30usize), (300, 9), (2500, 450), (200_000, 6)] {
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            let v_rows = rng.values(n, 0.0);
            let v_cols = rng.values(m, 0.0);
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
                                    // The products add to the selected entries of
                                    // an output over the whole axis.
                                    let (mut out_m, mut out_r) = (vec![1.0; n], vec![1.0; m]);
                                    with_threads(threads, || {
                                        matvec(
                                            op,
                                            &v_cols,
                                            Selection::ordered(rows),
                                            Selection::ordered(cols),
                                            &mut out_m,
                                        )
                                        .unwrap();
                                        transpose_matvec(
                                            op,
                                            &v_rows,
                                            Selection::ordered(rows),
                                            Selection::ordered(cols),
                                            &mut out_r,
                                        )
                                        .unwrap();
                                    });
                                    let added_m = added(&out_m, rows, &exp_m);
                                    let added_r = added(&out_r, cols, &exp_r);
                                    assert_close(
                                        &added_m,
                                        &exp_m,
                                        1e-12,
                                        &format!("matvec {what}"),
                                    );
                                    assert_close(
                                        &added_r,
                                        &exp_r,
                                        1e-12,
                                        &format!("rmatvec {what}"),
                                    );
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
    fn split_pins_the_documented_shapes() {
        use Split::{OutRows, XRows};
        // (selected rows, selected columns, threads, split)
        let table = [
            (2000, 100, 12, XRows),
            (4000, 300, 12, XRows),
            (8000, 600, 12, XRows),
            (6000, 1000, 16, XRows),
            (80_000, 7, 8, XRows),
            // the copies of `out` would be more than twice the rows read
            (4000, 2000, 12, OutRows),
            (45, 531, 8, OutRows),
            // two blocks of rows of `X` against more blocks of rows of `out`
            (1000, 400, 12, OutRows),
            (1000, 400, 8, OutRows),
            (1000, 400, 3, XRows),
            // one thread
            (4000, 2000, 1, XRows),
            (45, 531, 1, XRows),
        ];
        for (n, m, threads, split) in table {
            assert_eq!(
                Split::new(n, m, threads),
                split,
                "{n} x {m} on {threads} threads"
            );
        }
    }

    #[test]
    fn block_axis_pins_the_documented_shapes() {
        use BlockAxis::{Entries, Lanes};
        use Reduce::{AcrossLanes, AlongLanes};
        // (reduction, lanes, entries per lane, threads, axis)
        let table = [
            // adding lanes up: the entries from two blocks of them on, unless
            // there are more than 32 times as many groups of four lanes
            (AcrossLanes, 12, 45_000, 16, Entries),
            (AcrossLanes, 100, 50_000, 16, Entries),
            (AcrossLanes, 500, 10_000, 16, Lanes),
            (AcrossLanes, 1000, 4096, 12, Lanes),
            // dot products: the lanes, unless there are more than twice as
            // many blocks of entries as groups of lanes
            (AlongLanes, 10, 40_000, 12, Entries),
            (AlongLanes, 16, 200_000, 12, Entries),
            (AlongLanes, 40, 1_000_000, 12, Entries),
            (AlongLanes, 48, 8000, 12, Lanes),
            (AlongLanes, 400, 100_000, 12, Lanes),
            // one thread: blocks of entries wherever a lane has a whole one
            (AlongLanes, 400, 4096, 1, Entries),
            (AcrossLanes, 400, 4095, 1, Lanes),
            (AcrossLanes, 3, 1_000_000, 1, Entries),
        ];
        for (reduce, lanes, entries, threads, axis) in table {
            assert_eq!(
                BlockAxis::new(reduce, lanes, entries, threads),
                axis,
                "{lanes} lanes of {entries} on {threads} threads"
            );
        }
    }

    /// The element types the kernels are tested in, with the conversions a
    /// test needs to compare them with an `f64` reference.
    trait TestFloat: SimdFloat {
        fn of(v: f64) -> Self;
        fn to(self) -> f64;
        /// The relative tolerance of a product against the reference.
        const TOL: f64;
    }

    impl TestFloat for f64 {
        fn of(v: f64) -> Self {
            v
        }
        fn to(self) -> f64 {
            self
        }
        const TOL: f64 = 1e-11;
    }

    impl TestFloat for f32 {
        fn of(v: f64) -> Self {
            v as f32
        }
        fn to(self) -> f64 {
            self as f64
        }
        const TOL: f64 = 1e-4;
    }

    fn convert<F: TestFloat>(v: &[f64]) -> Vec<F> {
        v.iter().map(|&v| F::of(v)).collect()
    }

    fn widen<F: TestFloat>(v: &[F]) -> Vec<f64> {
        v.iter().map(|&v| v.to()).collect()
    }

    /// `k` distinct columns of `0..m` out of order (7 and `m` are coprime).
    fn shuffled_cols(m: usize, k: usize) -> Vec<i32> {
        assert!(!m.is_multiple_of(7));
        (0..k).map(|j| (j * 7 % m) as i32).collect()
    }

    /// Runs the parallel sandwich of every case in `F` against the reference.
    fn check_parallel_sandwiches<F: TestFloat>() {
        let threads = 8;
        let mut rng = Rng::new(15);
        // (rows, columns, every `k`-th row or all, the number of columns
        // selected or all, the split the case is meant to reach)
        let cases = [
            // the rows of `X`, twenty blocks of them, with row and column
            // subsets
            (20_000, 40, Some(2), Some(24), Split::XRows),
            // the rows of `out` with two blocks of rows of `X`
            (600, 136, None, None, Split::OutRows),
            // the same with row and column subsets
            (1050, 300, Some(2), Some(130), Split::OutRows),
        ];
        for (n, m, row_step, n_cols, split) in cases {
            let rows: Option<Vec<i32>> = row_step.map(|k| (1..n as i32).step_by(k).collect());
            let cols = n_cols.map(|k| shuffled_cols(m, k));
            let (n_rows, n_sel) = (
                rows.as_ref().map_or(n, Vec::len),
                cols.as_ref().map_or(m, Vec::len),
            );
            assert!(n_rows * n_sel * (n_sel + 1) / 2 > PARALLEL_MIN_TERMS);
            assert_eq!(Split::new(n_rows, n_sel, threads), split, "{n} x {m}");
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            let data = data.mapv(|v| F::of(v));
            let wide = data.mapv(|v| v.to());
            let d = convert::<F>(&rng.values(n, 1.5));
            let center: Vec<F> = (0..m)
                .map(|j| F::of(wide.column(j).mean().unwrap()))
                .collect();
            let all_rows: Vec<i32> = (0..n as i32).collect();
            let all_cols: Vec<i32> = (0..m as i32).collect();
            for center in [None, Some(&center[..])] {
                let expected = reference_sandwich(
                    wide.view(),
                    &widen(&d),
                    rows.as_deref().unwrap_or(&all_rows),
                    cols.as_deref().unwrap_or(&all_cols),
                    center.map(|c| widen(c)).as_deref(),
                );
                let f = data.t().as_standard_layout().t().to_owned();
                for x in [data.view(), f.view()] {
                    let op = Centered { x, center };
                    let rows = Selection::ordered(rows.as_deref());
                    let cols = Selection::ordered(cols.as_deref());
                    let out = with_threads(threads, || sandwich(op, &d, rows, cols).unwrap());
                    let out = widen(&out.into_raw_vec_and_offset().0);
                    assert_close(&out, &expected, F::TOL, &format!("sandwich {n}x{m}"));
                }
            }
        }
    }

    #[test]
    fn parallel_sandwiches_match_reference() {
        check_parallel_sandwiches::<f64>();
        check_parallel_sandwiches::<f32>();
    }

    /// Runs the parallel products of every case in `F` against the reference.
    fn check_parallel_products<F: TestFloat>() {
        let threads = 8;
        let mut rng = Rng::new(16);
        // (rows, columns, columns selected): tall products cut into blocks of
        // entries in Fortran order and of lanes in C order, wide ones into
        // blocks of lanes; every other row is selected
        for (n, m, n_cols) in [(300_000, 8, 7), (3000, 1000, 700)] {
            let rows: Vec<i32> = (1..n as i32).step_by(2).collect();
            let cols = shuffled_cols(m, n_cols);
            assert!(rows.len() * cols.len() > PARALLEL_MIN_WORK);
            let data = Array2::from_shape_vec((n, m), rng.values(n * m, 5.0)).unwrap();
            let data = data.mapv(|v| F::of(v));
            let wide = data.mapv(|v| v.to());
            let v_rows = convert::<F>(&rng.values(n, 0.0));
            let v_cols = convert::<F>(&rng.values(m, 0.0));
            let center: Vec<F> = (0..m)
                .map(|j| F::of(wide.column(j).mean().unwrap()))
                .collect();
            for (rows, cols) in [(None, None), (Some(&rows[..]), Some(&cols[..]))] {
                for center in [None, Some(&center[..])] {
                    let wide_center = center.map(|c| widen(c));
                    let wide_center = wide_center.as_deref();
                    let exp_m =
                        reference_matvec(wide.view(), &widen(&v_cols), rows, cols, wide_center);
                    let exp_r =
                        reference_rmatvec(wide.view(), &widen(&v_rows), rows, cols, wide_center);
                    let f = data.t().as_standard_layout().t().to_owned();
                    for (name, x) in [("C", data.view()), ("F", f.view())] {
                        let op = Centered { x, center };
                        let (sel_rows, sel_cols) =
                            (Selection::ordered(rows), Selection::ordered(cols));
                        let (mut out_m, mut out_r) = (vec![F::of(1.0); n], vec![F::of(1.0); m]);
                        with_threads(threads, || {
                            matvec(op, &v_cols, sel_rows, sel_cols, &mut out_m).unwrap();
                            transpose_matvec(op, &v_rows, sel_rows, sel_cols, &mut out_r).unwrap();
                        });
                        let what = format!("{name} {n}x{m} subsets={}", rows.is_some());
                        let added_m = added(&widen(&out_m), rows, &exp_m);
                        let added_r = added(&widen(&out_r), cols, &exp_r);
                        assert_close(&added_m, &exp_m, F::TOL, &format!("matvec {what}"));
                        assert_close(
                            &added_r,
                            &exp_r,
                            F::TOL,
                            &format!("transpose_matvec {what}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_products_match_reference() {
        check_parallel_products::<f64>();
        check_parallel_products::<f32>();
    }

    /// A C-ordered `float32` `transpose_matvec` adds a million rows into
    /// each entry: summed in two levels (the lanes of a block, then the
    /// blocks) it stays within a few float32 roundings of the exact sum,
    /// where one accumulator per entry drifts by about 2e-4.
    #[test]
    fn float32_sum_across_many_lanes_is_accurate() {
        let (n, m) = (1_000_000, 3);
        let mut rng = Rng::new(17);
        let data: Vec<f32> = (0..n * m).map(|_| rng.uniform() as f32).collect();
        let v: Vec<f32> = (0..n).map(|_| rng.uniform() as f32).collect();
        let x = ArrayView2::from_shape((n, m), &data[..]).unwrap();
        let exact: Vec<f64> = (0..m)
            .map(|j| (0..n).map(|i| data[i * m + j] as f64 * v[i] as f64).sum())
            .collect();
        for threads in [1, 8] {
            let mut out = vec![0f32; m];
            with_threads(threads, || {
                let op = Centered { x, center: None };
                transpose_matvec(op, &v, Selection::All, Selection::All, &mut out).unwrap()
            });
            for (j, (&o, &e)) in out.iter().zip(&exact).enumerate() {
                let error = (o as f64 - e).abs() / e;
                assert!(
                    error < 1e-5,
                    "column {j} on {threads} threads: relative error {error:e}"
                );
            }
        }
    }

    #[test]
    fn weighted_square_sums_matches_reference() {
        let mut rng = Rng::new(13);
        // (n, m): small, tall enough for blocks of entries, and wide
        for &(n, m) in &[(700usize, 11usize), (250_000, 5), (2500, 450)] {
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
                let x = Centered {
                    x: view(name, &arr),
                    center: Some(&shift),
                };
                for threads in THREADS {
                    let mut out = vec![0.0; m];
                    with_threads(threads, || weighted_square_sums(x, &w, &mut out));
                    assert_close(&out, &expected, 1e-12, &format!("tsdw {name} {n}x{m}"));
                }
            }
        }
    }
}
