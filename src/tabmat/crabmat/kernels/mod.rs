//! The kernels: plain Rust over slices and `ndarray` views, with no PyO3 or
//! numpy types, so that they can be read, tested and benchmarked on their
//! own. The binding modules next to this directory extract the Python
//! arguments and call them. This module holds what the kernel families share:
//! the element type traits and SIMD helpers, index validation, the dense
//! operand with an optional center, the categorical index helper, the thread
//! pool setup and the deterministic parallel reductions.
//!
//! # Conventions
//!
//! Every index is checked, so an index outside its axis is reported as an
//! [`IndexError`] (Python's `IndexError` at the boundary) instead of
//! corrupting memory. The check happens where it is cheapest for the kernel
//! at hand: up front with a vectorised pass ([`check_indices`]) when the
//! kernel does a whole row or column of work per index entry, so that the
//! pass is negligible (the dense kernels still index with bounds checks after
//! it); in L1-sized sub-chunks of the index array when the kernel does only a
//! few operations per entry, where a separate pass over the whole array was
//! measured to cost 20% of the memory traffic; and as a bounds check in the
//! loop when the index is part of the data stream the loop reads anyway (the
//! indices of a sparse matrix, the categories of a categorical matrix). Where
//! a kernel needs `unsafe`, it is only for the unchecked loads that follow
//! such a validation, each with a `SAFETY` comment naming it.
//!
//! The kernels run on rayon's global thread pool (the bindings release the
//! GIL around them). Where threads accumulate into the same output, each gets
//! a private copy that is summed afterwards in thread order
//! ([`partial_sums`], and [`row_partials`] over row ranges): the result then
//! only depends on the number of threads, not on their timing. Measured
//! against rayon's own `fold`/`reduce` this costs nothing and is
//! deterministic by construction.
//!
//! Each kernel module carries a `#[cfg(test)]` reference implementation
//! written as the plainest possible loops, and `cargo test` checks the
//! kernels against it over random shapes, subsets, layouts and thread
//! counts, and checks that repeated runs agree bit for bit.

pub mod categorical;
pub mod dense;
pub mod sparse;
pub mod split;

use std::convert::Infallible;
use std::ops::{Add, AddAssign, Mul, Range, Sub};

use ndarray::{s, ArrayView1, ArrayView2, ArrayViewMut2, Axis, Zip};
use pulp::Simd;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

/// Element types the floating point kernels are instantiated for: numpy's
/// `float32` and `float64`.
pub trait Float:
    Copy
    + Default
    + Send
    + Sync
    + AddAssign
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + PartialOrd
    + private::Sealed
    + 'static
{
}

impl Float for f32 {}
impl Float for f64 {}

/// Index types of index arrays (the `indices` and `indptr` of a compressed
/// sparse matrix, row and column subsets): scipy uses `int32` or `int64`.
pub trait Index: Copy + Default + Send + Sync + Ord + private::Sealed + 'static {
    /// The index as a `usize`; a negative index becomes a huge value, which
    /// the bounds checks of the kernels reject.
    fn as_usize(self) -> usize;
}

impl Index for i32 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl Index for i64 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
}

/// What the SIMD kernels need from the element type: its vector type for the
/// instruction set `S`, and splat, arithmetic, fused multiply-add and
/// horizontal sum on it. `pulp` names these per element type; this trait
/// lets one kernel be written for both `f32` and `f64`.
pub trait SimdFloat: Float {
    type Vec<S: Simd>: Copy + Send + Sync;

    fn splat<S: Simd>(simd: S, v: Self) -> Self::Vec<S>;
    fn zero<S: Simd>(simd: S) -> Self::Vec<S> {
        Self::splat(simd, Self::default())
    }
    /// Splits a slice into whole vectors and a scalar tail.
    fn as_simd<S: Simd>(slice: &[Self]) -> (&[Self::Vec<S>], &[Self]);
    /// Splits a mutable slice into whole vectors and a scalar tail.
    fn as_mut_simd<S: Simd>(slice: &mut [Self]) -> (&mut [Self::Vec<S>], &mut [Self]);
    fn vadd<S: Simd>(simd: S, a: Self::Vec<S>, b: Self::Vec<S>) -> Self::Vec<S>;
    fn vsub<S: Simd>(simd: S, a: Self::Vec<S>, b: Self::Vec<S>) -> Self::Vec<S>;
    fn vmul<S: Simd>(simd: S, a: Self::Vec<S>, b: Self::Vec<S>) -> Self::Vec<S>;
    /// `a * b + c`, fused where the hardware has FMA.
    fn mul_add<S: Simd>(simd: S, a: Self::Vec<S>, b: Self::Vec<S>, c: Self::Vec<S>)
        -> Self::Vec<S>;
    fn reduce_sum<S: Simd>(simd: S, v: Self::Vec<S>) -> Self;
}

macro_rules! impl_simd_float {
    ($t:ty, $vec:ident, $splat:ident, $as_simd:ident, $as_mut_simd:ident, $add:ident, $sub:ident, $mul:ident, $mul_add:ident, $reduce:ident) => {
        impl SimdFloat for $t {
            type Vec<S: Simd> = S::$vec;

            #[inline(always)]
            fn splat<S: Simd>(simd: S, v: $t) -> S::$vec {
                simd.$splat(v)
            }
            #[inline(always)]
            fn as_simd<S: Simd>(slice: &[$t]) -> (&[S::$vec], &[$t]) {
                S::$as_simd(slice)
            }
            #[inline(always)]
            fn as_mut_simd<S: Simd>(slice: &mut [$t]) -> (&mut [S::$vec], &mut [$t]) {
                S::$as_mut_simd(slice)
            }
            #[inline(always)]
            fn vadd<S: Simd>(simd: S, a: S::$vec, b: S::$vec) -> S::$vec {
                simd.$add(a, b)
            }
            #[inline(always)]
            fn vsub<S: Simd>(simd: S, a: S::$vec, b: S::$vec) -> S::$vec {
                simd.$sub(a, b)
            }
            #[inline(always)]
            fn vmul<S: Simd>(simd: S, a: S::$vec, b: S::$vec) -> S::$vec {
                simd.$mul(a, b)
            }
            #[inline(always)]
            fn mul_add<S: Simd>(simd: S, a: S::$vec, b: S::$vec, c: S::$vec) -> S::$vec {
                simd.$mul_add(a, b, c)
            }
            #[inline(always)]
            fn reduce_sum<S: Simd>(simd: S, v: S::$vec) -> $t {
                simd.$reduce(v)
            }
        }
    };
}

impl_simd_float!(
    f64,
    f64s,
    splat_f64s,
    as_simd_f64s,
    as_mut_simd_f64s,
    add_f64s,
    sub_f64s,
    mul_f64s,
    mul_add_e_f64s,
    reduce_sum_f64s
);
impl_simd_float!(
    f32,
    f32s,
    splat_f32s,
    as_simd_f32s,
    as_mut_simd_f32s,
    add_f32s,
    sub_f32s,
    mul_f32s,
    mul_add_e_f32s,
    reduce_sum_f32s
);

// ---------------------------------------------------------------------------
// SIMD lane kernels
// ---------------------------------------------------------------------------
//
// The inner loops of the dense matrix-vector products, written once against
// `pulp`. They work on *lanes*, the contiguous columns or rows of a dense
// matrix: [`dot_lanes`] reduces every lane to one number, [`axpy_lanes`] adds
// multiples of the lanes to one vector, both `N` lanes at a time; the `_at`
// forms read lanes that are not slices entry by entry, with the same
// arithmetic per lane.
//
// The kernels subtract a center from the entries as they read them
// ([`Center`]), which is how the products compute with `X - center` without
// copying `X` (expanding into `X @ v - center @ v` would cancel for a large
// center). With `SQUARE` they square the centered entries, which gives the
// weighted sums of squares of the standardisation.

/// The center that a lane kernel subtracts from the entries of one lane.
pub trait Center<F: SimdFloat>: Copy {
    /// The center of entry `entry` of the lane.
    fn at(self, entry: usize) -> F;
    /// The centers of the entries `entries` of the lane, for a kernel that
    /// reads them as a slice; the accessors below count from its start.
    fn slice(self, entries: Range<usize>) -> Self;
    /// The centers of the `k`-th vector of entries.
    fn vector<S: Simd>(self, simd: S, k: usize) -> F::Vec<S>;
    /// The center of the `k`-th entry after the whole vectors.
    fn tail<S: Simd>(self, k: usize) -> F;
}

/// No centering, compiled away: a runtime zero center instead costs a
/// subtraction per entry, 13% on a C-ordered `transpose_matvec` of
/// `1000000 x 10` with a column subset at one thread.
impl<F: SimdFloat> Center<F> for () {
    #[inline(always)]
    fn at(self, _: usize) -> F {
        F::default()
    }
    #[inline(always)]
    fn slice(self, _: Range<usize>) -> Self {}
    #[inline(always)]
    fn vector<S: Simd>(self, simd: S, _: usize) -> F::Vec<S> {
        F::zero(simd)
    }
    #[inline(always)]
    fn tail<S: Simd>(self, _: usize) -> F {
        F::default()
    }
}

/// One center for the whole lane: the lane is a column of `X`.
impl<F: SimdFloat> Center<F> for F {
    #[inline(always)]
    fn at(self, _: usize) -> F {
        self
    }
    #[inline(always)]
    fn slice(self, _: Range<usize>) -> Self {
        self
    }
    #[inline(always)]
    fn vector<S: Simd>(self, simd: S, _: usize) -> F::Vec<S> {
        F::splat(simd, self)
    }
    #[inline(always)]
    fn tail<S: Simd>(self, _: usize) -> F {
        self
    }
}

/// One center per entry: the lane is a row of `X`.
impl<F: SimdFloat> Center<F> for &[F] {
    #[inline(always)]
    fn at(self, entry: usize) -> F {
        self[entry]
    }
    #[inline(always)]
    fn slice(self, entries: Range<usize>) -> Self {
        &self[entries]
    }
    #[inline(always)]
    fn vector<S: Simd>(self, _: S, k: usize) -> F::Vec<S> {
        F::as_simd::<S>(self).0[k]
    }
    #[inline(always)]
    fn tail<S: Simd>(self, k: usize) -> F {
        F::as_simd::<S>(self).1[k]
    }
}

/// An array of pairs as a pair of arrays.
#[inline(always)]
pub fn unzip<A: Copy, B: Copy, const N: usize>(pairs: [(A, B); N]) -> ([A; N], [B; N]) {
    (pairs.map(|p| p.0), pairs.map(|p| p.1))
}

/// A centered entry, squared if `SQUARE`: the term the lane kernels sum.
#[inline(always)]
fn square_if<F: SimdFloat, const SQUARE: bool>(centered: F) -> F {
    if SQUARE {
        centered * centered
    } else {
        centered
    }
}

/// [`square_if`] for a vector of centered entries.
#[inline(always)]
fn square_vector_if<S: Simd, F: SimdFloat, const SQUARE: bool>(
    simd: S,
    centered: F::Vec<S>,
) -> F::Vec<S> {
    if SQUARE {
        F::vmul(simd, centered, centered)
    } else {
        centered
    }
}

/// `y[k] += sum_t (x[t][k] - c[t][k]) * a[t]` over `N` lanes `x[t]` of the
/// length of `y`, the lanes added in order; the centered entry is squared
/// first if `SQUARE`.
#[inline(always)]
pub fn axpy_lanes<S: Simd, F: SimdFloat, C: Center<F>, const N: usize, const SQUARE: bool>(
    simd: S,
    x: [&[F]; N],
    c: [C; N],
    a: [F; N],
    y: &mut [F],
) {
    // One length for everything, so that the compiler drops the bounds
    // checks of the loops below.
    let len = y.len();
    let c = c.map(|c| c.slice(0..len));
    let (xv, xt) = unzip(x.map(|x| F::as_simd::<S>(&x[..len])));
    let (yv, yt) = F::as_mut_simd::<S>(y);
    let (xv, xt) = (xv.map(|v| &v[..yv.len()]), xt.map(|t| &t[..yt.len()]));
    let av = a.map(|a| F::splat(simd, a));
    for (k, y) in yv.iter_mut().enumerate() {
        // Accumulated in a local and stored once: updating `*y` per lane
        // compiled to a store per lane and a reload of the center per lane,
        // since the loop keeps a (never taken) bounds check branch, across
        // which every store has to be visible.
        let mut yk = *y;
        for t in 0..N {
            let centered = F::vsub(simd, xv[t][k], c[t].vector(simd, k));
            yk = F::mul_add(
                simd,
                square_vector_if::<S, F, SQUARE>(simd, centered),
                av[t],
                yk,
            );
        }
        *y = yk;
    }
    for (k, y) in yt.iter_mut().enumerate() {
        let mut yk = *y;
        for t in 0..N {
            yk += square_if::<F, SQUARE>(xt[t][k] - c[t].tail::<S>(k)) * a[t];
        }
        *y = yk;
    }
}

/// `sum_k (x[t][k] - c[t][k]) * w[k]` for each of `N` lanes `x[t]` of the
/// length of `w`; the centered entry is squared first if `SQUARE`. Every
/// lane has two accumulators, which take the vectors of entries in turn.
#[inline(always)]
pub fn dot_lanes<S: Simd, F: SimdFloat, C: Center<F>, const N: usize, const SQUARE: bool>(
    simd: S,
    x: [&[F]; N],
    c: [C; N],
    w: &[F],
) -> [F; N] {
    let len = w.len();
    let c = c.map(|c| c.slice(0..len));
    let (xv, xt) = unzip(x.map(|x| F::as_simd::<S>(&x[..len])));
    let (wv, wt) = F::as_simd::<S>(w);
    let (xv, xt) = (xv.map(|v| &v[..wv.len()]), xt.map(|t| &t[..wt.len()]));
    let term = |t: usize, k: usize| {
        let centered = F::vsub(simd, xv[t][k], c[t].vector(simd, k));
        square_vector_if::<S, F, SQUARE>(simd, centered)
    };
    // One lane alone is bound by the latency of the multiply-add, hence the
    // two accumulators; with four lanes that is eight independent chains.
    let mut acc = [[F::zero(simd); 2]; N];
    let mut k = 0;
    while k + 1 < wv.len() {
        for (t, acc) in acc.iter_mut().enumerate() {
            acc[0] = F::mul_add(simd, term(t, k), wv[k], acc[0]);
            acc[1] = F::mul_add(simd, term(t, k + 1), wv[k + 1], acc[1]);
        }
        k += 2;
    }
    if k < wv.len() {
        for (t, acc) in acc.iter_mut().enumerate() {
            acc[0] = F::mul_add(simd, term(t, k), wv[k], acc[0]);
        }
    }
    let mut sums = acc.map(|acc| F::reduce_sum(simd, F::vadd(simd, acc[0], acc[1])));
    for (k, &w) in wt.iter().enumerate() {
        for t in 0..N {
            sums[t] += square_if::<F, SQUARE>(xt[t][k] - c[t].tail::<S>(k)) * w;
        }
    }
    sums
}

/// [`axpy_lanes`] for lanes that cannot be read as slices, because they are
/// not contiguous or only some of their entries are used:
/// `y[k] += sum_t (x[t][e] - c[t][e]) * a[t]` for the `k`-th entry `e` of
/// `entries`, with the same sum over the lanes per entry.
#[inline(always)]
pub fn axpy_lanes_at<F: SimdFloat, C: Center<F>, const N: usize, const SQUARE: bool>(
    x: [ArrayView1<'_, F>; N],
    entries: impl Iterator<Item = usize>,
    c: [C; N],
    a: [F; N],
    y: &mut [F],
) {
    for (y, e) in y.iter_mut().zip(entries) {
        let mut yk = *y;
        for t in 0..N {
            yk += square_if::<F, SQUARE>(x[t][e] - c[t].at(e)) * a[t];
        }
        *y = yk;
    }
}

/// [`dot_lanes`] for lanes that cannot be read as slices:
/// `sum_e (x[t][e] - c[t][e]) * w[e]` over the entries `e` of `entries`, in
/// order, for each of the `N` lanes. `w` is indexed like the lanes.
#[inline(always)]
pub fn dot_lanes_at<F: SimdFloat, C: Center<F>, const N: usize, const SQUARE: bool>(
    x: [ArrayView1<'_, F>; N],
    entries: impl Iterator<Item = usize>,
    c: [C; N],
    w: &[F],
) -> [F; N] {
    let mut sums = [F::default(); N];
    for e in entries {
        let w = w[e];
        for t in 0..N {
            sums[t] += square_if::<F, SQUARE>(x[t][e] - c[t].at(e)) * w;
        }
    }
    sums
}

/// `y += a * x` over the whole slices: the inner loop of the sparse x dense
/// sandwich.
#[inline(always)]
pub fn axpy<S: Simd, F: SimdFloat>(simd: S, a: F, x: &[F], y: &mut [F]) {
    let (xv, xt) = F::as_simd::<S>(x);
    let (yv, yt) = F::as_mut_simd::<S>(y);
    let av = F::splat(simd, a);
    for (y, &x) in yv.iter_mut().zip(xv) {
        *y = F::mul_add(simd, av, x, *y);
    }
    for (y, &x) in yt.iter_mut().zip(xt) {
        *y += a * x;
    }
}

// ---------------------------------------------------------------------------
// Index validation
// ---------------------------------------------------------------------------

/// An index outside its axis, found by a kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexError {
    /// What was indexed ("row", "column", ...).
    pub what: &'static str,
    /// The length of the axis.
    pub len: usize,
}

impl IndexError {
    /// The error for an index into `what`, an axis of length `len`.
    pub const fn new(what: &'static str, len: usize) -> Self {
        Self { what, len }
    }
}

/// The smallest and largest entry of `idx` (zeros if it is empty): a
/// min/max reduction rather than an early-exit scan, which the compiler
/// vectorises as it stands (checked in the assembly: vector min/max,
/// unrolled; the hand-unrolled eight-accumulator version it replaced
/// compiled no better).
#[inline(always)]
pub fn index_range<I: Index>(idx: &[I]) -> (I, I) {
    idx.iter()
        .fold((I::default(), I::default()), |(lo, hi), &i| {
            (lo.min(i), hi.max(i))
        })
}

/// Checks that every index in `idx` is non-negative and below `len`, with
/// one vectorised pass; `what` names the axis in the error.
#[inline(always)]
pub fn check_indices<I: Index>(
    idx: &[I],
    len: usize,
    what: &'static str,
) -> Result<(), IndexError> {
    let (lo, hi) = index_range(idx);
    if idx.is_empty() || (lo >= I::default() && hi.as_usize() < len) {
        Ok(())
    } else {
        Err(IndexError::new(what, len))
    }
}

/// Length of the sub-chunks in which a kernel validates its index array
/// before using it unchecked: small enough to stay in L1, so that the
/// validation pass costs no memory traffic, large enough to amortise its
/// setup.
pub const VALIDATE_CHUNK: usize = 1024;

// ---------------------------------------------------------------------------
// Row and column selections
// ---------------------------------------------------------------------------

/// Indices along an axis of a matrix: a range of it, or the entries an index
/// array lists, in that order. A kernel takes the rows and columns it runs
/// over as `Indices` of the whole axis (all of it is the range from 0 to its
/// length), and its blocks read [`Indices::part`]s of them.
///
/// The kernels match on it outside their loops, so that the loop over a
/// range is a plain sequential walk with no indirection and no index to
/// check, and only the loop over a list gathers through the index array.
///
/// The listed indices are `i32` because that is what the Python layer holds
/// (it builds its row and column index arrays as `int32`), so a list is
/// borrowed from numpy and not converted; `check` validates it once per
/// call and the loops turn an index into a position with `Index::as_usize`.
#[derive(Clone, Copy, Debug)]
pub enum Indices<'a> {
    /// The entries `start..end` of the axis, in order.
    Range { start: usize, end: usize },
    /// The entries listed, in that order.
    Listed(&'a [i32]),
}

impl<'a> Indices<'a> {
    /// Every entry of an axis of `axis_len` entries.
    pub fn all(axis_len: usize) -> Self {
        Indices::Range {
            start: 0,
            end: axis_len,
        }
    }

    /// The indices an index array stands for along an axis whose order does
    /// not matter, because it is summed over or only used as a set: `None`
    /// is every entry, and so is an array with an entry per element of the
    /// axis, judged by its length alone (the indices are assumed to be
    /// unique).
    pub fn unordered(listed: Option<&'a [i32]>, axis_len: usize) -> Self {
        match listed {
            Some(idx) if idx.len() != axis_len => Indices::Listed(idx),
            _ => Indices::all(axis_len),
        }
    }

    /// Exactly the entries an index array lists, in its order, for an axis
    /// along which the order of the result matters: an array that lists
    /// every entry may still permute them. `None` is every entry.
    pub fn ordered(listed: Option<&'a [i32]>, axis_len: usize) -> Self {
        listed.map_or(Indices::all(axis_len), Indices::Listed)
    }

    /// The number of indices.
    pub fn len(self) -> usize {
        match self {
            Indices::Range { start, end } => end - start,
            Indices::Listed(idx) => idx.len(),
        }
    }

    /// Whether the indices are every entry of an axis of `axis_len` entries,
    /// in order.
    pub fn is_all(self, axis_len: usize) -> bool {
        matches!(self, Indices::Range { start: 0, end } if end == axis_len)
    }

    /// Which of the `axis_len` entries of the axis the indices name, for
    /// indices that passed [`Self::check`].
    pub fn mask(self, axis_len: usize) -> Vec<bool> {
        let mut mask = vec![false; axis_len];
        match self {
            Indices::Range { start, end } => mask[start..end].fill(true),
            Indices::Listed(idx) => {
                for &i in idx {
                    mask[i.as_usize()] = true;
                }
            }
        }
        mask
    }

    /// Checks that the indices are entries of an axis of `axis_len`
    /// entries; `what` names the axis in the error.
    pub fn check(self, axis_len: usize, what: &'static str) -> Result<(), IndexError> {
        match self {
            Indices::Range { end, .. } if end <= axis_len => Ok(()),
            Indices::Range { .. } => Err(IndexError::new(what, axis_len)),
            Indices::Listed(idx) => check_indices(idx, axis_len, what),
        }
    }

    /// The indices at the positions `positions`.
    pub fn part(self, positions: Range<usize>) -> Self {
        match self {
            Indices::Range { start, .. } => Indices::Range {
                start: start + positions.start,
                end: start + positions.end,
            },
            Indices::Listed(idx) => Indices::Listed(&idx[positions]),
        }
    }

    /// The `k`-th index.
    #[inline(always)]
    pub fn get(self, k: usize) -> usize {
        match self {
            Indices::Range { start, .. } => start + k,
            Indices::Listed(idx) => idx[k].as_usize(),
        }
    }

    /// Packs the centered entries of `lane` at the indices into `dst`:
    /// `dst[k] = lane[get(k)] - center.at(get(k))`.
    #[inline(always)]
    pub fn pack<F: SimdFloat>(
        self,
        lane: ArrayView1<'_, F>,
        center: impl Center<F>,
        dst: &mut [F],
    ) {
        match self {
            Indices::Range { start, end } => {
                let center = center.slice(start..end);
                Zip::indexed(dst)
                    .and(lane.slice(s![start..end]))
                    .for_each(|k, dst, &x| *dst = x - center.at(k))
            }
            Indices::Listed(idx) => {
                for (dst, &i) in dst.iter_mut().zip(idx) {
                    *dst = lane[i.as_usize()] - center.at(i.as_usize());
                }
            }
        }
    }

    /// The entries of `src` at the indices: borrowed for a range, gathered
    /// into `buf` for a list.
    pub fn gather<'b, F: Copy>(self, src: &'b [F], buf: &'b mut Vec<F>) -> &'b [F] {
        match self {
            Indices::Range { start, end } => &src[start..end],
            Indices::Listed(idx) => {
                buf.clear();
                buf.extend(idx.iter().map(|&i| src[i.as_usize()]));
                buf
            }
        }
    }
}

/// Lets `product` add its result, which has an entry per index of
/// `indices`, to those entries of `out` as numpy's `out[indices] += result`
/// does: an entry that a list names more than once receives its product
/// once. A range is added to `out` itself. A list goes through a zeroed
/// buffer, which takes in the listed entries of `out`, all read before any
/// is written, and is then stored back; `product` gives equal indices equal
/// entries, so a repeated index is stored the same sum each time.
pub fn add_at<F: Float, E>(
    indices: Indices<'_>,
    out: &mut [F],
    product: impl FnOnce(&mut [F]) -> Result<(), E>,
) -> Result<(), E> {
    match indices {
        Indices::Range { start, end } => product(&mut out[start..end]),
        Indices::Listed(indices) => {
            let mut selected = vec![F::default(); indices.len()];
            product(&mut selected)?;
            for (value, &i) in selected.iter_mut().zip(indices) {
                *value += out[i.as_usize()];
            }
            for (&i, value) in indices.iter().zip(selected) {
                out[i.as_usize()] = value;
            }
            Ok(())
        }
    }
}

/// "Not selected" marker in a [`position_map`].
pub const NONE: u32 = u32::MAX;

/// Map from an index of an axis of `len` entries to its position in `sel`
/// (`NONE` if absent); `sel` has been checked against `len`. An index that
/// `sel` lists twice maps to its last position.
pub fn position_map(sel: Indices<'_>, len: usize) -> Vec<u32> {
    let mut map = vec![NONE; len];
    match sel {
        Indices::Range { start, end } => {
            for (p, i) in (start..end).enumerate() {
                map[i] = p as u32;
            }
        }
        Indices::Listed(idx) => {
            for (p, &i) in idx.iter().enumerate() {
                map[i.as_usize()] = p as u32;
            }
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Categorical indices
// ---------------------------------------------------------------------------

/// The column a row with category `index` contributes to, or `None` if the
/// row is to be skipped. With `MAY_SKIP` the index is shifted down by one
/// when `drop_first` (the dropped reference category) and a negative result
/// (the dropped category, or `-1` for a missing value) skips the row;
/// without `MAY_SKIP` the index is the column and there is no check at all,
/// which is what makes the plain kernels fast.
///
/// The column is not checked against the number of columns here: the
/// kernels index with it through `get(..).ok_or(..)?`, so that bounds check
/// is the error, done once per row on data the loop reads anyway
/// (validating chunks of categories up front instead measured up to 2x
/// slower).
#[inline(always)]
pub fn category_column<const MAY_SKIP: bool>(index: i32, drop_first: bool) -> Option<usize> {
    if MAY_SKIP {
        let col = index - i32::from(drop_first);
        (col >= 0).then_some(col as usize)
    } else {
        Some(index as usize)
    }
}

// ---------------------------------------------------------------------------
// Dense operands with an optional center
// ---------------------------------------------------------------------------

/// A dense matrix operand `X - center`: a view of `X` with any strides (C
/// order, Fortran order or non-contiguous, read in place) and an optional
/// per-column center, indexed by the original column index like `X`. The
/// kernels that read dense data subtract the center as they go, so that
/// `StandardizedMatrix` can compute with centered data without copying it.
/// Without a center the operand is `X` itself; subtracting a zero center
/// gives exactly the same values.
#[derive(Clone, Copy)]
pub struct Centered<'a, F> {
    pub x: ArrayView2<'a, F>,
    pub center: Option<&'a [F]>,
}

impl<'a, F: Float> Centered<'a, F> {
    pub fn nrows(&self) -> usize {
        self.x.nrows()
    }

    pub fn ncols(&self) -> usize {
        self.x.ncols()
    }

    /// Whether the columns of `X` are contiguous (Fortran order, or a view
    /// with unit row stride), so that [`Self::column_slice`] is available.
    pub fn col_contiguous(&self) -> bool {
        self.x.strides()[0] == 1 && self.nrows() > 1
    }

    /// Column `col` of `X` as a slice, for a column-contiguous `X`
    /// ([`Self::col_contiguous`]).
    #[inline(always)]
    pub fn column_slice(&self, col: usize) -> &'a [F] {
        self.x
            .index_axis_move(Axis(1), col)
            .to_slice()
            .expect("the columns of X are contiguous")
    }

    /// Packs the rows `rows` of column `col` of `X - center` into `dst`:
    /// this is how the sandwich makes a column contiguous whatever the layout
    /// of `X`. The column is a lane with one center ([`Center`]), or with
    /// none, in which case packing only copies.
    #[inline(always)]
    pub fn pack_column(&self, col: usize, rows: Indices<'_>, dst: &mut [F])
    where
        F: SimdFloat,
    {
        let lane = self.x.column(col);
        match self.center {
            Some(center) => rows.pack(lane, center[col], dst),
            None => rows.pack(lane, (), dst),
        }
    }

    /// Element `(row, col)` of `X` without a bounds check.
    ///
    /// # Safety
    /// `row < nrows()` and `col < ncols()`.
    #[inline(always)]
    pub unsafe fn get(&self, row: usize, col: usize) -> F {
        debug_assert!(row < self.nrows() && col < self.ncols());
        unsafe { *self.x.uget((row, col)) }
    }
}

/// Copies the lower triangle of the square matrix `a` into its upper one.
///
/// The matrix is split into quadrants: the upper right one is the
/// transpose of the lower left one (copied with a parallel `Zip`), and the
/// two diagonal ones are mirrored recursively under `rayon::join`, down to
/// `LEAF`-sized blocks done by one task.
pub fn mirror_lower_triangle<F: Float>(a: ArrayViewMut2<'_, F>) {
    /// Below this edge length a block is mirrored by one task.
    const LEAF: usize = 64;
    let n = a.nrows();
    if n <= LEAF {
        let mut a = a;
        for i in 0..n {
            for j in i + 1..n {
                a[[i, j]] = a[[j, i]];
            }
        }
        return;
    }
    let mid = n / 2;
    let (top, bottom) = a.split_at(Axis(0), mid);
    let (top_left, mut top_right) = top.split_at(Axis(1), mid);
    let (bottom_left, bottom_right) = bottom.split_at(Axis(1), mid);
    rayon::join(
        || {
            Zip::from(top_right.rows_mut())
                .and(bottom_left.columns())
                .par_for_each(|mut row, col| row.assign(&col));
        },
        || {
            rayon::join(
                || mirror_lower_triangle(top_left),
                || mirror_lower_triangle(bottom_right),
            );
        },
    );
}

// ---------------------------------------------------------------------------
// Block plans and panels
// ---------------------------------------------------------------------------
//
// The blocked kernels (the dense sandwich and the dense matrix-vector
// products) are written as separate stages: a walk over a plan of [`Blocks`],
// which fixes the order of the blocks and which level of the walk the threads
// split ([`for_each`]); a packing stage, which makes the dense operand of one
// block contiguous ([`Indices::pack`]); and the arithmetic kernel, which
// only ever sees slices. The order in which the blocks contribute to an entry
// of the result is fixed by the plan and the split, so the results are
// deterministic for a given thread count.

/// The block plan of one axis: the index range `start..end` cut into
/// consecutive blocks of `step` indices, the last one possibly shorter.
///
/// A kernel's walk is a nest of these, one per blocked axis. The blocks are
/// indexed, so that a level of the walk can be iterated in order
/// ([`Self::iter`]), split between rayon's threads ([`Self::par_iter`], an
/// indexed parallel iterator that zips with the matching chunks of an
/// output), or split statically into contiguous shares, one per worker
/// ([`Self::part`]), for the walks whose workers accumulate private partial
/// results ([`partial_sums`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks {
    start: usize,
    end: usize,
    step: usize,
}

impl Blocks {
    /// `range` in blocks of `step` indices (`step > 0`).
    pub fn new(range: Range<usize>, step: usize) -> Self {
        assert!(step > 0, "the block length must be positive");
        Self {
            start: range.start,
            end: range.end.max(range.start),
            step,
        }
    }

    /// The number of blocks.
    pub fn len(&self) -> usize {
        (self.end - self.start).div_ceil(self.step)
    }

    /// The length of the blocks (the last one may be shorter).
    pub fn step(&self) -> usize {
        self.step
    }

    /// The number of indices in all the blocks together.
    pub fn len_indices(&self) -> usize {
        self.end - self.start
    }

    /// Block `b` (`b < len()`).
    #[inline(always)]
    pub fn get(&self, b: usize) -> Range<usize> {
        let lo = self.start + b * self.step;
        lo..(lo + self.step).min(self.end)
    }

    /// The blocks in order.
    pub fn iter(self) -> impl ExactSizeIterator<Item = Range<usize>> {
        (0..self.len()).map(move |b| self.get(b))
    }

    /// The blocks as an indexed parallel iterator.
    pub fn par_iter(self) -> impl IndexedParallelIterator<Item = Range<usize>> {
        (0..self.len()).into_par_iter().map(move |b| self.get(b))
    }

    /// Share `w` of `n_parts` of a static split: the blocks
    /// `[w * n / n_parts, (w + 1) * n / n_parts)` of the `n` blocks, i.e.
    /// the floor or the ceiling of the average, every share busy when
    /// `n_parts <= n`. The shares are adjacent and together cover the plan
    /// once, and their blocks are blocks of the plan.
    pub fn part(&self, w: usize, n_parts: usize) -> Self {
        let n = self.len();
        let at = |b: usize| (self.start + b * self.step).min(self.end);
        Self {
            start: at(w * n / n_parts),
            end: at((w + 1) * n / n_parts),
            step: self.step,
        }
    }
}

/// Calls `f` on every item of `iter`: split between rayon's threads if
/// `parallel`, in order on the calling thread otherwise.
///
/// A walk whose level of parallelism depends on the shape of the problem
/// writes each loop once with this instead of once per case. The serial
/// case asks rayon never to split the iterator (`with_min_len`), which
/// leaves one job, run where it was called.
pub fn for_each<I: IndexedParallelIterator>(
    iter: I,
    parallel: bool,
    f: impl Fn(I::Item) + Sync + Send,
) {
    let min_len = if parallel { 1 } else { usize::MAX };
    iter.with_min_len(min_len).for_each(f)
}

// ---------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------

/// Sizes rayon's global thread pool like OpenMP would: `RAYON_NUM_THREADS`
/// wins, then `OMP_NUM_THREADS`, then one thread per core. Called once, when
/// the extension module is imported; a pool that already exists (for example
/// because another Rust extension in the process built one first) is left
/// alone.
pub fn init_thread_pool() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let Some(n) = std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    else {
        return;
    };
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global();
}

// ---------------------------------------------------------------------------
// Deterministic parallel reductions
// ---------------------------------------------------------------------------

/// Chunk length of the parallel reduction over the entries of a result.
pub const REDUCE_BLOCK: usize = 4096;

/// Runs `work(w, partial)` for every worker `w` in `0..n_workers` in
/// parallel, each on its own zeroed copy of `out`, and adds the copies to
/// `out` afterwards, entry by entry in worker order (block-parallel over the
/// entries). `work` must only accumulate (`+=`) into its buffer: with a
/// single worker it runs on `out` itself, and the sum of the partials is
/// then what it would have produced on `out` directly.
///
/// The summation order, and hence the result, only depends on
/// `n_workers`, never on thread timing. This is the one way the kernels
/// combine per-thread results: a static split of the work over the workers
/// and this reduction in a fixed order. [`try_partial_sums`] is the same
/// for workers that can fail.
pub fn partial_sums<F: Float>(
    n_workers: usize,
    out: &mut [F],
    work: impl Fn(usize, &mut [F]) + Sync,
) {
    try_partial_sums(n_workers, out, |w, partial| {
        work(w, partial);
        Ok::<(), Infallible>(())
    })
    .unwrap_or_else(|never| match never {})
}

/// [`partial_sums`] for workers that can fail: the first error in worker
/// order is returned and `out` is left untouched.
pub fn try_partial_sums<F: Float, E: Send>(
    n_workers: usize,
    out: &mut [F],
    work: impl Fn(usize, &mut [F]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    if n_workers <= 1 {
        return work(0, out);
    }
    // Allocated (and zeroed) in parallel: faulting in the pages of the
    // copies is a visible part of the call for mid-sized results.
    let partials: Vec<Vec<F>> = (0..n_workers)
        .into_par_iter()
        .map(|w| {
            let mut partial = vec![F::default(); out.len()];
            work(w, &mut partial)?;
            Ok(partial)
        })
        .collect::<Result<_, E>>()?;
    out.par_chunks_mut(REDUCE_BLOCK)
        .enumerate()
        .for_each(|(b, block)| {
            let range = b * REDUCE_BLOCK..b * REDUCE_BLOCK + block.len();
            for partial in &partials {
                for (o, &p) in block.iter_mut().zip(&partial[range.clone()]) {
                    *o += p;
                }
            }
        });
    Ok(())
}

/// Below this many rows [`row_partials`] runs on one thread: the per-thread
/// result copies and the thread wake-up would cost more than they save.
pub const PARALLEL_MIN_ROWS: usize = 1 << 14;

/// [`partial_sums`] over the rows `0..n`: calls `accumulate(rows, out)`,
/// which must only add into `out` what the rows in `rows` contribute, on
/// sub-ranges that together cover `0..n` once, one contiguous range per
/// thread, each into a private copy of `out` that is summed back in range
/// order. This is how the kernels that scatter row contributions into a
/// result (the categorical products) run in parallel without atomics and
/// with a result that only depends on the thread count.
///
/// It runs on one thread, directly on `out`, when there are fewer than
/// [`PARALLEL_MIN_ROWS`] rows, when the pool has one thread, or when `out`
/// has more entries than there are rows: zeroing and summing a copy of
/// `out` per thread would then cost more than the rows themselves (measured
/// 30x on a 1e5 x 1e3 categorical cross product over 1e6 rows).
pub fn row_partials<F: Float, E: Send>(
    n: usize,
    out: &mut [F],
    accumulate: impl Fn(Range<usize>, &mut [F]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let n_threads = rayon::current_num_threads();
    if n < PARALLEL_MIN_ROWS || n_threads == 1 || out.len() > n {
        return accumulate(0..n, out);
    }
    let chunk = n.div_ceil(n_threads);
    try_partial_sums(n.div_ceil(chunk), out, |w, local| {
        accumulate(w * chunk..((w + 1) * chunk).min(n), local)
    })
}

// ---------------------------------------------------------------------------
// Test support
// ---------------------------------------------------------------------------

/// Helpers for the reference tests of the kernel modules: a small
/// deterministic random number generator (no dependency needed) and a way
/// to run a kernel on a pool of a given size.
#[cfg(test)]
pub mod testing {
    /// A xorshift64* generator, seeded explicitly so that failures are
    /// reproducible.
    pub struct Rng(u64);

    impl Rng {
        pub fn new(seed: u64) -> Self {
            Rng(seed.max(1))
        }

        pub fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }

        /// Uniform in `[0, 1)`.
        pub fn uniform(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }

        /// Uniform in `[-1, 1)` plus `offset`.
        pub fn value(&mut self, offset: f64) -> f64 {
            2.0 * self.uniform() - 1.0 + offset
        }

        /// Uniform in `0..n`.
        pub fn below(&mut self, n: usize) -> usize {
            (self.uniform() * n as f64) as usize
        }

        /// `n` values in `[-1, 1) + offset`.
        pub fn values(&mut self, n: usize, offset: f64) -> Vec<f64> {
            (0..n).map(|_| self.value(offset)).collect()
        }

        /// A sorted random subset of `0..n` of about half its size.
        pub fn subset(&mut self, n: usize) -> Vec<i32> {
            let mut v: Vec<i32> = (0..n as i32).filter(|_| self.uniform() < 0.5).collect();
            if v.is_empty() && n > 0 {
                v.push(self.below(n) as i32);
            }
            v.sort_unstable();
            v
        }
    }

    /// Runs `f` on a rayon pool of `n` threads.
    pub fn with_threads<R: Send>(n: usize, f: impl FnOnce() -> R + Send) -> R {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
            .install(f)
    }

    /// The thread counts the reference tests run on.
    pub const THREADS: [usize; 3] = [1, 3, 8];

    /// Asserts that `a` and `b` agree to a relative tolerance of `tol` of
    /// the largest magnitude in `b`.
    pub fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        let scale = b.iter().fold(1.0f64, |m, &v| m.max(v.abs()));
        for (k, (&x, &y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= tol * scale,
                "{what}: entry {k} differs: {x} vs {y} (scale {scale})"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_range_and_check() {
        assert_eq!(index_range::<i32>(&[]), (0, 0));
        assert_eq!(index_range(&[3i64, -1, 7, 2, 9, 9, 0, 1, 5, 4]), (-1, 9));
        assert!(check_indices(&[0i32, 1, 2], 3, "row").is_ok());
        assert_eq!(
            check_indices(&[0i32, 3], 3, "row"),
            Err(IndexError::new("row", 3))
        );
        assert!(check_indices(&[-1i32], 3, "row").is_err());
        assert!(check_indices::<i32>(&[], 0, "row").is_ok());
    }

    #[test]
    fn unordered_lists_of_every_entry_are_all() {
        let every: &[i32] = &[2, 0, 1];
        let all = |i: Indices<'_>| matches!(i, Indices::Range { start: 0, end: 3 });
        assert!(all(Indices::unordered(None, 3)));
        assert!(all(Indices::unordered(Some(every), 3)));
        assert!(matches!(
            Indices::unordered(Some(&every[1..]), 3),
            Indices::Listed([0, 1])
        ));
        assert!(all(Indices::ordered(None, 3)));
        assert!(matches!(
            Indices::ordered(Some(every), 3),
            Indices::Listed([2, 0, 1])
        ));
        assert!(Indices::all(3).check(3, "row").is_ok());
        assert!(Indices::all(4).check(3, "row").is_err());
    }

    #[test]
    fn masks_and_adding_at_indices() {
        let listed = Indices::Listed(&[2, 0, 2]);
        let range = Indices::all(4).part(1..3);
        assert!(Indices::all(3).is_all(3));
        assert!(!Indices::all(3).is_all(4) && !range.is_all(2) && !listed.is_all(3));
        assert_eq!(listed.mask(3), [true, false, true]);
        assert_eq!(range.mask(4), [false, true, true, false]);
        // a listed index twice gets its product once; a failure leaves a
        // listed `out` as it was
        let ones = |part: &mut [f64]| {
            part.iter_mut().for_each(|p| *p += 1.0);
            Ok::<(), ()>(())
        };
        let mut out = [0.5; 4];
        add_at(listed, &mut out[..3], ones).unwrap();
        add_at(range, &mut out, ones).unwrap();
        assert_eq!(out, [1.5, 1.5, 2.5, 0.5]);
        assert_eq!(add_at(listed, &mut out, |_| Err(7)), Err(7));
        assert_eq!(out, [1.5, 1.5, 2.5, 0.5]);
    }

    #[test]
    fn adding_at_repeated_unsorted_indices_adds_each_product_once() {
        // the product of index `i` is `10 * (i + 1)`; out is not zero
        let listed = [3, 1, 3, 0, 1, 3];
        let mut out = [0.25, -2.0, 7.0, 100.5];
        add_at(Indices::Listed(&listed), &mut out, |part: &mut [f64]| {
            for (p, &i) in part.iter_mut().zip(&listed) {
                *p += 10.0 * f64::from(i + 1);
            }
            Ok::<(), ()>(())
        })
        .unwrap();
        // numpy's `out[listed] += product`
        assert_eq!(out, [0.25 + 10.0, -2.0 + 20.0, 7.0, 100.5 + 40.0]);
    }

    #[test]
    fn category_column_shifts_and_skips() {
        assert_eq!(category_column::<false>(3, false), Some(3));
        assert_eq!(category_column::<true>(3, true), Some(2));
        assert_eq!(category_column::<true>(0, true), None);
        assert_eq!(category_column::<true>(-1, false), None);
    }

    #[test]
    fn partial_sums_accumulate_in_worker_order() {
        let mut out = vec![1.0f64; 10_000];
        partial_sums(5, &mut out, |w, partial| {
            for (i, p) in partial.iter_mut().enumerate() {
                *p += (w * 10_000 + i) as f64;
            }
        });
        for (i, &o) in out.iter().enumerate() {
            let expected: f64 = 1.0 + (0..5).map(|w| (w * 10_000 + i) as f64).sum::<f64>();
            assert_eq!(o, expected);
        }
        assert_eq!(
            try_partial_sums::<f64, &str>(3, &mut out, |w, _| if w == 1 {
                Err("bad")
            } else {
                Ok(())
            }),
            Err("bad")
        );
    }

    /// Checks the lane kernels on `N` lanes against plain sums; `c_ref`
    /// gives the center of entry `k` of lane `t`.
    fn check_lanes<S: Simd, C: Center<f64>, const N: usize, const SQUARE: bool>(
        simd: S,
        x: [&[f64]; N],
        c: [C; N],
        c_ref: impl Fn(usize, usize) -> f64,
        a: [f64; N],
        w: &[f64],
    ) {
        let term = |t: usize, k: usize| {
            let centered = x[t][k] - c_ref(t, k);
            if SQUARE {
                centered * centered
            } else {
                centered
            }
        };
        let dots = dot_lanes::<S, f64, C, N, SQUARE>(simd, x, c, w);
        for (t, &dot) in dots.iter().enumerate() {
            let expected: f64 = (0..w.len()).map(|k| term(t, k) * w[k]).sum();
            assert!((dot - expected).abs() < 1e-9, "dot of lane {t} of {N}");
        }
        let mut y = w.to_vec();
        axpy_lanes::<S, f64, C, N, SQUARE>(simd, x, c, a, &mut y);
        for k in 0..w.len() {
            let expected: f64 = w[k] + (0..N).map(|t| term(t, k) * a[t]).sum::<f64>();
            assert!(
                (y[k] - expected).abs() < 1e-9,
                "axpy entry {k} of {N} lanes"
            );
        }
    }

    #[test]
    fn lane_kernels_match_scalar() {
        use pulp::Arch;
        struct Check;
        impl pulp::WithSimd for Check {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                // lengths with and without a tail, with an odd number of
                // vectors, shorter than a vector, and empty
                for n in [37usize, 32, 6, 1, 0] {
                    let lane = |t: usize| (0..n).map(move |k| ((k * (t + 3)) % 11) as f64 * 0.5);
                    let x: [Vec<f64>; 4] = std::array::from_fn(|t| lane(t).collect());
                    let xs: [&[f64]; 4] = std::array::from_fn(|t| &x[t][..]);
                    let w: Vec<f64> = (0..n).map(|k| (k % 7) as f64 - 3.0).collect();
                    let per_entry: Vec<f64> = (0..n).map(|k| (k % 3) as f64).collect();
                    let per_entry = &per_entry[..];
                    let per_lane = [1.0, 0.0, 2.0, 3.0];
                    let a = [1.0, 2.0, 3.0, 4.0];
                    let lane_c = |t: usize, _: usize| per_lane[t];
                    let entry_c = |_: usize, k: usize| per_entry[k];
                    check_lanes::<S, _, 4, false>(simd, xs, per_lane, lane_c, a, &w);
                    check_lanes::<S, _, 4, true>(simd, xs, per_lane, lane_c, a, &w);
                    check_lanes::<S, _, 4, false>(simd, xs, [per_entry; 4], entry_c, a, &w);
                    check_lanes::<S, _, 4, true>(simd, xs, [per_entry; 4], entry_c, a, &w);
                    let (x1, c1, a1) = ([xs[2]], [per_lane[2]], [a[2]]);
                    check_lanes::<S, _, 1, false>(simd, x1, c1, |_, _| c1[0], a1, &w);
                    check_lanes::<S, _, 1, true>(simd, x1, [per_entry], entry_c, a1, &w);
                    let mut y = w.clone();
                    axpy(simd, 1.5, xs[0], &mut y);
                    assert!((0..n).all(|k| (y[k] - (w[k] + 1.5 * xs[0][k])).abs() < 1e-12));
                }
            }
        }
        Arch::new().dispatch(Check);
    }

    /// Checks that the lane kernels give every lane the same bits whether
    /// it is taken with three others or alone.
    fn check_grouping<S: Simd, C: Center<f64>, const SQUARE: bool>(
        simd: S,
        x: [&[f64]; 4],
        c: [C; 4],
        a: [f64; 4],
        w: &[f64],
    ) {
        let one = |t: usize| ([x[t]], [c[t]], [a[t]]);
        let dots = dot_lanes::<S, f64, C, 4, SQUARE>(simd, x, c, w);
        let dots_at = dot_lanes_at::<f64, C, 4, SQUARE>(x.map(ArrayView1::from), 0..w.len(), c, w);
        let mut y = w.to_vec();
        axpy_lanes::<S, f64, C, 4, SQUARE>(simd, x, c, a, &mut y);
        let mut y_at = w.to_vec();
        axpy_lanes_at::<f64, C, 4, SQUARE>(x.map(ArrayView1::from), 0..w.len(), c, a, &mut y_at);
        let (mut y1, mut y1_at) = (w.to_vec(), w.to_vec());
        for t in 0..4 {
            let (x1, c1, a1) = one(t);
            assert_eq!(
                dot_lanes::<S, f64, C, 1, SQUARE>(simd, x1, c1, w)[0],
                dots[t]
            );
            let x1_at = x1.map(ArrayView1::from);
            let dot_at = dot_lanes_at::<f64, C, 1, SQUARE>(x1_at, 0..w.len(), c1, w);
            assert_eq!(dot_at[0], dots_at[t]);
            axpy_lanes::<S, f64, C, 1, SQUARE>(simd, x1, c1, a1, &mut y1);
            axpy_lanes_at::<f64, C, 1, SQUARE>(x1_at, 0..w.len(), c1, a1, &mut y1_at);
        }
        assert_eq!(y1, y, "axpy of {} entries", w.len());
        assert_eq!(y1_at, y_at, "indexed axpy of {} entries", w.len());
    }

    /// Lanes are grouped in fours only for speed: a lane gets the same
    /// arithmetic in a group as alone, and an axpy adds the lanes to an
    /// entry in the same order, so the grouping does not change results.
    #[test]
    fn lane_grouping_does_not_change_results() {
        use pulp::Arch;
        struct Check;
        impl pulp::WithSimd for Check {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: Simd>(self, simd: S) {
                for n in [37usize, 32, 6, 1, 0] {
                    let lane = |t: usize| (0..n).map(move |k| ((k * (t + 3)) % 11) as f64 * 0.37);
                    let x: [Vec<f64>; 4] = std::array::from_fn(|t| lane(t).collect());
                    let xs: [&[f64]; 4] = std::array::from_fn(|t| &x[t][..]);
                    let w: Vec<f64> = (0..n).map(|k| (k % 7) as f64 * 0.31 - 1.1).collect();
                    let per_entry: Vec<f64> = (0..n).map(|k| (k % 3) as f64 * 0.7).collect();
                    let per_lane = [1.3, 0.0, 2.1, 3.7];
                    let a = [1.1, 2.3, 3.7, 4.9];
                    check_grouping::<S, _, false>(simd, xs, per_lane, a, &w);
                    check_grouping::<S, _, true>(simd, xs, per_lane, a, &w);
                    check_grouping::<S, _, false>(simd, xs, [&per_entry[..]; 4], a, &w);
                    check_grouping::<S, _, true>(simd, xs, [&per_entry[..]; 4], a, &w);
                    check_grouping::<S, _, false>(simd, xs, [(); 4], a, &w);
                }
            }
        }
        Arch::new().dispatch(Check);
    }

    #[test]
    fn blocks_cover_the_range_and_split_into_shares() {
        let plan = Blocks::new(3..20, 5);
        assert_eq!(plan.len(), 4);
        assert_eq!(
            plan.iter().collect::<Vec<_>>(),
            [3..8, 8..13, 13..18, 18..20]
        );
        assert_eq!(
            plan.par_iter().collect::<Vec<_>>(),
            plan.iter().collect::<Vec<_>>()
        );
        assert_eq!(Blocks::new(4..4, 5).len(), 0);
        for n_parts in 1..7 {
            let shares: Vec<Range<usize>> = (0..n_parts)
                .flat_map(|w| plan.part(w, n_parts).iter())
                .collect();
            assert_eq!(shares, plan.iter().collect::<Vec<_>>(), "{n_parts} parts");
        }
        // as many parts as blocks: one block each
        assert_eq!(plan.part(2, 4), Blocks::new(13..18, 5));
    }

    #[test]
    fn indices_pack_and_gather() {
        let data: Vec<f64> = (0..12).map(|v| v as f64).collect();
        let c_order = ArrayView2::from_shape((4, 3), &data).unwrap();
        let f_order = c_order.t().as_standard_layout().into_owned();
        let center = [1.0, 2.0, 3.0];
        let listed = Indices::Listed(&[3, 2, 0]).part(1..3);
        let range = Indices::all(4).part(1..3);
        assert_eq!((listed.len(), listed.get(0), listed.get(1)), (2, 2, 0));
        assert_eq!((range.len(), range.get(0), range.get(1)), (2, 1, 2));
        for x in [c_order, f_order.t()] {
            let op = Centered {
                x,
                center: Some(&center),
            };
            let mut dst = [0.0; 2];
            op.pack_column(1, listed, &mut dst);
            assert_eq!(dst, [7.0 - 2.0, 1.0 - 2.0]);
            op.pack_column(2, range, &mut dst);
            assert_eq!(dst, [5.0 - 3.0, 8.0 - 3.0]);
            let plain = Centered { x, center: None };
            plain.pack_column(2, Indices::all(4).part(2..4), &mut dst);
            assert_eq!(dst, [8.0, 11.0]);
        }
        let mut buf = Vec::new();
        assert_eq!(range.gather(&data, &mut buf), &[1.0, 2.0]);
        assert_eq!(listed.gather(&data, &mut buf), &[2.0, 0.0]);
    }

    #[test]
    fn for_each_runs_serially_in_order_or_in_parallel() {
        for parallel in [false, true] {
            let mut out = vec![0usize; 1000];
            let order = std::sync::Mutex::new(Vec::new());
            for_each(out.par_iter_mut().enumerate(), parallel, |(i, o)| {
                *o = i + 1;
                if !parallel {
                    order.lock().unwrap().push(i);
                }
            });
            assert!(out.iter().enumerate().all(|(i, &o)| o == i + 1));
            if !parallel {
                assert_eq!(*order.lock().unwrap(), (0..1000).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn mirror_fills_upper_triangle() {
        for m in [3usize, 150] {
            let mut out: Vec<f64> = (0..m * m)
                .map(|k| if k / m >= k % m { k as f64 } else { 0.0 })
                .collect();
            mirror_lower_triangle(ArrayViewMut2::from_shape((m, m), &mut out[..]).unwrap());
            for i in 0..m {
                for j in 0..m {
                    assert_eq!(out[i * m + j], out[j * m + i]);
                }
            }
        }
    }

    #[test]
    fn row_partials_match_serial() {
        let n = 100_000;
        let idx: Vec<usize> = (0..n).map(|i| (i * 7919) % 1000).collect();
        let mut serial = vec![0.0f64; 1000];
        for &i in &idx {
            serial[i] += 1.0;
        }
        for threads in testing::THREADS {
            let mut out = vec![0.0f64; 1000];
            testing::with_threads(threads, || {
                row_partials::<_, ()>(n, &mut out, |r, out| {
                    for &i in &idx[r] {
                        out[i] += 1.0;
                    }
                    Ok(())
                })
                .unwrap()
            });
            assert_eq!(out, serial);
        }
    }
}
