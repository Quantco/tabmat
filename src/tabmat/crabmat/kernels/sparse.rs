//! Kernels for `tabmat.SparseMatrix`: the sandwich product
//! `A.T @ diag(d) @ A` of a sparse matrix, the cross sandwich
//! `A.T @ diag(d) @ (B - center)` with a dense `B`, the matrix-vector
//! products of the CSR and CSC representations and the weighted column sums
//! of squares used for standardisation.
//!
//! The sparse matrices are [`Compressed`]: the `data`, `indices` and
//! `indptr` arrays of scipy's CSR/CSC formats. Every kernel validates what
//! it reads: the O(1) part of the structure ([`Compressed::check`]), the row
//! and column selections ([`Indices`]) and the stored indices. A malformed
//! matrix is reported like any other index outside its axis, as an
//! [`IndexError`] naming `indptr` or the `stored` indices. The sandwich
//! kernels check `indptr` and the stored indices up front (a vectorised
//! pass, negligible next to their quadratic work) and index without checks
//! in their inner loops. The matrix-vector products are a single pass over
//! the nonzeros themselves, where every form of separate validation pass
//! measured slower than the bounds check of the gather it would remove, so
//! they check inside the loop.
//!
//! # `sandwich_dense`
//!
//! `A[rows, a_cols].T @ diag(d[rows]) @ (B - center)[rows, b_cols]` is the
//! one kernel with a SIMD inner loop. The rows are processed in blocks of
//! [`ROW_BLOCK`] and the dense columns in blocks of [`DENSE_COL_BLOCK`]; for
//! each block pair (a [`Blocks`] plan per axis) the d-scaled, centered dense
//! block is packed into a row-major panel `R` ([`pack_rows`], one panel per
//! worker), then every nonzero `A[k, i]` of the block adds
//! `A[k, i] * R[k, :]` into row `i` of the worker's private copy of the
//! result, an axpy over the dense columns written with `pulp` (portable SIMD
//! with runtime dispatch). The workers split the
//! row blocks statically, like the OpenMP loop of the C++ version, and their
//! copies are summed in worker order ([`partial_sums`]) instead of with
//! atomic adds, so the result does not depend on thread timing.

use std::borrow::Cow;
use std::ops::Range;

use ndarray::{Array2, ArrayViewMut2};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use super::{
    axpy, check_indices, mirror_lower_triangle, partial_sums, Blocks, Centered, Float, Index,
    IndexError, Indices, SimdFloat,
};

/// Rows of `A` and `B` per block of [`sandwich_dense`].
const ROW_BLOCK: usize = 128;

/// Columns of the dense `B` per block of [`sandwich_dense`].
const DENSE_COL_BLOCK: usize = 128;

/// Nonzeros per parallel task of the matrix-vector kernels: the rows (or
/// columns) of a task are sized from the average number of nonzeros per
/// row, so that a matrix with few long columns is still split between the
/// threads.
const TASK_NNZ: usize = 1 << 14;

/// "Not selected" marker in the column maps.
const NONE: u32 = u32::MAX;

// ---------------------------------------------------------------------------
// Sparse matrix access
// ---------------------------------------------------------------------------

/// A compressed sparse matrix: `indptr[p]..indptr[p + 1]` are the entries
/// of the compressed row (CSR) or column (CSC) `p` of the `n_major`, with
/// `indices` their column (CSR) or row (CSC) out of `n_minor` and `data`
/// their value. The arrays are as Python passed them: each kernel checks
/// the structure ([`Self::check`]) before it reads it.
#[derive(Clone, Copy)]
pub struct Compressed<'a, I, F> {
    pub data: &'a [F],
    pub indices: &'a [I],
    pub indptr: &'a [I],
    /// The number of compressed rows (CSR) or columns (CSC).
    pub n_major: usize,
    /// The length of the other axis, which the stored indices index.
    pub n_minor: usize,
}

impl<I: Index, F: Float> Compressed<'_, I, F> {
    /// Checks that `indptr` has `n_major + 1` entries and that `data` and
    /// `indices` hold the `indptr[-1]` nonzeros: the O(1) part of the
    /// structure. Whether `indptr` is non-decreasing is left to
    /// [`Self::check_monotone`] (a pass over `indptr`, worth it for the
    /// sandwich kernels) or to [`Self::entries_checked`] (row by row, for
    /// the single-pass kernels, where the separate pass measured 1.5x
    /// slower at 12 threads on rows with three nonzeros).
    pub fn check(&self) -> Result<(), IndexError> {
        if self.indptr.len() != self.n_major + 1 {
            return Err(IndexError::new("indptr", self.indptr.len()));
        }
        let nnz = self.nnz();
        let len = self.indices.len().min(self.data.len());
        if self.indptr[0] < I::default() || nnz > len {
            return Err(IndexError::new("indptr", len));
        }
        Ok(())
    }

    /// Checks (in parallel) that `indptr` is non-decreasing, so that
    /// [`Self::entries`] cannot fail afterwards.
    pub fn check_monotone(&self) -> Result<(), IndexError> {
        let indptr = self.indptr;
        let monotone = (1..indptr.len())
            .into_par_iter()
            .with_min_len(1 << 16)
            .all(|i| indptr[i - 1] <= indptr[i]);
        if monotone {
            Ok(())
        } else {
            Err(IndexError::new("indptr", self.nnz()))
        }
    }

    /// Checks that the stored indices are entries of the minor axis.
    pub fn check_stored(&self) -> Result<(), IndexError> {
        check_indices(&self.indices[..self.nnz()], self.n_minor, "stored")
    }

    /// The indices and values of compressed row or column `p`, for a matrix
    /// that passed [`Self::check_monotone`].
    #[inline(always)]
    pub fn entries(&self, p: usize) -> (&[I], &[F]) {
        let start = self.indptr[p].as_usize();
        let end = self.indptr[p + 1].as_usize();
        (&self.indices[start..end], &self.data[start..end])
    }

    /// The indices and values of compressed row or column `p`, or `None`
    /// if `indptr` is malformed there (decreasing, or beyond the arrays).
    #[inline(always)]
    pub fn entries_checked(&self, p: usize) -> Option<(&[I], &[F])> {
        let start = self.indptr.get(p)?.as_usize();
        let end = self.indptr.get(p + 1)?.as_usize();
        Some((self.indices.get(start..end)?, self.data.get(start..end)?))
    }

    /// Number of stored entries, `indptr[-1]`.
    pub fn nnz(&self) -> usize {
        self.indptr[self.indptr.len() - 1].as_usize()
    }

    /// Rows (or columns) per parallel task: about [`TASK_NNZ`] nonzeros.
    fn task_len(&self) -> usize {
        let n_major = self.n_major;
        (TASK_NNZ * n_major / self.nnz().max(1)).clamp(1, n_major.max(1))
    }
}

/// Map from an index of an axis of `len` entries to its position in `sel`
/// (`NONE` if absent); `sel` has been checked against `len`.
fn position_map(sel: Indices<'_>, len: usize) -> Vec<u32> {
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

/// Indicator of the entries of `sel` out of `len`; `sel` has been checked
/// against `len`.
fn included_mask(sel: Indices<'_>, len: usize) -> Vec<bool> {
    let mut mask = vec![false; len];
    match sel {
        Indices::Range { start, end } => mask[start..end].fill(true),
        Indices::Listed(idx) => {
            for &i in idx {
                mask[i.as_usize()] = true;
            }
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// sandwich: A.T @ diag(d) @ A
// ---------------------------------------------------------------------------

/// `A[rows, cols].T @ diag(d[rows]) @ A[rows, cols]`, a square matrix with a
/// row per selected column, for `a` the CSC and `at` the CSR representation
/// of the same matrix `A`. `d` has an entry per row of `A`. An index outside
/// `A`, or a malformed `a` or `at`, is an error.
///
/// For every selected column `j` (a row of the result) the entries `A[k, j]`
/// of that column are walked, and for every selected row `k` the entries
/// `A[k, i]` of that row with `i <= j` (the CSR indices are sorted) are
/// accumulated into `out[j, i]`: the lower triangle, which is then mirrored.
/// The rows of the result are independent, so they are computed in
/// parallel. The rows are looked up in a mask and the columns in a map from
/// a column to its position in `cols` (or `NONE`), built for all rows or
/// columns as for a list of them.
pub fn sandwich<I: Index, F: Float>(
    a: Compressed<'_, I, F>,
    at: Compressed<'_, I, F>,
    d: &[F],
    rows: Indices<'_>,
    cols: Indices<'_>,
) -> Result<Array2<F>, IndexError> {
    let (n, n_cols) = (a.n_minor, a.n_major);
    assert!(
        at.n_major == n && at.n_minor == n_cols,
        "a and at have one shape"
    );
    assert_eq!(d.len(), n, "d has an entry per row of A");
    a.check()?;
    at.check()?;
    a.check_monotone()?;
    at.check_monotone()?;
    rows.check(n, "row")?;
    cols.check(n_cols, "column")?;
    let m = cols.len();
    let mut result = Array2::from_elem((m, m), F::default());
    if m == 0 || rows.len() == 0 {
        return Ok(result);
    }
    a.check_stored()?;
    at.check_stored()?;
    let row_included = included_mask(rows, n);
    let col_map = position_map(cols, n_cols);
    let cols = cols.as_slice();
    let out = result.as_slice_mut().expect("standard layout");
    out.par_chunks_mut(m).enumerate().for_each(|(cj, out_row)| {
        let j = cols[cj].as_usize();
        let (a_rows, a_vals) = a.entries(j);
        for (&k, &a_val) in a_rows.iter().zip(a_vals) {
            let k = k.as_usize();
            // SAFETY: `k` is a checked row index of the matrix, and
            // `row_included` and `d` have an entry per row (built and
            // asserted above).
            if !unsafe { *row_included.get_unchecked(k) } {
                continue;
            }
            let a_val = a_val * unsafe { *d.get_unchecked(k) };
            let (at_cols, at_vals) = at.entries(k);
            for (&i, &at_val) in at_cols.iter().zip(at_vals) {
                let i = i.as_usize();
                if i > j {
                    break;
                }
                // SAFETY: `i` is a checked column index and `col_map` has an
                // entry per column (built above).
                let ci = unsafe { *col_map.get_unchecked(i) };
                if ci == NONE {
                    continue;
                }
                // SAFETY: `position_map` only stores positions below
                // `cols.len() == m`, the length of `out_row`.
                unsafe { *out_row.get_unchecked_mut(ci as usize) += at_val * a_val };
            }
        }
    });
    mirror_lower_triangle(ArrayViewMut2::from_shape((m, m), out).expect("square"));
    Ok(result)
}

// ---------------------------------------------------------------------------
// sandwich_dense: A.T @ diag(d) @ (B - center)
// ---------------------------------------------------------------------------

/// Packs `d[rows[k]] * (B[rows[k], cols[j]] - mu[cols[j]])` into
/// `dst[k * stride + j]`, row-major, for `mu` the center of `B` as a vector
/// (zeros without a center): the d-scaled, centered dense block of one
/// `(Rk, Cj)` step of `sandwich_dense`.
///
/// # Safety
/// Every entry of `rows` is a row of `b` with an entry in `d`, every entry
/// of `cols` a column of `b` with an entry in `mu`: the loads are unchecked.
#[inline(always)]
unsafe fn pack_rows<I: Index, F: Float>(
    b: Centered<'_, F>,
    rows: &[I],
    cols: &[I],
    d: &[F],
    mu: &[F],
    dst: &mut [F],
    stride: usize,
) {
    for (drow, &k) in dst.chunks_mut(stride).zip(rows) {
        let k = k.as_usize();
        // SAFETY: the caller's contract.
        let dk = unsafe { *d.get_unchecked(k) };
        for (dst, &j) in drow.iter_mut().zip(cols) {
            let j = j.as_usize();
            *dst = dk * (unsafe { b.get(k, j) - *mu.get_unchecked(j) });
        }
    }
}

/// The arithmetic of one `(Rk, Cj)` step of `sandwich_dense`, as the
/// operation `pulp` dispatches to the instruction set detected at run time:
/// every nonzero `A[k, i]` of the block's rows `rows` adds `A[k, i] * R[k, :]`
/// to row `i` of `outtemp` (columns `cj`), an axpy over the packed panel `r`
/// of the d-scaled, centered dense block.
struct CsrDenseBlock<'a, I, F> {
    a: Compressed<'a, I, F>,
    rows: &'a [i32],
    acol_map: &'a [u32],
    r: &'a [F],
    outtemp: &'a mut [F],
    out_stride: usize,
    cj: Range<usize>,
}

impl<I: Index, F: SimdFloat> WithSimd for CsrDenseBlock<'_, I, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let CsrDenseBlock {
            a,
            rows,
            acol_map,
            r,
            outtemp,
            out_stride,
            cj,
        } = self;
        let jlen = cj.len();
        for (rrow, &k) in r.chunks(DENSE_COL_BLOCK).zip(rows) {
            let rrow = &rrow[..jlen];
            let (a_cols, a_vals) = a.entries(k.as_usize());
            for (&i, &q) in a_cols.iter().zip(a_vals) {
                let ci = acol_map[i.as_usize()];
                if ci == NONE {
                    continue;
                }
                let outrow = &mut outtemp[ci as usize * out_stride + cj.start..][..jlen];
                axpy(simd, q, rrow, outrow);
            }
        }
    }
}

/// `A[rows, a_cols].T @ diag(d[rows]) @ (B - center)[rows, b_cols]`, a
/// `len(a_cols) x len(b_cols)` matrix, for `a` in CSR format and `b` any
/// strided view with an optional center. `b` and `d` have an entry per row
/// of `A`. An index outside `A` or `B`, or a malformed `a`, is an error.
///
/// The rows and the columns of `b` are walked as lists and the columns of
/// `a` looked up in a map from a column to its position in `a_cols` (or
/// `NONE`), built for all rows or columns as for a list of them.
pub fn sandwich_dense<I: Index, F: SimdFloat>(
    a: Compressed<'_, I, F>,
    b: Centered<'_, F>,
    d: &[F],
    rows: Indices<'_>,
    a_cols: Indices<'_>,
    b_cols: Indices<'_>,
) -> Result<Array2<F>, IndexError> {
    let n = a.n_major;
    assert_eq!(b.nrows(), n, "b has an entry per row of A");
    assert_eq!(d.len(), n, "d has an entry per row of A");
    a.check()?;
    a.check_monotone()?;
    rows.check(n, "row")?;
    a_cols.check(a.n_minor, "A column")?;
    b_cols.check(b.ncols(), "B column")?;
    let mut result = Array2::from_elem((a_cols.len(), b_cols.len()), F::default());
    if rows.len() == 0 || a_cols.len() == 0 || b_cols.len() == 0 || a.nnz() == 0 {
        return Ok(result);
    }
    a.check_stored()?;
    let acol_map = position_map(a_cols, a.n_minor);
    let (rows, b_cols) = (rows.as_slice(), b_cols.as_slice());
    let (rows, acol_map, b_cols) = (&rows[..], &acol_map[..], &b_cols[..]);
    let out = result.as_slice_mut().expect("standard layout");
    // the per-thread partial results have the layout of out
    let out_stride = b_cols.len();
    let arch = Arch::new();
    // the center as a vector with one entry per column of b
    let mu: Cow<'_, [F]> = match b.center {
        Some(c) => Cow::Borrowed(c),
        None => Cow::Owned(vec![F::default(); b.ncols()]),
    };

    // The block plan: the row blocks Rk, split statically between the
    // workers (OpenMP's static schedule), each accumulating into its own
    // copy of out, and within each the dense column blocks Cj.
    let x_rows = Blocks::new(0..rows.len(), ROW_BLOCK);
    let b_blocks = Blocks::new(0..b_cols.len(), DENSE_COL_BLOCK);
    let n_workers = x_rows.len().min(rayon::current_num_threads()).max(1);
    partial_sums(n_workers, out, |w, outtemp| {
        let mut panel = vec![F::default(); ROW_BLOCK * DENSE_COL_BLOCK];
        for rk in x_rows.part(w, n_workers).iter() {
            for cj in b_blocks.iter() {
                // Packed row-major through the view's strides (for an
                // F-ordered b this reads one element of each of the block's
                // columns per row, which the cache handles better than
                // packing column by column did).
                // SAFETY: `rows` was checked against the rows of `a`, which
                // `b` and `d` have, `b_cols` against the columns of `b`, and
                // `mu` has an entry per column of `b`.
                unsafe {
                    pack_rows(
                        b,
                        &rows[rk.clone()],
                        &b_cols[cj.clone()],
                        d,
                        &mu,
                        &mut panel,
                        DENSE_COL_BLOCK,
                    )
                };
                let r = &panel[..];
                arch.dispatch(CsrDenseBlock {
                    a,
                    rows: &rows[rk.clone()],
                    acol_map,
                    r,
                    outtemp,
                    out_stride,
                    cj,
                });
            }
        }
    });
    Ok(result)
}

// ---------------------------------------------------------------------------
// Matrix-vector products
// ---------------------------------------------------------------------------

/// `out[rows] += X[rows, cols] @ v[cols]` for `x` the CSR representation
/// of `X`: `out` has an entry per row and `v` per column. The entries of
/// `out` that are not selected are left as they are. An index outside `X`,
/// or a malformed `x`, is an error.
pub fn matvec<I: Index, F: Float>(
    x: Compressed<'_, I, F>,
    v: &[F],
    rows: Indices<'_>,
    cols: Indices<'_>,
    out: &mut [F],
) -> Result<(), IndexError> {
    rows.check(x.n_major, "row")?;
    cols.check(x.n_minor, "column")?;
    product(x, v, rows, cols, out)
}

/// `out[cols] += X[rows, cols].T @ v[rows]` for `x` the CSC representation
/// of `X`: `out` has an entry per column and `v` per row, and the same
/// conventions as for [`matvec`] apply.
pub fn transpose_matvec<I: Index, F: Float>(
    x: Compressed<'_, I, F>,
    v: &[F],
    rows: Indices<'_>,
    cols: Indices<'_>,
    out: &mut [F],
) -> Result<(), IndexError> {
    rows.check(x.n_minor, "row")?;
    cols.check(x.n_major, "column")?;
    product(x, v, cols, rows, out)
}

/// `out[major] += x[major, minor] @ v[minor]` over the compressed rows or
/// columns `major` of `x` (`out` has an entry per compressed row or column,
/// `v` per entry of the other axis), with the selections checked.
///
/// The minor axis is restricted with a mask, built for all of it as for a
/// list of all of it. All of the major axis, or a range of it, is added to
/// `out` directly; a list cannot be, as it is not known to be free of
/// duplicates, so its products go to a buffer with an entry per listed
/// index, which is then added to `out` one entry after the other.
fn product<I: Index, F: Float>(
    x: Compressed<'_, I, F>,
    v: &[F],
    major: Indices<'_>,
    minor: Indices<'_>,
    out: &mut [F],
) -> Result<(), IndexError> {
    assert_eq!(v.len(), x.n_minor, "v has an entry per minor index of x");
    assert_eq!(
        out.len(),
        x.n_major,
        "out has an entry per major index of x"
    );
    x.check()?;
    let whole = |sel: Indices<'_>, len: usize| matches!(sel, Indices::Range { start: 0, end } if end == len);
    if whole(major, x.n_major) && whole(minor, x.n_minor) {
        return accumulate::<I, F, false>(x, v, &[], &[], out);
    }
    let included = included_mask(minor, x.n_minor);
    let listed = major.as_slice();
    match major {
        Indices::Range { start, end } => {
            accumulate::<I, F, true>(x, v, &listed, &included, &mut out[start..end])
        }
        Indices::Listed(_) => {
            let mut selected = vec![F::default(); listed.len()];
            accumulate::<I, F, true>(x, v, &listed, &included, &mut selected)?;
            for (&p, value) in listed.iter().zip(selected) {
                out[p.as_usize()] += value;
            }
            Ok(())
        }
    }
}

/// `out[p] += x[major[p], :] . v` over the entries of each compressed row
/// (CSR: `X @ v`) or column (CSC: `X.T @ v`), restricted to the minor
/// indices flagged in `included`: the loop of [`product`]. Without
/// `RESTRICTED` all compressed rows (in order) and all entries take part and
/// `major` and `included` are unused, so that the unrestricted products
/// compile to the plain loop. `major` has been checked against the
/// compressed dimension and `x` against its structure; the stored indices
/// are checked against `v` (and `included`) in the loop, and the order of
/// `indptr` row by row.
fn accumulate<I: Index, F: Float, const RESTRICTED: bool>(
    x: Compressed<'_, I, F>,
    v: &[F],
    major: &[i32],
    included: &[bool],
    out: &mut [F],
) -> Result<(), IndexError> {
    // `v` and `included` sliced to one length, so that the bounds check of
    // `v.get` covers `included` too; `included` is unused (and left empty)
    // without `RESTRICTED`.
    let (v, included) = if RESTRICTED {
        let n_minor = v.len().min(included.len());
        (&v[..n_minor], &included[..n_minor])
    } else {
        (v, &included[..0])
    };
    let minor = IndexError::new("stored", v.len());
    let indptr = IndexError::new("indptr", x.nnz());
    let task_len = x.task_len();
    out.par_chunks_mut(task_len)
        .enumerate()
        .try_for_each(move |(c, out)| {
            for (k, o) in out.iter_mut().enumerate() {
                let p = c * task_len + k;
                let p = if RESTRICTED { major[p].as_usize() } else { p };
                let Some((minor_idx, vals)) = x.entries_checked(p) else {
                    return Err(indptr);
                };
                let mut acc = *o;
                for (&q, &xv) in minor_idx.iter().zip(vals) {
                    let q = q.as_usize();
                    let Some(&vq) = v.get(q) else {
                        return Err(minor);
                    };
                    if !RESTRICTED || included[q] {
                        acc += xv * vq;
                    }
                }
                *o = acc;
            }
            Ok(())
        })
}

/// `out[j] = sum_i weights[i] * X[i, j]**2` for `x` the CSC representation
/// of `X`: `out` has one entry per column of `X`, `weights` per row. The
/// O(1) structure of `x` is checked up front, the stored indices against
/// `weights` and the order of `indptr` in the loop.
pub fn weighted_square_sums<I: Index, F: Float>(
    x: Compressed<'_, I, F>,
    weights: &[F],
    out: &mut [F],
) -> Result<(), IndexError> {
    assert_eq!(
        weights.len(),
        x.n_minor,
        "weights has an entry per row of X"
    );
    assert_eq!(out.len(), x.n_major, "out has an entry per column of X");
    x.check()?;
    let row = IndexError::new("stored", weights.len());
    let indptr = IndexError::new("indptr", x.nnz());
    let task_len = x.task_len();
    out.par_chunks_mut(task_len)
        .enumerate()
        .try_for_each(move |(c, out)| {
            for (k, o) in out.iter_mut().enumerate() {
                let Some((rows, vals)) = x.entries_checked(c * task_len + k) else {
                    return Err(indptr);
                };
                let mut acc = F::default();
                for (&i, &v) in rows.iter().zip(vals) {
                    acc += *weights.get(i.as_usize()).ok_or(row)? * (v * v);
                }
                *o = acc;
            }
            Ok(())
        })
}

#[cfg(test)]
mod tests {
    //! The kernels against plain reference loops over a dense copy of the
    //! sparse matrix, for both index types, subsets, both layouts of the
    //! dense operand, with and without a center, and several thread counts.

    use ndarray::Array2;

    use super::super::testing::{assert_close, with_threads, Rng, THREADS};
    use super::*;

    /// A random sparse matrix as a dense array plus its CSR and CSC arrays
    /// (sorted indices, as scipy produces).
    struct Sparse {
        dense: Array2<f64>,
        csr: (Vec<f64>, Vec<i64>, Vec<i64>),
        csc: (Vec<f64>, Vec<i64>, Vec<i64>),
    }

    fn random_sparse(rng: &mut Rng, n: usize, m: usize, density: f64) -> Sparse {
        let mut dense = Array2::<f64>::zeros((n, m));
        for i in 0..n {
            for j in 0..m {
                if rng.uniform() < density {
                    dense[[i, j]] = rng.value(0.5);
                }
            }
        }
        let compress = |major: usize, minor: usize, at: &dyn Fn(usize, usize) -> f64| {
            let (mut data, mut indices, mut indptr) = (vec![], vec![], vec![0i64]);
            for p in 0..major {
                for q in 0..minor {
                    let v = at(p, q);
                    if v != 0.0 {
                        data.push(v);
                        indices.push(q as i64);
                    }
                }
                indptr.push(data.len() as i64);
            }
            (data, indices, indptr)
        };
        let csr = compress(n, m, &|i, j| dense[[i, j]]);
        let csc = compress(m, n, &|j, i| dense[[i, j]]);
        Sparse { dense, csr, csc }
    }

    fn as_i32(v: &[i64]) -> Vec<i32> {
        v.iter().map(|&x| x as i32).collect()
    }

    fn compressed<I: Index>(
        arrays: &(Vec<f64>, Vec<I>, Vec<I>),
        n_minor: usize,
    ) -> Compressed<'_, I, f64> {
        Compressed {
            data: &arrays.0,
            indices: &arrays.1,
            indptr: &arrays.2,
            n_major: arrays.2.len() - 1,
            n_minor,
        }
    }

    /// The selection a list stands for: `None` (all) if it is the whole
    /// axis, which the lists of these tests are in order.
    fn selection(idx: &[i32], len: usize) -> Option<&[i32]> {
        (idx.len() != len).then_some(idx)
    }

    fn run_all<I: Index>(
        rng: &mut Rng,
        sp: &Sparse,
        n: usize,
        m: usize,
        csr: &(Vec<f64>, Vec<I>, Vec<I>),
        csc: &(Vec<f64>, Vec<I>, Vec<I>),
    ) {
        let a = compressed(csc, n);
        let at = compressed(csr, m);
        let d = rng.values(n, 1.0);
        let r = 7;
        let b_data = Array2::from_shape_vec((n, r), rng.values(n * r, 4.0)).unwrap();
        let b_f = b_data.t().as_standard_layout().t().to_owned();
        let center: Vec<f64> = (0..r).map(|j| b_data.column(j).mean().unwrap()).collect();
        let v_rows = rng.values(n, 0.0);
        let v_cols = rng.values(m, 0.0);
        let all_rows: Vec<i32> = (0..n as i32).collect();
        let all_cols: Vec<i32> = (0..m as i32).collect();
        let sub_rows = rng.subset(n);
        let sub_cols = rng.subset(m);
        let all_b: Vec<i32> = (0..r as i32).collect();
        let sub_b = rng.subset(r);
        let dense = &sp.dense;

        for (rows, cols, b_cols) in [
            (&all_rows, &all_cols, &all_b),
            (&sub_rows, &sub_cols, &sub_b),
        ] {
            let row_sel = Indices::unordered(selection(rows, n), n);
            let col_sel = Indices::ordered(selection(cols, m), m);
            let b_sel = Indices::ordered(selection(b_cols, r), r);
            // reference sandwich
            let mc = cols.len();
            let mut expected = vec![0.0; mc * mc];
            for (ci, &i) in cols.iter().enumerate() {
                for (cj, &j) in cols.iter().enumerate() {
                    expected[ci * mc + cj] = rows
                        .iter()
                        .map(|&k| {
                            let k = k.as_usize();
                            d[k] * dense[[k, i.as_usize()]] * dense[[k, j.as_usize()]]
                        })
                        .sum();
                }
            }
            for threads in THREADS {
                let mut first = None;
                for _ in 0..2 {
                    let out =
                        with_threads(threads, || sandwich(a, at, &d, row_sel, col_sel).unwrap());
                    let out = out.into_raw_vec_and_offset().0;
                    assert_close(&out, &expected, 1e-12, "sandwich");
                    match &first {
                        None => first = Some(out),
                        Some(f) => assert!(*f == out, "run-to-run difference"),
                    }
                }
            }
            // csr x dense, both layouts, with and without a center
            for (name, b) in [("C", &b_data), ("F", &b_f)] {
                for center in [None, Some(&center[..])] {
                    let nbc = b_cols.len();
                    let mut expected = vec![0.0; mc * nbc];
                    for (ci, &i) in cols.iter().enumerate() {
                        for (cj, &j) in b_cols.iter().enumerate() {
                            let j = j.as_usize();
                            let mu = center.map_or(0.0, |c| c[j]);
                            expected[ci * nbc + cj] = rows
                                .iter()
                                .map(|&k| {
                                    let k = k.as_usize();
                                    d[k] * dense[[k, i.as_usize()]] * (b[[k, j]] - mu)
                                })
                                .sum();
                        }
                    }
                    let bop = Centered {
                        x: b.view(),
                        center,
                    };
                    for threads in THREADS {
                        let mut first = None;
                        for _ in 0..2 {
                            let out = with_threads(threads, || {
                                sandwich_dense(at, bop, &d, row_sel, col_sel, b_sel).unwrap()
                            });
                            let out = out.into_raw_vec_and_offset().0;
                            assert_close(&out, &expected, 1e-12, &format!("sandwich_dense {name}"));
                            match &first {
                                None => first = Some(out),
                                Some(f) => assert!(*f == out, "run-to-run difference"),
                            }
                        }
                    }
                }
            }
            // matvecs, adding to an `out` of ones at the selection
            let exp_csr: Vec<f64> = rows
                .iter()
                .map(|&i| {
                    cols.iter()
                        .map(|&j| dense[[i.as_usize(), j.as_usize()]] * v_cols[j.as_usize()])
                        .sum()
                })
                .collect();
            let exp_csc: Vec<f64> = cols
                .iter()
                .map(|&j| {
                    rows.iter()
                        .map(|&i| dense[[i.as_usize(), j.as_usize()]] * v_rows[i.as_usize()])
                        .sum()
                })
                .collect();
            let (mut exp_r, mut exp_c) = (vec![1.0; n], vec![1.0; m]);
            for (&i, e) in rows.iter().zip(&exp_csr) {
                exp_r[i.as_usize()] += e;
            }
            for (&j, e) in cols.iter().zip(&exp_csc) {
                exp_c[j.as_usize()] += e;
            }
            let (row_out, col_out) = (
                Indices::ordered(selection(rows, n), n),
                Indices::ordered(selection(cols, m), m),
            );
            for threads in THREADS {
                let mut out_r = vec![1.0; n];
                let mut out_c = vec![1.0; m];
                with_threads(threads, || {
                    matvec(at, &v_cols, row_out, col_sel, &mut out_r).unwrap();
                    transpose_matvec(a, &v_rows, row_sel, col_out, &mut out_c).unwrap();
                });
                assert_close(&out_r, &exp_r, 1e-12, "matvec");
                assert_close(&out_c, &exp_c, 1e-12, "transpose_matvec");
            }
        }
        // unrestricted products and weighted_square_sums
        let exp_csr: Vec<f64> = (0..n)
            .map(|i| (0..m).map(|j| dense[[i, j]] * v_cols[j]).sum())
            .collect();
        let exp_csc: Vec<f64> = (0..m)
            .map(|j| (0..n).map(|i| dense[[i, j]] * v_rows[i]).sum())
            .collect();
        let exp_wss: Vec<f64> = (0..m)
            .map(|j| (0..n).map(|i| d[i] * dense[[i, j]].powi(2)).sum())
            .collect();
        for threads in THREADS {
            let mut out_r = vec![1.0; n];
            let mut out_c = vec![0.0; m];
            let mut out_t = vec![0.0; m];
            with_threads(threads, || {
                let (all_r, all_c) = (Indices::all(n), Indices::all(m));
                matvec(at, &v_cols, all_r, all_c, &mut out_r).unwrap();
                transpose_matvec(a, &v_rows, all_r, all_c, &mut out_c).unwrap();
                weighted_square_sums(a, &d, &mut out_t).unwrap();
            });
            let exp_r1: Vec<f64> = exp_csr.iter().map(|x| x + 1.0).collect();
            assert_close(&out_r, &exp_r1, 1e-12, "csr_matvec_unrestricted");
            assert_close(&out_c, &exp_csc, 1e-12, "csc_rmatvec_unrestricted");
            assert_close(&out_t, &exp_wss, 1e-12, "weighted_square_sums");
        }
    }

    #[test]
    fn kernels_match_reference() {
        let mut rng = Rng::new(21);
        for &(n, m, density) in &[(300usize, 40usize, 0.1), (1500, 150, 0.02), (60, 9, 0.5)] {
            let sp = random_sparse(&mut rng, n, m, density);
            let csr32 = (sp.csr.0.clone(), as_i32(&sp.csr.1), as_i32(&sp.csr.2));
            let csc32 = (sp.csc.0.clone(), as_i32(&sp.csc.1), as_i32(&sp.csc.2));
            run_all::<i64>(&mut rng, &sp, n, m, &sp.csr, &sp.csc);
            run_all::<i32>(&mut rng, &sp, n, m, &csr32, &csc32);
        }
    }

    #[test]
    fn products_add_to_out_at_the_selection() {
        // [[1, 2], [0, 3], [4, 0]] in CSR, and its CSC
        let csr = Compressed {
            data: &[1.0, 2.0, 3.0, 4.0],
            indices: &[0i32, 1, 1, 0],
            indptr: &[0i32, 2, 3, 4],
            n_major: 3,
            n_minor: 2,
        };
        let csc = Compressed {
            data: &[1.0, 4.0, 2.0, 3.0],
            indices: &[0i32, 2, 0, 1],
            indptr: &[0i32, 2, 4],
            n_major: 2,
            n_minor: 3,
        };
        let (v2, v3) = ([1.0, 10.0], [1.0, 10.0, 100.0]);
        // a listed row twice adds twice, in any order
        let mut out = [0.5; 3];
        matvec(
            csr,
            &v2,
            Indices::Listed(&[2, 0, 2]),
            Indices::all(2),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0.5 + 21.0, 0.5, 0.5 + 8.0]);
        // a part of the rows, only the second column
        let mut out = [0.5; 3];
        let part = Indices::Range { start: 1, end: 3 };
        matvec(csr, &v2, part, Indices::Listed(&[1]), &mut out).unwrap();
        assert_eq!(out, [0.5, 0.5 + 30.0, 0.5]);
        // the columns in reverse, the last two rows
        let mut out = [0.5; 2];
        let rows = Indices::Listed(&[1, 2]);
        transpose_matvec(csc, &v3, rows, Indices::Listed(&[1, 0]), &mut out).unwrap();
        assert_eq!(out, [0.5 + 400.0, 0.5 + 30.0]);
    }

    #[test]
    fn pack_rows_scales_and_centers() {
        let data: Vec<f64> = (0..12).map(|v| v as f64).collect();
        let x = ndarray::ArrayView2::from_shape((4, 3), &data).unwrap();
        let center = [1.0, 2.0, 3.0];
        let d = [1.0, 10.0, 100.0, 1000.0];
        let op = Centered {
            x,
            center: Some(&center),
        };
        let mut block = [0.0; 4];
        unsafe { pack_rows(op, &[1i64, 2], &[0i64, 2], &d, &center, &mut block, 2) };
        assert_eq!(block, [10.0 * 2.0, 10.0 * 2.0, 100.0 * 5.0, 100.0 * 5.0]);
    }

    #[test]
    fn malformed_structure_and_bad_indices_are_errors() {
        // diag(1, 2), which reads the same in CSR and CSC
        let data = [1.0, 2.0];
        let good = Compressed {
            data: &data,
            indices: &[0i32, 1],
            indptr: &[0i32, 1, 2],
            n_major: 2,
            n_minor: 2,
        };
        let err = |what, len| Err(IndexError::new(what, len));
        let too_long = Compressed { n_major: 3, ..good };
        let beyond = Compressed {
            indptr: &[0, 1, 3],
            ..good
        };
        let negative = Compressed {
            indptr: &[-1, 1, 2],
            ..good
        };
        let decreasing = Compressed {
            indptr: &[0, 2, 1],
            ..good
        };
        let stored = Compressed {
            indices: &[0, 5],
            ..good
        };
        assert_eq!(good.check(), Ok(()));
        assert_eq!(too_long.check(), err("indptr", 3));
        assert_eq!(beyond.check(), err("indptr", 2));
        assert_eq!(negative.check(), err("indptr", 2));
        assert_eq!(decreasing.check(), Ok(()));
        assert_eq!(decreasing.check_monotone(), err("indptr", 1));
        assert_eq!(stored.check_stored(), err("stored", 2));

        let d = [1.0; 2];
        let b = Array2::<f64>::ones((2, 1));
        let b = Centered {
            x: b.view(),
            center: None,
        };
        let all = Indices::all(2);
        let one = Indices::all(1);
        let mut out = [0.0; 2];
        assert!(sandwich(good, good, &d, all, all).is_ok());
        assert!(sandwich_dense(good, b, &d, all, all, one).is_ok());
        for bad in [too_long, beyond, negative, decreasing, stored] {
            let all_major = Indices::all(bad.n_major);
            if bad.n_major == 2 {
                assert!(sandwich(bad, good, &d, all, all).is_err());
                assert!(sandwich(good, bad, &d, all, all).is_err());
                assert!(sandwich_dense(bad, b, &d, all, all, one).is_err());
            }
            let mut out = vec![0.0; bad.n_major];
            assert!(matvec(bad, &d, all_major, all, &mut out).is_err());
            assert!(matvec(bad, &d, Indices::Listed(&[1]), all, &mut out).is_err());
            assert!(transpose_matvec(bad, &d, all, all_major, &mut out).is_err());
            assert!(weighted_square_sums(bad, &d, &mut out).is_err());
        }
        assert_eq!(matvec(decreasing, &d, all, all, &mut out), err("indptr", 1));
        assert_eq!(
            sandwich(good, good, &d, Indices::Listed(&[2]), all).map(|_| ()),
            err("row", 2)
        );
        assert_eq!(
            sandwich_dense(good, b, &d, all, all, Indices::Listed(&[1])).map(|_| ()),
            err("B column", 1)
        );
    }
}
