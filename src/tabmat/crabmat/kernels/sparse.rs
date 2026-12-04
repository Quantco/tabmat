//! Kernels for `tabmat.SparseMatrix`: the sandwich product
//! `A.T @ diag(d) @ A` of a sparse matrix, the cross sandwich
//! `A.T @ diag(d) @ (B - center)` with a dense `B`, the matrix-vector
//! products of the CSR and CSC representations and the weighted column sums
//! of squares used for standardisation.
//!
//! The sparse matrices are [`Compressed`]: the `data`, `indices` and
//! `indptr` arrays of scipy's CSR/CSC formats. Every kernel validates what
//! it reads: the O(1) part of the structure ([`Compressed::check`]), the row
//! and column selections ([`Indices`]) up front, and `indptr` and the stored
//! indices as it reads them: `indptr` per compressed row or column
//! ([`Compressed::entries_checked`]), a stored index by the bounds check of
//! the lookup it is used for. A malformed part of a matrix that a call reads
//! is reported like any other index outside its axis, as an [`IndexError`]
//! naming `indptr` or the `stored` indices. No kernel makes a separate pass
//! over the stored entries: in the matrix-vector products every form of it
//! measured slower than the bounds check it would remove, and in the
//! sandwiches, which read only the selected columns, two such passes over
//! `a` and `at` made the sandwich of 10 of 10000 columns 4x slower (0.11
//! against 0.024 ms on an Apple M-series at 12 threads). Validating each
//! column or block of rows in one pass right before loading it without
//! checks was no faster than the checked lookups at 12 and 16 threads, and
//! slower for a list of rows (one pass per row).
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
//! with runtime dispatch). The workers split the row blocks statically and
//! their copies are summed in worker order ([`partial_sums`]).

use std::borrow::Cow;
use std::ops::Range;

use ndarray::{Array2, ArrayViewMut2};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;

use super::{
    add_at, axpy, mirror_lower_triangle, position_map, try_partial_sums, Blocks, Centered, Float,
    Index, IndexError, Indices, SimdFloat, NONE,
};

/// Rows of `A` and `B` per block of [`sandwich_dense`].
const ROW_BLOCK: usize = 128;

/// Columns of the dense `B` per block of [`sandwich_dense`].
const DENSE_COL_BLOCK: usize = 128;

/// Bytes of the widest SIMD vector that `pulp` dispatches to (AVX-512).
const WIDEST_VECTOR: usize = 64;

/// Nonzeros per parallel task of the kernels that make one pass over the
/// nonzeros (the matrix-vector products, the weighted sums of squares and
/// the categorical x sparse cross product): the rows (or columns) of a task
/// are sized from the average number of nonzeros per row, so that a matrix
/// with few long columns is still split between the threads.
const TASK_NNZ: usize = 1 << 14;

// ---------------------------------------------------------------------------
// Sparse matrix access
// ---------------------------------------------------------------------------

/// A compressed sparse matrix: `indptr[p]..indptr[p + 1]` are the entries
/// of the compressed row (CSR) or column (CSC) `p`, one of `n_major`, with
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
    /// [`Self::entries_checked`], row by row as the kernels read them.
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
    pub fn task_len(&self) -> usize {
        let n_major = self.n_major;
        (TASK_NNZ * n_major / self.nnz().max(1)).clamp(1, n_major.max(1))
    }
}

// ---------------------------------------------------------------------------
// sandwich: A.T @ diag(d) @ A
// ---------------------------------------------------------------------------

/// `A[rows, cols].T @ diag(d[rows]) @ A[rows, cols]`, a square matrix with a
/// row per selected column, for `a` the CSC and `at` the CSR representation
/// of the same matrix `A` (its indices sorted within each row, as scipy's
/// `tocsr` leaves them). `d` has an entry per row of `A`. The columns may be
/// listed in any order and more than once. An index outside `A`, or a
/// malformed part of `a` or `at` that the product reads, is an error.
///
/// The work is done for columns in increasing order ([`lower_sandwich`]).
/// For any other list the sandwich of its distinct columns in increasing
/// order is computed and the result picked out of it entry by entry.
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
    rows.check(n, "row")?;
    cols.check(n_cols, "column")?;
    let m = cols.len();
    if m == 0 || rows.len() == 0 {
        return Ok(Array2::from_elem((m, m), F::default()));
    }
    let Indices::Listed(listed) = cols else {
        return lower_sandwich(a, at, d, rows, cols);
    };
    if listed.is_sorted_by(|p, q| p < q) {
        return lower_sandwich(a, at, d, rows, cols);
    }
    let mut distinct = listed.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let inner = lower_sandwich(a, at, d, rows, Indices::Listed(&distinct))?;
    let rank: Vec<usize> = listed
        .iter()
        .map(|c| distinct.binary_search(c).expect("a listed column"))
        .collect();
    let mut result = Array2::from_elem((m, m), F::default());
    let out = result.as_slice_mut().expect("standard layout");
    out.par_chunks_mut(m).zip(&rank).for_each(|(out_row, &rp)| {
        let inner_row = inner.row(rp);
        for (o, &rq) in out_row.iter_mut().zip(&rank) {
            *o = inner_row[rq];
        }
    });
    Ok(result)
}

/// The work of [`sandwich`], for `cols` in strictly increasing order and
/// the selections checked.
///
/// For every selected column `j` (a row of the result) the entries `A[k, j]`
/// of that column are walked, and for every selected row `k` the entries
/// `A[k, i]` of that row with `i <= j` (the CSR indices are sorted) are
/// accumulated into `out[j, i]`: the lower triangle, since with increasing
/// `cols` the position of `i` is at most that of `j`. It is then mirrored.
/// The rows of the result are independent, so they are computed in
/// parallel. The rows are looked up in a mask and the columns in a map from
/// a column to its position in `cols` (or `NONE`), whether or not the axis
/// is restricted.
///
/// The matrices are validated as they are read: `indptr` per column of `a`
/// and row of `at`, a row index of `a` by the lookup of its row, a column
/// index of `at` by the test that ends the walk of a row, which an index
/// beyond the matrix fails (it is larger than any `j`). The columns up to
/// `j` index `col_map` cut to `j + 1` entries.
fn lower_sandwich<I: Index, F: Float>(
    a: Compressed<'_, I, F>,
    at: Compressed<'_, I, F>,
    d: &[F],
    rows: Indices<'_>,
    cols: Indices<'_>,
) -> Result<Array2<F>, IndexError> {
    let (n, n_cols) = (a.n_minor, a.n_major);
    let m = cols.len();
    let mut result = Array2::from_elem((m, m), F::default());
    let row_included = rows.mask(n);
    let col_map = position_map(cols, n_cols);
    let (a_indptr, at_indptr) = (
        IndexError::new("indptr", a.nnz()),
        IndexError::new("indptr", at.nnz()),
    );
    let (row, col) = (
        IndexError::new("stored", n),
        IndexError::new("stored", n_cols),
    );
    let out = result.as_slice_mut().expect("standard layout");
    out.par_chunks_mut(m)
        .enumerate()
        .try_for_each(|(cj, out_row)| {
            let j = cols.get(cj);
            let col_map = &col_map[..=j];
            let (a_rows, a_vals) = a.entries_checked(j).ok_or(a_indptr)?;
            for (&k, &a_val) in a_rows.iter().zip(a_vals) {
                let k = k.as_usize();
                if !*row_included.get(k).ok_or(row)? {
                    continue;
                }
                let a_val = a_val * d[k];
                let (at_cols, at_vals) = at.entries_checked(k).ok_or(at_indptr)?;
                for (&i, &at_val) in at_cols.iter().zip(at_vals) {
                    let i = i.as_usize();
                    if i > j {
                        if i >= n_cols {
                            return Err(col);
                        }
                        break;
                    }
                    let ci = col_map[i];
                    if ci == NONE {
                        continue;
                    }
                    // Unchecked: the bounds check keeps the length of
                    // `out_row` in a register, and x86-64 then reloads the
                    // row's address from the stack for every entry (19
                    // instructions per entry instead of 15): 1.12x on the
                    // sandwich of a 200000 x 1000 matrix at 1 and 16 threads
                    // on a Xeon 8488C.
                    // SAFETY: `position_map` stores positions below
                    // `cols.len() == m`, the length of `out_row`.
                    unsafe { *out_row.get_unchecked_mut(ci as usize) += at_val * a_val };
                }
            }
            Ok(())
        })?;
    mirror_lower_triangle(ArrayViewMut2::from_shape((m, m), out).expect("square"));
    Ok(result)
}

// ---------------------------------------------------------------------------
// sandwich_dense: A.T @ diag(d) @ (B - center)
// ---------------------------------------------------------------------------

/// Packs `d[row] * (B[row, col] - mu[col])` for the rows `rows` and the
/// columns `cols` into `dst`, row-major with `stride` entries per row, for
/// `mu` the center of `B` as a vector (zeros without a center): the panel
/// `R` of one block of `sandwich_dense`.
///
/// A range of columns is walked as it is, a list gathered through.
///
/// The loads of `b` and `mu` are unchecked: with bounds checks a
/// Fortran-ordered `b` of 50 columns measured 1.13-1.16x slower at one
/// thread (a C-ordered one the same), since the checks keep the compiler
/// from unrolling the strided gather. The packing of the dense sandwich
/// ([`Centered::pack_column`]) is not used for these rows either: it sets up
/// an `ndarray` `Zip` per call, which a 512-entry column amortises and a row
/// of at most [`DENSE_COL_BLOCK`] entries does not (1.2-1.3x on 5 columns).
///
/// # Safety
/// Every index of `rows` is a row of `b`, every index of `cols` a column of
/// `b` with an entry in `mu`.
#[inline(always)]
unsafe fn pack_rows<F: Float>(
    b: Centered<'_, F>,
    rows: Indices<'_>,
    cols: Indices<'_>,
    d: &[F],
    mu: &[F],
    dst: &mut [F],
    stride: usize,
) {
    for (k, drow) in dst.chunks_mut(stride).enumerate().take(rows.len()) {
        let row = rows.get(k);
        let dk = d[row];
        // SAFETY: the caller's contract.
        let term = |col: usize| dk * unsafe { b.get(row, col) - *mu.get_unchecked(col) };
        match cols {
            Indices::Range { start, end } => {
                for (dst, col) in drow.iter_mut().zip(start..end) {
                    *dst = term(col);
                }
            }
            Indices::Listed(cols) => {
                for (dst, &col) in drow.iter_mut().zip(cols) {
                    *dst = term(col.as_usize());
                }
            }
        }
    }
}

/// The arithmetic of one block of `sandwich_dense`, as the operation `pulp`
/// dispatches to the instruction set detected at run time: every nonzero
/// `A[k, i]` of the block's rows `rows` adds `A[k, i] * R[k, :]` to row `i`
/// of `outtemp` (columns `cj`), with `r` the packed panel `R`.
///
/// A block narrower than one vector is widened to one vector: the rows of
/// `r` and of `outtemp` have room for it ([`sandwich_dense`] pads the rows of
/// `outtemp`), and what the extra lanes add to the padding is never read.
/// Otherwise every axpy of 5 dense columns would run in the scalar tail
/// under AVX-512 (8 lanes); widened, the sandwich of a 1M x 50 matrix with
/// 5 dense columns measured 1.04-1.07x faster at one thread on a Xeon
/// 8488C. Masking the tail instead (`pulp`'s partial loads and stores) was
/// 1.2x slower there, since under AVX-512 `pulp` reaches every masked load
/// and store through an indirect jump into a table of assembly stubs.
struct CsrDenseBlock<'a, I, F> {
    a: Compressed<'a, I, F>,
    rows: Indices<'a>,
    acol_map: &'a [u32],
    r: &'a [F],
    outtemp: &'a mut [F],
    out_stride: usize,
    cj: Range<usize>,
}

impl<I: Index, F: SimdFloat> WithSimd for CsrDenseBlock<'_, I, F> {
    type Output = Result<(), IndexError>;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let CsrDenseBlock {
            a,
            rows,
            acol_map,
            r,
            outtemp,
            out_stride,
            cj,
        } = self;
        let lanes = size_of::<F::Vec<S>>() / size_of::<F>();
        let jlen = cj.len().max(lanes);
        let indptr = IndexError::new("indptr", a.nnz());
        let stored = IndexError::new("stored", acol_map.len());
        for (k, rrow) in r.chunks(DENSE_COL_BLOCK).enumerate().take(rows.len()) {
            let rrow = &rrow[..jlen];
            let (a_cols, a_vals) = a.entries_checked(rows.get(k)).ok_or(indptr)?;
            for (&i, &q) in a_cols.iter().zip(a_vals) {
                let ci = *acol_map.get(i.as_usize()).ok_or(stored)?;
                if ci == NONE {
                    continue;
                }
                let outrow = &mut outtemp[ci as usize * out_stride + cj.start..][..jlen];
                axpy(simd, q, rrow, outrow);
            }
        }
        Ok(())
    }
}

/// `A[rows, a_cols].T @ diag(d[rows]) @ (B - center)[rows, b_cols]`, a
/// `len(a_cols) x len(b_cols)` matrix, for `a` in CSR format and `b` any
/// strided view with an optional center. `b` and `d` have an entry per row
/// of `A`. The columns of either may be listed in any order and more than
/// once. An index outside `A` or `B`, or a malformed part of `a` that the
/// product reads, is an error.
///
/// The algorithm is described in the module documentation. The columns of
/// `a` are looked up in a map from a column to its position in `a_cols` (or
/// `NONE`), whether or not they are restricted; a column listed more than
/// once gets its row of the result at its last position, which is then
/// copied to the others.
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
    if let Some(center) = b.center {
        assert_eq!(
            center.len(),
            b.ncols(),
            "the center has an entry per column of b"
        );
    }
    a.check()?;
    rows.check(n, "row")?;
    a_cols.check(a.n_minor, "A column")?;
    b_cols.check(b.ncols(), "B column")?;
    let mut result = Array2::from_elem((a_cols.len(), b_cols.len()), F::default());
    if rows.len() == 0 || a_cols.len() == 0 || b_cols.len() == 0 || a.nnz() == 0 {
        return Ok(result);
    }
    let acol_map = position_map(a_cols, a.n_minor);
    let acol_map = &acol_map[..];
    // The per-worker partial results have the layout of `out`, except that a
    // last block of dense columns narrower than the widest vector gets rows
    // padded to one vector (see `CsrDenseBlock`): they are then summed into
    // a padded copy of `out`.
    let nb = b_cols.len();
    let last_block = (nb - 1) % DENSE_COL_BLOCK + 1;
    let out_stride = nb + (WIDEST_VECTOR / size_of::<F>()).saturating_sub(last_block);
    let mut padded = Vec::new();
    let out = result.as_slice_mut().expect("standard layout");
    let acc = if out_stride == nb {
        &mut *out
    } else {
        padded.resize(a_cols.len() * out_stride, F::default());
        &mut padded[..]
    };
    let arch = Arch::new();
    // the center as a vector with one entry per column of b
    let mu: Cow<'_, [F]> = match b.center {
        Some(c) => Cow::Borrowed(c),
        None => Cow::Owned(vec![F::default(); b.ncols()]),
    };

    // The row blocks are split statically between the workers, each with
    // its own panel; within a row block, the dense column blocks.
    let x_rows = Blocks::new(0..rows.len(), ROW_BLOCK);
    let b_blocks = Blocks::new(0..b_cols.len(), DENSE_COL_BLOCK);
    let n_workers = x_rows.len().min(rayon::current_num_threads()).max(1);
    try_partial_sums(n_workers, acc, |w, outtemp| {
        let mut panel = vec![F::default(); ROW_BLOCK * DENSE_COL_BLOCK];
        for rk in x_rows.part(w, n_workers).iter() {
            let rows = rows.part(rk);
            for cj in b_blocks.iter() {
                // Packed row-major through the view's strides (for an
                // F-ordered b this reads one element of each of the block's
                // columns per row, which the cache handles better than
                // packing column by column did).
                // SAFETY: `rows` was checked against the rows of `a`, which
                // `b` has, `b_cols` against the columns of `b`, and `mu` has
                // an entry per column of `b` (asserted for a center).
                let cols = b_cols.part(cj.clone());
                unsafe { pack_rows(b, rows, cols, d, &mu, &mut panel, DENSE_COL_BLOCK) };
                arch.dispatch(CsrDenseBlock {
                    a,
                    rows,
                    acol_map,
                    r: &panel,
                    outtemp,
                    out_stride,
                    cj,
                })?;
            }
        }
        Ok(())
    })?;
    for (o, p) in out
        .chunks_exact_mut(nb)
        .zip(padded.chunks_exact(out_stride))
    {
        o.copy_from_slice(&p[..nb]);
    }
    if let Indices::Listed(listed) = a_cols {
        for (p, &col) in listed.iter().enumerate() {
            let last = acol_map[col.as_usize()] as usize;
            if last != p {
                out.copy_within(last * nb..(last + 1) * nb, p * nb);
            }
        }
    }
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
/// The products are added to the entries of `out` that `major` names
/// ([`add_at`]); a restricted minor axis is a mask ([`Indices::mask`]).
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
    let mask = (!minor.is_all(x.n_minor)).then(|| minor.mask(x.n_minor));
    add_at(major, out, |out| match &mask {
        None => accumulate::<I, F, false>(x, v, major, &[], out),
        Some(mask) => accumulate::<I, F, true>(x, v, major, mask, out),
    })
}

/// `out[k] += x[major[k], :] . v` over the entries of each compressed row
/// (CSR: `X @ v`) or column (CSC: `X.T @ v`) that `major` names, split into
/// parallel tasks: the work of [`product`]. With `MASKED` only the minor
/// indices flagged in `mask` take part; without it `mask` is unused, so that
/// a product over the whole minor axis compiles to the loop without the
/// test. `major` has been checked against the compressed dimension and `x`
/// against its structure.
fn accumulate<I: Index, F: Float, const MASKED: bool>(
    x: Compressed<'_, I, F>,
    v: &[F],
    major: Indices<'_>,
    mask: &[bool],
    out: &mut [F],
) -> Result<(), IndexError> {
    let task_len = x.task_len();
    out.par_chunks_mut(task_len)
        .enumerate()
        .try_for_each(move |(c, out)| {
            let first = c * task_len;
            match major.part(first..first + out.len()) {
                Indices::Range { start, end } => {
                    add_dots::<I, F, _, MASKED>(x, v, mask, start..end, out)
                }
                Indices::Listed(listed) => {
                    let majors = listed.iter().map(|&p| p.as_usize());
                    add_dots::<I, F, _, MASKED>(x, v, mask, majors, out)
                }
            }
        })
}

/// `*o += x[p, :] . v` for every entry `o` of `out` and the compressed row
/// or column `p` that `majors` yields for it: the loop of [`accumulate`].
/// The stored indices are checked against `v` (and `mask`) as they are read,
/// and the order of `indptr` row by row.
///
/// Not inlined, so that the loop over a range and the loop over a list are
/// functions of their own. Left to itself the compiler inlines both into the
/// task of `accumulate`, where x86-64 reloads loop invariants from the stack
/// in every row: 1.10x on the matvec of all of a 1M x 50 matrix, at 1 and at
/// 16 threads.
#[inline(never)]
fn add_dots<I: Index, F: Float, M: Iterator<Item = usize>, const MASKED: bool>(
    x: Compressed<'_, I, F>,
    v: &[F],
    mask: &[bool],
    majors: M,
    out: &mut [F],
) -> Result<(), IndexError> {
    for (o, p) in out.iter_mut().zip(majors) {
        let Some((minor, vals)) = x.entries_checked(p) else {
            return Err(IndexError::new("indptr", x.nnz()));
        };
        let mut acc = *o;
        for (&q, &xv) in minor.iter().zip(vals) {
            let q = q.as_usize();
            let Some(&vq) = v.get(q) else {
                return Err(IndexError::new("stored", v.len()));
            };
            // `mask[q]` has a bounds check of its own. Cutting `v` and
            // `mask` to one length in this function, so that the check of
            // `v.get` covers it, saves 0-7% on x86-64 but costs 1.8-3.5x on
            // an Apple M-series for a random half of the minor axis: there
            // the compiler then tests the mask with a branch instead of a
            // select.
            if !MASKED || mask[q] {
                acc += xv * vq;
            }
        }
        *o = acc;
    }
    Ok(())
}

/// `out[j] = sum_i weights[i] * X[i, j]**2` for `x` the CSC representation
/// of `X` with every entry stored once (two stored entries for the same
/// `X[i, j]` are squared separately instead of being summed first): `out`
/// has one entry per column of `X`, `weights` per row. The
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
            assert_close(&out_r, &exp_r1, 1e-12, "matvec of everything");
            assert_close(&out_c, &exp_csc, 1e-12, "transpose_matvec of everything");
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
    fn sandwiches_take_columns_in_any_order_and_repeated() {
        let mut rng = Rng::new(5);
        let (n, m, r) = (200, 12, 6);
        let sp = random_sparse(&mut rng, n, m, 0.3);
        let (a, at) = (compressed(&sp.csc, n), compressed(&sp.csr, m));
        let d = rng.values(n, 1.0);
        let b = Array2::from_shape_vec((n, r), rng.values(n * r, 0.0)).unwrap();
        let b = Centered {
            x: b.view(),
            center: None,
        };
        let rows: Vec<i32> = rng.subset(n);
        let row_sel = Indices::Listed(&rows);
        let dot = |i: usize, j: usize, other: &dyn Fn(usize, usize) -> f64| -> f64 {
            rows.iter()
                .map(|&k| {
                    let k = k as usize;
                    d[k] * sp.dense[[k, i]] * other(k, j)
                })
                .sum()
        };
        let col_lists: [&[i32]; 4] = [
            &[11, 3, 7, 0],
            &[4, 9, 4, 2, 9, 9],
            &[5, 5],
            &[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        ];
        for cols in col_lists {
            let mc = cols.len();
            let mut expected = vec![0.0; mc * mc];
            for (p, &i) in cols.iter().enumerate() {
                for (q, &j) in cols.iter().enumerate() {
                    expected[p * mc + q] = dot(i as usize, j as usize, &|k, j| sp.dense[[k, j]]);
                }
            }
            for threads in THREADS {
                let out = with_threads(threads, || {
                    sandwich(a, at, &d, row_sel, Indices::Listed(cols)).unwrap()
                });
                let out = out.into_raw_vec_and_offset().0;
                assert_close(&out, &expected, 1e-12, &format!("sandwich {cols:?}"));
            }
            let b_cols: Vec<i32> = cols.iter().map(|&c| c % r as i32).collect();
            let mut expected = vec![0.0; mc * mc];
            for (p, &i) in cols.iter().enumerate() {
                for (q, &j) in b_cols.iter().enumerate() {
                    expected[p * mc + q] = dot(i as usize, j as usize, &|k, j| b.x[[k, j]]);
                }
            }
            for threads in THREADS {
                let out = with_threads(threads, || {
                    let (a_sel, b_sel) = (Indices::Listed(cols), Indices::Listed(&b_cols));
                    sandwich_dense(at, b, &d, row_sel, a_sel, b_sel).unwrap()
                });
                let out = out.into_raw_vec_and_offset().0;
                assert_close(&out, &expected, 1e-12, &format!("sandwich_dense {cols:?}"));
            }
        }
    }

    #[test]
    fn sandwich_dense_widens_narrow_blocks() {
        // 1 and 3 dense columns (narrower than a vector under AVX-512 or
        // NEON), and 129 (a last block of one column), with a row and
        // column subset
        let mut rng = Rng::new(9);
        let (n, m) = (300, 6);
        let sp = random_sparse(&mut rng, n, m, 0.3);
        let at = compressed(&sp.csr, m);
        let d = rng.values(n, 1.0);
        let rows = rng.subset(n);
        let a_cols = [4, 1, 5];
        for r in [1, 3, 129] {
            let b = Array2::from_shape_vec((n, r), rng.values(n * r, 0.0)).unwrap();
            let bop = Centered {
                x: b.view(),
                center: None,
            };
            let mut expected = vec![0.0; a_cols.len() * r];
            for (ci, &i) in a_cols.iter().enumerate() {
                for j in 0..r {
                    expected[ci * r + j] = rows
                        .iter()
                        .map(|&k| d[k as usize] * sp.dense[[k as usize, i]] * b[[k as usize, j]])
                        .sum();
                }
            }
            let a_sel: Vec<i32> = a_cols.iter().map(|&c| c as i32).collect();
            for threads in THREADS {
                let out = with_threads(threads, || {
                    let (rows, a_sel) = (Indices::Listed(&rows), Indices::Listed(&a_sel));
                    sandwich_dense(at, bop, &d, rows, a_sel, Indices::all(r)).unwrap()
                });
                let out = out.into_raw_vec_and_offset().0;
                assert_close(&out, &expected, 1e-12, &format!("{r} dense columns"));
            }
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
        // a row listed twice gets its product once, in any order
        let mut out = [0.5; 3];
        matvec(
            csr,
            &v2,
            Indices::Listed(&[2, 0, 2]),
            Indices::all(2),
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [0.5 + 21.0, 0.5, 0.5 + 4.0]);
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
        let rows = Indices::all(4).part(1..3);
        let mut block = [0.0; 4];
        unsafe {
            pack_rows(
                op,
                rows,
                Indices::Listed(&[0, 2]),
                &d,
                &center,
                &mut block,
                2,
            )
        };
        assert_eq!(block, [10.0 * 2.0, 10.0 * 2.0, 100.0 * 5.0, 100.0 * 5.0]);
        let (rows, cols) = (Indices::Listed(&[3, 0]), Indices::all(3).part(1..3));
        unsafe { pack_rows(op, rows, cols, &d, &center, &mut block, 2) };
        assert_eq!(block, [1000.0 * 8.0, 1000.0 * 8.0, -1.0, -1.0]);
    }

    #[test]
    #[should_panic(expected = "the center has an entry per column of b")]
    fn sandwich_dense_asserts_the_length_of_the_center() {
        // diag(1, 2) in CSR and a 2 x 3 dense operand with a center of one
        // entry, which the packing would otherwise read out of bounds
        let a = Compressed {
            data: &[1.0, 2.0],
            indices: &[0i32, 1],
            indptr: &[0i32, 1, 2],
            n_major: 2,
            n_minor: 2,
        };
        let x = Array2::<f64>::ones((2, 3));
        let b = Centered {
            x: x.view(),
            center: Some(&[0.5]),
        };
        let (rows, a_cols, b_cols) = (Indices::all(2), Indices::all(2), Indices::all(3));
        let _ = sandwich_dense(a, b, &[1.0; 2], rows, a_cols, b_cols);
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
        let sandwich_err = |a, at| sandwich(a, at, &d, all, all).map(|_| ());
        assert_eq!(sandwich_err(decreasing, good), err("indptr", 1));
        assert_eq!(sandwich_err(good, decreasing), err("indptr", 1));
        assert_eq!(sandwich_err(stored, good), err("stored", 2));
        assert_eq!(sandwich_err(good, stored), err("stored", 2));
        let dense_err = |a| sandwich_dense(a, b, &d, all, all, one).map(|_| ());
        assert_eq!(dense_err(decreasing), err("indptr", 1));
        assert_eq!(dense_err(stored), err("stored", 2));
        // a call validates only the part of the matrix it reads: the stored
        // index 5 is in column (CSC) or row (CSR) 1
        let first = Indices::Listed(&[0]);
        assert!(sandwich(stored, good, &d, all, first).is_ok());
        assert!(sandwich_dense(stored, b, &d, first, all, one).is_ok());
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
