//! Kernels for `tabmat.CategoricalMatrix`: a categorical matrix is stored as
//! one `int32` index per row, giving the column of that row's single
//! nonzero entry (`-1` for a missing value).
//!
//! Each kernel exists in a plain flavour and one for matrices in which a row
//! may have no column: the latter subtracts `drop_first` and skips rows
//! whose column comes out negative (the dropped reference category, or `-1`
//! for a missing value). The flavours share one kernel, specialised at
//! compile time through the `MAY_SKIP` const generic, so that the plain
//! path has no check at all. One kernel that always checks measured, on the
//! plain cases at one thread with 1000 columns, 1.34x slower for the
//! transpose matvec over all rows, 1.27x for the sandwich, 1.1x with a
//! column or row subset, and 1.1x for the sandwich at 12 threads; the
//! `drop_first` cases were unchanged (paired runs, outputs identical).
//!
//! The categories are part of the data the kernels stream through, so they
//! are checked in the loop, by the `get` that indexes with them, and the
//! other arrays are sliced to the same length beforehand so that this one
//! comparison per row also covers their accesses. The scatter kernels are
//! parallelised with [`row_partials`], the gather of `matvec` over chunks
//! of rows.
//!
//! The cross products with a dense matrix ([`sandwich_cat_dense`]) and with
//! another categorical matrix ([`sandwich_cat_cat`]), the off-diagonal
//! blocks of a `tabmat.SplitMatrix` sandwich, scatter `d[k]` (times a row of
//! the dense matrix) into the result row of each selected row's category,
//! also with [`row_partials`]. A range of rows is walked in order. A list of
//! rows is validated in L1-sized sub-chunks ([`checked_chunks`]) and the
//! rows' data then loaded without checks, since a check per load cost up to
//! 50% in the kernels whose result fits the cache, and a validation pass over
//! the whole array cost 20% of memory traffic in the parallel,
//! bandwidth-bound case.

use ndarray::Array2;
use rayon::prelude::*;

use super::{
    category_column, check_indices, row_partials, Centered, Float, Index, IndexError, Indices,
    PARALLEL_MIN_ROWS, VALIDATE_CHUNK,
};

/// The mask of the columns `cols`, `None` for all columns.
fn col_mask_of(cols: Indices<'_>, n_cols: usize) -> Result<Option<Vec<bool>>, IndexError> {
    cols.check(n_cols, "column")?;
    Ok((!cols.is_all(n_cols)).then(|| cols.mask(n_cols)))
}

/// `out[col] += val` for every `(index, val)` pair in `gathered`, `col`
/// being the column of category `index`, skipping dropped or missing
/// categories and columns not in `mask`; an `Err` item ends the scatter
/// with that error.
/// `out` must be exactly the result (sliced to `n_cols` by the caller) and
/// `mask` is cut to the same length here, so that the one bounds check of
/// `get_mut` also covers the mask lookup.
///
/// Inlined always: compiled as a function of its own (which LLVM chose for
/// the row-subset instantiation when a second caller shared it) the loop
/// no longer saw that the gathered slices are cut to `n_rows` and kept a
/// bounds check per load, two extra compare-and-branch per row in the
/// assembly.
#[inline(always)]
fn scatter<'a, F: Float, const MAY_SKIP: bool>(
    gathered: impl Iterator<Item = Result<(&'a i32, &'a F), IndexError>>,
    out: &mut [F],
    drop_first: bool,
    mask: Option<&[bool]>,
) -> Result<(), IndexError> {
    let n_cols = out.len();
    let mask = mask.map(|mask| &mask[..n_cols]);
    for item in gathered {
        let (&index, &val) = item?;
        let Some(col) = category_column::<MAY_SKIP>(index, drop_first) else {
            continue;
        };
        let target = out
            .get_mut(col)
            .ok_or(IndexError::new("category", n_cols))?;
        if mask.is_none_or(|m| m[col]) {
            *target += val;
        }
    }
    Ok(())
}

/// `out[indices[row] - drop_first] += other[row]` over `rows`, restricted to
/// the columns in `cols`: `out += cat[rows, cols].T @ other[rows]`.
///
/// This is also the sandwich product: with one nonzero per row,
/// `cat.T @ diag(d) @ cat` is diagonal, and its diagonal is `cat.T @ d`.
pub fn transpose_matvec<F: Float, const MAY_SKIP: bool>(
    indices: &[i32],
    other: &[F],
    out: &mut [F],
    rows: Indices<'_>,
    cols: Indices<'_>,
    drop_first: bool,
) -> Result<(), IndexError> {
    let n_cols = out.len();
    let mask = col_mask_of(cols, n_cols)?;
    let mask = mask.as_deref();

    match rows {
        Indices::Range { start, end } => {
            rows.check(indices.len(), "row")?;
            row_partials(end - start, out, |r, out| {
                let r = start + r.start..start + r.end;
                let other = other
                    .get(r.clone())
                    .ok_or(IndexError::new("row", other.len()))?;
                let gathered = indices[r].iter().zip(other).map(Ok);
                scatter::<F, MAY_SKIP>(gathered, &mut out[..n_cols], drop_first, mask)
            })
        }
        Indices::Listed(rows) => {
            let n_rows = indices.len().min(other.len());
            let row = IndexError::new("row", n_rows);
            row_partials(rows.len(), out, |r, out| {
                // Both cut to `n_rows`, here and by value into the `move`
                // closure, so that the two `get`s compare against one length
                // and the compiler folds them into one check per row; it
                // does not through a reference to the cut slices.
                let (indices, other) = (&indices[..n_rows], &other[..n_rows]);
                let gathered = rows[r].iter().map(move |&k| {
                    // `get`'s one bounds check is the row check; a negative
                    // row wraps to a huge `usize` and fails it like any other
                    // out-of-range row.
                    let k = k as usize;
                    indices.get(k).zip(other.get(k)).ok_or(row)
                });
                scatter::<F, MAY_SKIP>(gathered, &mut out[..n_cols], drop_first, mask)
            })
        }
    }
}

/// `out[i] += other[indices[i] - drop_first]` for every row of `indices`,
/// skipping negative indices and columns not in `cols`.
pub fn matvec<F: Float, const MAY_SKIP: bool>(
    indices: &[i32],
    other: &[F],
    out: &mut [F],
    cols: Indices<'_>,
    drop_first: bool,
) -> Result<(), IndexError> {
    let n_cols = other.len();
    let mask = col_mask_of(cols, n_cols)?;
    let mask = mask.as_deref().map(|mask| &mask[..n_cols]);
    // Chunks with a plain loop inside, rather than rayon's zip of the two
    // arrays with a closure per element: the loop is what lets the compiler
    // keep `other`, the mask and `n_cols` in registers; called per element,
    // the closure reloaded all of them from its environment every time (in
    // the assembly). `move` for the same reason: captured by reference they
    // were reloaded on every row, 1.15-1.3x slower at one thread.
    out.par_chunks_mut(VALIDATE_CHUNK)
        .zip(indices.par_chunks(VALIDATE_CHUNK))
        .with_min_len(PARALLEL_MIN_ROWS / VALIDATE_CHUNK)
        .try_for_each(move |(out, indices)| {
            for (o, &index) in out.iter_mut().zip(indices) {
                let Some(col) = category_column::<MAY_SKIP>(index, drop_first) else {
                    continue;
                };
                let val = other.get(col).ok_or(IndexError::new("category", n_cols))?;
                if mask.is_none_or(|m| m[col]) {
                    *o += *val;
                }
            }
            Ok(())
        })
}

/// CSR `indices` and `indptr` of the matrix with the first `drop_first`
/// categories dropped and missing values skipped: one entry per row whose
/// shifted column index is non-negative.
pub fn csr_structure(indices: &[i32], drop_first: bool) -> (Vec<i32>, Vec<i32>) {
    let mut new_indices = Vec::with_capacity(indices.len());
    let mut indptr = Vec::with_capacity(indices.len() + 1);
    for &index in indices {
        indptr.push(new_indices.len() as i32);
        if let Some(col) = category_column::<true>(index, drop_first) {
            new_indices.push(col as i32);
        }
    }
    indptr.push(new_indices.len() as i32);
    (new_indices, indptr)
}

/// The entries of `d` at the rows kept by [`csr_structure`]: the `data` of
/// the CSR matrix `diag(d) @ cat`.
pub fn kept_data<T: Copy>(indices: &[i32], d: &[T], drop_first: bool) -> Vec<T> {
    indices
        .iter()
        .zip(d)
        .filter(|(&index, _)| category_column::<true>(index, drop_first).is_some())
        .map(|(_, &v)| v)
        .collect()
}

/// The entries of `idx` in sub-chunks of [`VALIDATE_CHUNK`], each checked
/// against `len` just before it is yielded, so that the caller can index
/// with it unchecked.
fn checked_chunks<'a, I: Index>(
    idx: &'a [I],
    len: usize,
    what: &'static str,
) -> impl Iterator<Item = Result<&'a [I], IndexError>> {
    idx.chunks(VALIDATE_CHUNK)
        .map(move |chunk| check_indices(chunk, len, what).map(|()| chunk))
}

// ---------------------------------------------------------------------------
// sandwich_cat_dense: cat.T @ diag(d) @ (mat_j - center)[:, j_cols]
// ---------------------------------------------------------------------------

/// `out_row[j] += dk * (mat_j[k, j_cols[j]] - mu[j_cols[j]])` for one row
/// `k`, `mu` the center vector (unused without `CENTERED`). Two
/// instantiations, so that the uncentered product does not subtract zeros in
/// its inner loop (which measured 25% slower on a 5-column `mat_j`).
///
/// # Safety
/// `k` is a row of `mat_j`, every entry of `j_cols` a column, and `mu`
/// (if any) has one entry per column.
#[inline(always)]
unsafe fn add_row<F: Float, const CENTERED: bool>(
    mat_j: Centered<'_, F>,
    mu: &[F],
    k: usize,
    dk: F,
    j_cols: &[i32],
    out_row: &mut [F],
) {
    for (dst, &j) in out_row.iter_mut().zip(j_cols) {
        let j = j as usize;
        // SAFETY: the caller's contract.
        let v = unsafe { mat_j.get(k, j) };
        *dst += dk
            * if CENTERED {
                v - unsafe { *mu.get_unchecked(j) }
            } else {
                v
            };
    }
}

/// `out[cat, :] += d * (mat_j - center)[row, j_cols]` for every
/// `(row, index, d)` in `gathered`, `cat` being the column of category
/// `index`: the loop of [`sandwich_cat_dense`]. Rows with a dropped or
/// missing category are skipped; `out` has a row of `j_cols.len()` entries
/// for each of the `i_ncol` categories.
///
/// # Safety
/// Every `row` is a row of `mat_j` and every entry of `j_cols` a column.
#[inline(always)]
unsafe fn scatter_rows<F: Float, const MAY_SKIP: bool>(
    gathered: impl Iterator<Item = (usize, i32, F)>,
    mat_j: Centered<'_, F>,
    j_cols: &[i32],
    out: &mut [F],
    i_ncol: usize,
    drop_first: bool,
) -> Result<(), IndexError> {
    let nj = j_cols.len();
    let centered = mat_j.center.is_some();
    let mu = mat_j.center.unwrap_or(&[]);
    for (k, index, dk) in gathered {
        let Some(i) = category_column::<MAY_SKIP>(index, drop_first) else {
            continue;
        };
        if i >= i_ncol {
            return Err(IndexError::new("category", i_ncol));
        }
        let out_row = &mut out[i * nj..(i + 1) * nj];
        // SAFETY: the caller's contract; `mu` has an entry per column of
        // `mat_j`.
        if centered {
            unsafe { add_row::<F, true>(mat_j, mu, k, dk, j_cols, out_row) };
        } else {
            unsafe { add_row::<F, false>(mat_j, mu, k, dk, j_cols, out_row) };
        }
    }
    Ok(())
}

/// `cat[rows].T @ diag(d[rows]) @ (mat_j - center)[rows, j_cols]`, an
/// `i_ncol x len(j_cols)` matrix, for the categorical matrix with the row
/// categories `indices` and `i_ncol` columns, and `mat_j` any strided view
/// with an optional per-column center: `out[cat[k], :] += d[k] * (mat_j -
/// center)[k, j_cols]` over the rows `k` in `rows`. `d` and `mat_j` have an
/// entry per row of `indices`. An index or category outside its axis is an
/// error: `j_cols` and a range of rows are checked up front, a list of rows
/// chunk by chunk and the categories row by row.
///
/// The dense columns are gathered through a list, which is written out for
/// a range of them (one entry per dense column): a loop over the range
/// itself measured 1.1-1.4x slower on a Fortran-ordered `mat_j` of 5
/// columns without a center over all rows at one thread (x86-64), where the
/// compiler leaves the strided walk as a scalar loop behind per-row run-time
/// checks, while it unrolls the gather.
pub fn sandwich_cat_dense<F: Float, const MAY_SKIP: bool>(
    mat_j: Centered<'_, F>,
    indices: &[i32],
    i_ncol: usize,
    d: &[F],
    rows: Indices<'_>,
    j_cols: Indices<'_>,
    drop_first: bool,
) -> Result<Array2<F>, IndexError> {
    assert_eq!(d.len(), indices.len(), "d has an entry per row");
    assert_eq!(mat_j.nrows(), indices.len(), "mat_j has a row per row");
    j_cols.check(mat_j.ncols(), "column")?;
    let mut result = Array2::from_elem((i_ncol, j_cols.len()), F::default());
    if rows.len() == 0 || j_cols.len() == 0 || i_ncol == 0 {
        return Ok(result);
    }
    let out = result.as_slice_mut().expect("standard layout");
    let n_rows = indices.len().min(d.len()).min(mat_j.nrows());
    if let Indices::Range { .. } = rows {
        rows.check(n_rows, "row")?;
    }
    let j_list: Vec<i32>;
    let j_cols = match j_cols {
        Indices::Range { start, end } => {
            let end = i32::try_from(end).expect("the columns fit an i32 index");
            j_list = (start as i32..end).collect();
            &j_list[..]
        }
        Indices::Listed(j_cols) => j_cols,
    };
    row_partials(rows.len(), out, move |r, out| match rows.part(r) {
        Indices::Range { start, end } => {
            let gathered = (start..end)
                .zip(&indices[start..end])
                .zip(&d[start..end])
                .map(|((k, &index), &dk)| (k, index, dk));
            // SAFETY: the range of rows and `j_cols` were checked above.
            unsafe { scatter_rows::<F, MAY_SKIP>(gathered, mat_j, j_cols, out, i_ncol, drop_first) }
        }
        Indices::Listed(rows) => {
            for rows in checked_chunks(rows, n_rows, "row") {
                // SAFETY (the loads here and in `scatter_rows`): the chunk
                // of `rows` was just checked against the lengths of
                // `indices` and `d` and the rows of `mat_j`; `j_cols` was
                // checked above.
                let gathered = rows?.iter().map(|&k| {
                    let k = k as usize;
                    unsafe { (k, *indices.get_unchecked(k), *d.get_unchecked(k)) }
                });
                unsafe {
                    scatter_rows::<F, MAY_SKIP>(gathered, mat_j, j_cols, out, i_ncol, drop_first)?
                };
            }
            Ok(())
        }
    })?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// sandwich_cat_cat: cat_i.T @ diag(d) @ cat_j
// ---------------------------------------------------------------------------

/// `out[i, j] += d` for every `(i_index, j_index, d)` in `gathered`, `i`
/// and `j` being the columns of the two categories: the loop of
/// [`sandwich_cat_cat`]. Rows in which either category is dropped or
/// missing are skipped; `out` has a row of `j_ncol` entries for each of the
/// `i_ncol` categories of the first matrix.
#[inline(always)]
fn scatter_pairs<F: Float, const MAY_SKIP: bool>(
    gathered: impl Iterator<Item = (i32, i32, F)>,
    out: &mut [F],
    (i_ncol, j_ncol): (usize, usize),
    (i_drop_first, j_drop_first): (bool, bool),
) -> Result<(), IndexError> {
    for (ii, jj, dk) in gathered {
        // i and j are checked separately: a wrong pair can still land
        // inside the flattened result.
        let Some(i) = category_column::<MAY_SKIP>(ii, i_drop_first) else {
            continue;
        };
        if i >= i_ncol {
            return Err(IndexError::new("category", i_ncol));
        }
        let Some(j) = category_column::<MAY_SKIP>(jj, j_drop_first) else {
            continue;
        };
        if j >= j_ncol {
            return Err(IndexError::new("category", j_ncol));
        }
        out[i * j_ncol + j] += dk;
    }
    Ok(())
}

/// `cat_i[rows].T @ diag(d[rows]) @ cat_j[rows]`, an `i_ncol x j_ncol`
/// matrix, for the categorical matrices with the row categories `i_indices`
/// and `j_indices`: `out[cat_i[k], cat_j[k]] += d[k]` over the rows `k` in
/// `rows`. `j_indices` and `d` have an entry per row of `i_indices`. An index
/// or category outside its axis is an error: a range of rows is checked up
/// front, a list of rows chunk by chunk and the categories in the loop.
#[allow(clippy::too_many_arguments)]
pub fn sandwich_cat_cat<F: Float, const MAY_SKIP: bool>(
    i_indices: &[i32],
    j_indices: &[i32],
    i_ncol: usize,
    j_ncol: usize,
    d: &[F],
    rows: Indices<'_>,
    i_drop_first: bool,
    j_drop_first: bool,
) -> Result<Array2<F>, IndexError> {
    assert_eq!(
        j_indices.len(),
        i_indices.len(),
        "j_indices has an entry per row"
    );
    assert_eq!(d.len(), i_indices.len(), "d has an entry per row");
    let mut result = Array2::from_elem((i_ncol, j_ncol), F::default());
    if rows.len() == 0 || i_ncol == 0 || j_ncol == 0 {
        return Ok(result);
    }
    let out = result.as_slice_mut().expect("standard layout");
    let n_rows = i_indices.len().min(j_indices.len()).min(d.len());
    if let Indices::Range { .. } = rows {
        rows.check(n_rows, "row")?;
    }
    let (ncols, drop_first) = ((i_ncol, j_ncol), (i_drop_first, j_drop_first));
    row_partials(rows.len(), out, move |r, out| match rows.part(r) {
        Indices::Range { start, end } => {
            let gathered = i_indices[start..end]
                .iter()
                .zip(&j_indices[start..end])
                .zip(&d[start..end])
                .map(|((&ii, &jj), &dk)| (ii, jj, dk));
            scatter_pairs::<F, MAY_SKIP>(gathered, out, ncols, drop_first)
        }
        Indices::Listed(rows) => {
            for rows in checked_chunks(rows, n_rows, "row") {
                // SAFETY: the chunk of `rows` was just checked against the
                // three lengths.
                let gathered = rows?.iter().map(|&k| {
                    let k = k as usize;
                    unsafe {
                        (
                            *i_indices.get_unchecked(k),
                            *j_indices.get_unchecked(k),
                            *d.get_unchecked(k),
                        )
                    }
                });
                scatter_pairs::<F, MAY_SKIP>(gathered, out, ncols, drop_first)?;
            }
            Ok(())
        }
    })?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    //! The kernels against plain reference loops, over random inputs,
    //! subsets, both flavours and several thread counts.

    use super::super::testing::{assert_close, with_threads, Rng, THREADS};
    use super::*;

    fn column(index: i32, drop_first: bool) -> Option<usize> {
        let col = index - i32::from(drop_first);
        (col >= 0).then_some(col as usize)
    }

    fn reference_transpose_matvec(
        indices: &[i32],
        other: &[f64],
        n_cols: usize,
        rows: Option<&[i32]>,
        cols: Option<&[i32]>,
        drop_first: bool,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n_cols];
        let all_rows: Vec<i32> = (0..indices.len() as i32).collect();
        for &k in rows.unwrap_or(&all_rows) {
            if let Some(col) = column(indices[k as usize], drop_first) {
                if cols.is_none_or(|c| c.contains(&(col as i32))) {
                    out[col] += other[k as usize];
                }
            }
        }
        out
    }

    fn reference_matvec(
        indices: &[i32],
        other: &[f64],
        cols: Option<&[i32]>,
        drop_first: bool,
    ) -> Vec<f64> {
        indices
            .iter()
            .map(|&index| match column(index, drop_first) {
                Some(col) if cols.is_none_or(|c| c.contains(&(col as i32))) => other[col],
                _ => 0.0,
            })
            .collect()
    }

    fn reference_sandwich(
        indices: &[i32],
        d: &[f64],
        rows: &[i32],
        n_cols: usize,
        drop_first: bool,
    ) -> Vec<f64> {
        let mut out = vec![0.0; n_cols];
        for &k in rows {
            if let Some(col) = column(indices[k as usize], drop_first) {
                out[col] += d[k as usize];
            }
        }
        out
    }

    /// Random categories, with some `-1` (missing) when `missing`.
    fn categories(rng: &mut Rng, n: usize, n_cats: usize, missing: bool) -> Vec<i32> {
        (0..n)
            .map(|_| {
                if missing && rng.uniform() < 0.1 {
                    -1
                } else {
                    rng.below(n_cats) as i32
                }
            })
            .collect()
    }

    #[test]
    fn kernels_match_reference() {
        let mut rng = Rng::new(7);
        for &(n, n_cats) in &[(50usize, 4usize), (40_000, 30), (70_000, 1000)] {
            for drop_first in [false, true] {
                let indices = categories(&mut rng, n, n_cats, drop_first);
                let n_cols = n_cats - usize::from(drop_first);
                let other = rng.values(n, 3.0);
                let v_cols = rng.values(n_cols, 1.0);
                let rows = rng.subset(n);
                let cols = rng.subset(n_cols);
                for threads in THREADS {
                    let mut first: Option<(Vec<f64>, Vec<f64>, Vec<f64>)> = None;
                    for _ in 0..2 {
                        let run = with_threads(threads, || {
                            let mut t = vec![0.0; n_cols];
                            let mut m = vec![0.0; n];
                            let mut s = vec![0.0; n_cols];
                            if drop_first {
                                transpose_matvec::<f64, true>(
                                    &indices,
                                    &other,
                                    &mut t,
                                    Indices::Listed(&rows),
                                    Indices::Listed(&cols),
                                    true,
                                )
                                .unwrap();
                                matvec::<f64, true>(
                                    &indices,
                                    &v_cols,
                                    &mut m,
                                    Indices::Listed(&cols),
                                    true,
                                )
                                .unwrap();
                                transpose_matvec::<f64, true>(
                                    &indices,
                                    &other,
                                    &mut s,
                                    Indices::Listed(&rows),
                                    Indices::all(n_cols),
                                    true,
                                )
                                .unwrap();
                            } else {
                                transpose_matvec::<f64, false>(
                                    &indices,
                                    &other,
                                    &mut t,
                                    Indices::all(n),
                                    Indices::all(n_cols),
                                    false,
                                )
                                .unwrap();
                                matvec::<f64, false>(
                                    &indices,
                                    &v_cols,
                                    &mut m,
                                    Indices::all(n_cols),
                                    false,
                                )
                                .unwrap();
                                transpose_matvec::<f64, false>(
                                    &indices,
                                    &other,
                                    &mut s,
                                    Indices::Listed(&rows),
                                    Indices::all(n_cols),
                                    false,
                                )
                                .unwrap();
                            }
                            (t, m, s)
                        });
                        match &first {
                            None => {
                                let (rows_ref, cols_ref) = if drop_first {
                                    (Some(&rows[..]), Some(&cols[..]))
                                } else {
                                    (None, None)
                                };
                                assert_close(
                                    &run.0,
                                    &reference_transpose_matvec(
                                        &indices, &other, n_cols, rows_ref, cols_ref, drop_first,
                                    ),
                                    1e-12,
                                    "transpose_matvec",
                                );
                                assert_close(
                                    &run.1,
                                    &reference_matvec(&indices, &v_cols, cols_ref, drop_first),
                                    0.0,
                                    "matvec",
                                );
                                assert_close(
                                    &run.2,
                                    &reference_sandwich(
                                        &indices, &other, &rows, n_cols, drop_first,
                                    ),
                                    1e-12,
                                    "sandwich",
                                );
                                first = Some(run);
                            }
                            Some(f) => {
                                assert!(*f == run, "run-to-run difference at {threads} threads")
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bad_indices_are_errors() {
        let indices = [0, 1, 5];
        let v = [1.0; 3];
        let mut out = [0.0; 3];
        let all = Indices::all(3);
        assert!(transpose_matvec::<f64, false>(&indices, &v, &mut out, all, all, false).is_err());
        let rows = Indices::Listed(&[0, 7]);
        assert!(transpose_matvec::<f64, true>(&indices, &v, &mut out, rows, all, true).is_err());
        assert!(matvec::<f64, false>(&indices, &v, &mut out, all, false).is_err());
        assert!(col_mask_of(Indices::Listed(&[0, 3]), 3).is_err());
    }

    #[test]
    fn csr_structure_drops_and_skips() {
        let (indices, indptr) = csr_structure(&[2, 0, -1, 1], true);
        assert_eq!(indices, [1, 0]);
        assert_eq!(indptr, [0, 1, 1, 1, 2]);
        assert_eq!(
            kept_data(&[2, 0, -1, 1], &[1.0, 2.0, 3.0, 4.0], true),
            [1.0, 4.0]
        );
    }

    #[test]
    fn cross_products_match_reference() {
        let mut rng = Rng::new(31);
        for &(n, nci, ncj, nd) in &[
            (60_000usize, 20usize, 7usize, 5usize),
            (3000, 300, 400, 3),
            (500, 4, 4, 2),
        ] {
            for drop in [0, 1] {
                let i_idx = categories(&mut rng, n, nci, drop == 1);
                let j_idx = categories(&mut rng, n, ncj, drop == 1);
                let (i_ncol, j_ncol) = (nci - drop as usize, ncj - drop as usize);
                let d = rng.values(n, 1.0);
                let x = Array2::from_shape_vec((n, nd), rng.values(n * nd, 4.0)).unwrap();
                let x_f = x.t().as_standard_layout().t().to_owned();
                let center: Vec<f64> = (0..nd).map(|j| x.column(j).mean().unwrap()).collect();
                let all_rows: Vec<i32> = (0..n as i32).collect();
                let sub_rows = rng.subset(n);
                let all_j: Vec<i32> = (0..nd as i32).collect();
                let sub_j = rng.subset(nd);
                for (rows, j_cols) in [(&all_rows, &all_j), (&sub_rows, &sub_j)] {
                    // all rows and columns as `None`, as Python passes them
                    let row_sel = Indices::unordered((rows.len() != n).then_some(rows), n);
                    let j_sel = Indices::ordered((j_cols.len() != nd).then_some(j_cols), nd);
                    // cat x cat reference
                    let mut exp_cc = vec![0.0; i_ncol * j_ncol];
                    for &k in rows {
                        let k = k as usize;
                        if let (Some(i), Some(j)) =
                            (column(i_idx[k], drop == 1), column(j_idx[k], drop == 1))
                        {
                            exp_cc[i * j_ncol + j] += d[k];
                        }
                    }
                    for threads in THREADS {
                        let mut first = None;
                        for _ in 0..2 {
                            let out = with_threads(threads, || {
                                if drop == 1 {
                                    sandwich_cat_cat::<f64, true>(
                                        &i_idx, &j_idx, i_ncol, j_ncol, &d, row_sel, true, true,
                                    )
                                } else {
                                    sandwich_cat_cat::<f64, false>(
                                        &i_idx, &j_idx, i_ncol, j_ncol, &d, row_sel, false, false,
                                    )
                                }
                            });
                            let out = out.unwrap().into_raw_vec_and_offset().0;
                            assert_close(&out, &exp_cc, 1e-12, "cat_cat");
                            match &first {
                                None => first = Some(out),
                                Some(f) => assert!(*f == out, "run-to-run difference"),
                            }
                        }
                    }
                    // cat x dense reference, both layouts, with and without center
                    for (name, xa) in [("C", &x), ("F", &x_f)] {
                        for center in [None, Some(&center[..])] {
                            let nj = j_cols.len();
                            let mut exp = vec![0.0; i_ncol * nj];
                            for &k in rows {
                                let k = k as usize;
                                if let Some(i) = column(i_idx[k], drop == 1) {
                                    for (cj, &j) in j_cols.iter().enumerate() {
                                        let j = j as usize;
                                        exp[i * nj + cj] +=
                                            d[k] * (xa[[k, j]] - center.map_or(0.0, |c| c[j]));
                                    }
                                }
                            }
                            let op = Centered {
                                x: xa.view(),
                                center,
                            };
                            for threads in THREADS {
                                let mut first = None;
                                for _ in 0..2 {
                                    let out = with_threads(threads, || {
                                        if drop == 1 {
                                            sandwich_cat_dense::<f64, true>(
                                                op, &i_idx, i_ncol, &d, row_sel, j_sel, true,
                                            )
                                        } else {
                                            sandwich_cat_dense::<f64, false>(
                                                op, &i_idx, i_ncol, &d, row_sel, j_sel, false,
                                            )
                                        }
                                    });
                                    let out = out.unwrap().into_raw_vec_and_offset().0;
                                    assert_close(&out, &exp, 1e-12, &format!("cat_dense {name}"));
                                    match &first {
                                        None => first = Some(out),
                                        Some(f) => assert!(*f == out, "run-to-run difference"),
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
    fn bad_rows_and_categories_are_errors() {
        let x = Array2::<f64>::zeros((3, 2));
        let op = Centered {
            x: x.view(),
            center: None,
        };
        let d = [1.0; 3];
        let all = Indices::all(3);
        let both = Indices::all(2);
        let err = |what, len| Err(IndexError::new(what, len));
        let cat_dense = |indices: &[i32], rows, j_cols| {
            sandwich_cat_dense::<f64, false>(op, indices, 2, &d, rows, j_cols, false).map(|_| ())
        };
        assert_eq!(
            cat_dense(&[0, 1, 1], Indices::Listed(&[0, 5]), both),
            err("row", 3)
        );
        assert_eq!(
            cat_dense(&[0, 1, 1], Indices::Listed(&[-1]), both),
            err("row", 3)
        );
        assert_eq!(
            cat_dense(&[0, 1, 1], all, Indices::Listed(&[2])),
            err("column", 2)
        );
        assert_eq!(cat_dense(&[0, 1, 7], all, both), err("category", 2));
        let beyond = Indices::Range { start: 1, end: 4 };
        assert_eq!(cat_dense(&[0, 1, 1], beyond, both), err("row", 3));
        let cat_cat = |i: &[i32], j: &[i32], rows| {
            sandwich_cat_cat::<f64, false>(i, j, 2, 2, &d, rows, false, false).map(|_| ())
        };
        assert_eq!(cat_cat(&[0, 1, 1], &[0, 9, 1], all), err("category", 2));
        // j out of range although i * j_ncol + j is inside the result
        assert_eq!(cat_cat(&[0, 0, 0], &[0, 2, 0], all), err("category", 2));
        assert_eq!(
            cat_cat(&[0, 1, 1], &[0, 1, 1], Indices::Listed(&[3])),
            err("row", 3)
        );
        assert_eq!(cat_cat(&[0, 1, 1], &[0, 1, 1], beyond), err("row", 3));
        // nothing to compute: no check of the categories
        assert!(cat_cat(&[0, 9, 1], &[0, 1, 1], Indices::Listed(&[])).is_ok());
    }

    #[test]
    fn checked_chunks_report_the_bad_chunk() {
        let mut idx = vec![0i32; 3 * VALIDATE_CHUNK];
        idx[2 * VALIDATE_CHUNK + 5] = 10;
        let results: Vec<_> = checked_chunks(&idx, 10, "row").collect();
        assert_eq!(results.len(), 3);
        assert!(results[0].is_ok() && results[1].is_ok() && results[2].is_err());
    }
}
