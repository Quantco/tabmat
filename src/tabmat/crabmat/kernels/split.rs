//! Kernels for the cross sandwich products of `tabmat.CategoricalMatrix`
//! with dense and categorical matrices, and the column bookkeeping of
//! `tabmat.SplitMatrix`.
//!
//! A categorical matrix is stored as one `int32` index per row, giving the
//! column of that row's single nonzero entry (`-1` for a missing value). As
//! in `categorical.rs`, each sandwich kernel is specialised through the
//! `MAY_SKIP` const generic: with it, the category is shifted down by one
//! for a dropped first category and rows whose column comes out negative
//! (the dropped category, or a missing value) are skipped; without it the
//! category is the column, with no check at all.
//!
//! The sandwich products scatter `d[k]` (times a row of the dense matrix)
//! into the result row of each selected row's category. They are
//! parallelised with [`row_partials`]: every thread scatters a contiguous
//! range of rows into its own copy of the result and the copies are summed
//! afterwards, in place of the atomic adds of the C++ version, so the result
//! does not depend on thread timing. The kernels validate `rows` in L1-sized
//! sub-chunks ([`checked_chunks`]) and then load the rows' data without
//! checks, since a check per load cost up to 50% in the kernels whose result
//! fits the cache, and a validation pass over the whole array cost 20% of
//! memory traffic in the parallel, bandwidth-bound case. The categories are
//! checked row by row, as they are read.

use ndarray::Array2;

use super::{category_column, checked_chunks, row_partials, Centered, Float, IndexError, Indices};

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

/// `cat[rows].T @ diag(d[rows]) @ (mat_j - center)[rows, j_cols]`, an
/// `i_ncol x len(j_cols)` matrix, for the categorical matrix with the row
/// categories `indices` and `i_ncol` columns, and `mat_j` any strided view
/// with an optional per-column center: `out[cat[k], :] += d[k] * (mat_j -
/// center)[k, j_cols]` over the rows `k` in `rows`. `d` and `mat_j` have an
/// entry per row of `indices`. An index or category outside its axis is an
/// error: `j_cols` is checked up front, `rows` chunk by chunk and the
/// categories row by row. All rows are walked as a list of them.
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
    let (rows, j_cols) = (rows.as_slice(), j_cols.as_slice());
    let (rows, j_cols) = (&rows[..], &j_cols[..]);
    let out = result.as_slice_mut().expect("standard layout");
    let nj = j_cols.len();
    let n_rows = indices.len().min(d.len()).min(mat_j.nrows());
    let n_cats = i_ncol;
    let centered = mat_j.center.is_some();
    let mu = mat_j.center.unwrap_or(&[]);
    let category = IndexError::new("category", n_cats);
    row_partials(rows.len(), out, move |r, out| {
        for rows in checked_chunks(&rows[r], n_rows, "row") {
            for &k in rows? {
                let k = k as usize;
                // SAFETY (all unchecked loads in this loop): the chunk of
                // `rows` was just checked against the lengths of `indices`
                // and `d` and the rows of `mat_j`; `j_cols` was checked
                // above, and `mu` has an entry per column of `mat_j`.
                let (index, dk) = unsafe { (*indices.get_unchecked(k), *d.get_unchecked(k)) };
                let Some(i) = category_column::<MAY_SKIP>(index, drop_first) else {
                    continue;
                };
                if i >= n_cats {
                    return Err(category);
                }
                let out_row = &mut out[i * nj..(i + 1) * nj];
                if centered {
                    unsafe { add_row::<F, true>(mat_j, mu, k, dk, j_cols, out_row) };
                } else {
                    unsafe { add_row::<F, false>(mat_j, mu, k, dk, j_cols, out_row) };
                }
            }
        }
        Ok(())
    })?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// sandwich_cat_cat: cat_i.T @ diag(d) @ cat_j
// ---------------------------------------------------------------------------

/// `cat_i[rows].T @ diag(d[rows]) @ cat_j[rows]`, an `i_ncol x j_ncol`
/// matrix, for the categorical matrices with the row categories `i_indices`
/// and `j_indices`: `out[cat_i[k], cat_j[k]] += d[k]` over the rows `k` in
/// `rows`. `j_indices` and `d` have an entry per row of `i_indices`. An index
/// or category outside its axis is an error: `rows` is checked chunk by
/// chunk and the categories in the loop. All rows are walked as a list of
/// them.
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
    let rows = rows.as_slice();
    let rows = &rows[..];
    let out = result.as_slice_mut().expect("standard layout");
    let n_rows = i_indices.len().min(j_indices.len()).min(d.len());
    let i_cat = IndexError::new("category", i_ncol);
    let j_cat = IndexError::new("category", j_ncol);
    row_partials(rows.len(), out, move |r, out| {
        for rows in checked_chunks(&rows[r], n_rows, "row") {
            for &k in rows? {
                let k = k as usize;
                // SAFETY: the chunk of `rows` was just checked against the
                // three lengths.
                let (ii, jj, dk) = unsafe {
                    (
                        *i_indices.get_unchecked(k),
                        *j_indices.get_unchecked(k),
                        *d.get_unchecked(k),
                    )
                };
                // i and j are checked separately: a wrong pair can still
                // land inside the flattened result.
                let Some(i) = category_column::<MAY_SKIP>(ii, i_drop_first) else {
                    continue;
                };
                if i >= i_ncol {
                    return Err(i_cat);
                }
                let Some(j) = category_column::<MAY_SKIP>(jj, j_drop_first) else {
                    continue;
                };
                if j >= j_ncol {
                    return Err(j_cat);
                }
                out[i * j_ncol + j] += dk;
            }
        }
        Ok(())
    })?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// SplitMatrix column bookkeeping
// ---------------------------------------------------------------------------

/// For a `SplitMatrix` whose sub-matrices own the (sorted) global columns
/// `indices[i]`, and a sorted column subset `cols`: the positions in `cols`
/// of the columns of each sub-matrix (`subset_cols_indices`) and the
/// positions of those columns within each sub-matrix (`subset_cols`), such
/// that `indices[i][subset_cols[i]] == cols[subset_cols_indices[i]]`.
pub fn split_col_subsets(indices: &[&[i64]], cols: &[i32]) -> (Vec<Vec<i32>>, Vec<Vec<i32>>) {
    let n_matrices = indices.len();
    let mut next_subset_idx = vec![0usize; n_matrices];
    let mut subset_cols_indices: Vec<Vec<i32>> = vec![Vec::new(); n_matrices];
    let mut subset_cols: Vec<Vec<i32>> = vec![Vec::new(); n_matrices];
    for (i, &col) in cols.iter().enumerate() {
        let col = i64::from(col);
        for j in 0..n_matrices {
            let idx = indices[j];
            let next = &mut next_subset_idx[j];
            while *next < idx.len() && idx[*next] < col {
                *next += 1;
            }
            if *next < idx.len() && idx[*next] == col {
                subset_cols_indices[j].push(i as i32);
                subset_cols[j].push(*next as i32);
                *next += 1;
                break;
            }
        }
    }
    (subset_cols_indices, subset_cols)
}

/// Whether `a` is sorted in nondecreasing order.
pub fn is_sorted(a: &[i64]) -> bool {
    a.windows(2).all(|w| w[1] >= w[0])
}

#[cfg(test)]
mod tests {
    //! The kernels against plain reference loops, over random categories
    //! (with missing values), subsets, both layouts of the dense operand,
    //! with and without a center, and several thread counts.

    use ndarray::Array2;

    use super::super::testing::{assert_close, with_threads, Rng, THREADS};
    use super::*;

    fn column(index: i32, drop_first: i32) -> Option<usize> {
        let col = index - drop_first;
        (col >= 0).then_some(col as usize)
    }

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
                        if let (Some(i), Some(j)) = (column(i_idx[k], drop), column(j_idx[k], drop))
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
                                if let Some(i) = column(i_idx[k], drop) {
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
        // nothing to compute: no check of the categories
        assert!(cat_cat(&[0, 9, 1], &[0, 1, 1], Indices::Listed(&[])).is_ok());
    }

    #[test]
    fn column_bookkeeping() {
        let indices: [&[i64]; 2] = [&[0, 2, 5], &[1, 3, 4]];
        let (sci, sc) = split_col_subsets(&indices, &[0, 1, 3, 5]);
        assert_eq!(sci, [vec![0, 3], vec![1, 2]]);
        assert_eq!(sc, [vec![0, 2], vec![0, 1]]);
        assert!(is_sorted(&[1, 1, 2]));
        assert!(!is_sorted(&[2, 1]));
    }
}
