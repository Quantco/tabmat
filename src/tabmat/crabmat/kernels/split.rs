//! Kernels for the column bookkeeping of `tabmat.SplitMatrix`: which
//! columns of a column subset each sub-matrix owns ([`split_col_subsets`]),
//! and whether an index array is sorted ([`is_sorted`]).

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
    use super::*;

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
