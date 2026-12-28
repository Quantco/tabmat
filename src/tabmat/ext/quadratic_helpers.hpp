#pragma once

#include <algorithm>
#include <vector>
#include <omp.h>

#include "order.h"

// out[i] = x_i' A x_i for the rows x_i of a matrix with dense, sparse and
// categorical columns.
//
// A is a symmetric p x p matrix (row-major) for the columns in the order dense,
// sparse, categorical. X is a dense n x m_dense array in the given order. The
// sparse part is in CSR form with m_sparse columns. codes[c][i] is the category
// of row i in categorical c. It stands for column first[c] + codes[c][i] of A if
// codes[c][i] >= min_code[c], otherwise for a row of zeros.
//
// The rows are processed in blocks. The dense and sparse columns of a block are
// packed into a column-major panel P, so that all loops run along the rows, and
// only one triangle of A is used:
//     x' A x = sum_j x_j (A_jj x_j + 2 sum_{k < j} A_jk x_k)
template <Order order, typename Int, typename F>
void row_quadratic_forms(
    const F* X, Py_ssize_t m_dense,
    const F* Sdata, const Int* Sindices, const Int* Sindptr, Py_ssize_t m_sparse,
    const std::vector<const int*>& codes,
    const std::vector<Py_ssize_t>& first,
    const std::vector<Py_ssize_t>& min_code,
    const double* A, Py_ssize_t p, Py_ssize_t n, double* out
) {
    constexpr Py_ssize_t block = 256;
    const Py_ssize_t m = m_dense + m_sparse;
    const Py_ssize_t n_cat = codes.size();

    #pragma omp parallel
    {
        std::vector<double> panel(m * block);
        std::vector<double> product(block);
        double* P = panel.data();
        double* t = product.data();

        #pragma omp for
        for (Py_ssize_t start = 0; start < n; start += block) {
            const Py_ssize_t nb = std::min(block, n - start);
            double* h = out + start;
            std::fill(h, h + nb, 0.0);

            if constexpr (order == Order::F) {
                for (Py_ssize_t j = 0; j < m_dense; j++) {
                    std::copy(X + j * n + start, X + j * n + start + nb, P + j * block);
                }
            } else {
                for (Py_ssize_t r = 0; r < nb; r++) {
                    for (Py_ssize_t j = 0; j < m_dense; j++) {
                        P[j * block + r] = X[(start + r) * m_dense + j];
                    }
                }
            }
            if (m_sparse > 0) {
                std::fill(P + m_dense * block, P + m * block, 0.0);
                for (Py_ssize_t r = 0; r < nb; r++) {
                    for (Int q = Sindptr[start + r]; q < Sindptr[start + r + 1]; q++) {
                        P[(m_dense + Sindices[q]) * block + r] += Sdata[q];
                    }
                }
            }

            for (Py_ssize_t j = 0; j < m; j++) {
                const double* Aj = A + j * p;
                const double* Pj = P + j * block;
                const double diagonal = 0.5 * Aj[j];
                #pragma omp simd
                for (Py_ssize_t r = 0; r < nb; r++) {
                    t[r] = diagonal * Pj[r];
                }
                Py_ssize_t k = 0;
                // Four columns at a time, to load and store t less often.
                for (; k + 4 <= j; k += 4) {
                    const double* Pk = P + k * block;
                    const double a0 = Aj[k], a1 = Aj[k + 1];
                    const double a2 = Aj[k + 2], a3 = Aj[k + 3];
                    #pragma omp simd
                    for (Py_ssize_t r = 0; r < nb; r++) {
                        t[r] += a0 * Pk[r] + a1 * Pk[block + r]
                            + a2 * Pk[2 * block + r] + a3 * Pk[3 * block + r];
                    }
                }
                for (; k < j; k++) {
                    const double* Pk = P + k * block;
                    const double a = Aj[k];
                    #pragma omp simd
                    for (Py_ssize_t r = 0; r < nb; r++) {
                        t[r] += a * Pk[r];
                    }
                }
                for (Py_ssize_t c = 0; c < n_cat; c++) {
                    const int* code = codes[c] + start;
                    const Py_ssize_t offset = first[c];
                    const Py_ssize_t lowest = min_code[c];
                    for (Py_ssize_t r = 0; r < nb; r++) {
                        if (code[r] >= lowest) {
                            t[r] += Aj[offset + code[r]];
                        }
                    }
                }
                #pragma omp simd
                for (Py_ssize_t r = 0; r < nb; r++) {
                    h[r] += 2.0 * Pj[r] * t[r];
                }
            }

            for (Py_ssize_t c = 0; c < n_cat; c++) {
                for (Py_ssize_t r = 0; r < nb; r++) {
                    const Py_ssize_t code = codes[c][start + r];
                    if (code < min_code[c]) {
                        continue;
                    }
                    const double* row = A + (first[c] + code) * p;
                    double value = row[first[c] + code];
                    for (Py_ssize_t e = c + 1; e < n_cat; e++) {
                        const Py_ssize_t other = codes[e][start + r];
                        if (other >= min_code[e]) {
                            value += 2.0 * row[first[e] + other];
                        }
                    }
                    h[r] += value;
                }
            }
        }
    }
}

template <typename Int, typename F>
void _row_quadratic_forms(
    bool c_order, const F* X, Py_ssize_t m_dense,
    const F* Sdata, const Int* Sindices, const Int* Sindptr, Py_ssize_t m_sparse,
    const std::vector<const int*>& codes,
    const std::vector<Py_ssize_t>& first,
    const std::vector<Py_ssize_t>& min_code,
    const double* A, Py_ssize_t p, Py_ssize_t n, double* out
) {
    if (c_order) {
        row_quadratic_forms<Order::C>(
            X, m_dense, Sdata, Sindices, Sindptr, m_sparse,
            codes, first, min_code, A, p, n, out
        );
    } else {
        row_quadratic_forms<Order::F>(
            X, m_dense, Sdata, Sindices, Sindptr, m_sparse,
            codes, first, min_code, A, p, n, out
        );
    }
}
