// SentinelStream causal behavioral feature engine (C++17 + OpenMP).
// Implements the C ABI in ARCHITECTURE.md section 4 (SF_ABI_VERSION 2).
//
// Design
//   * "Earlier" means strictly smaller `step`. Rows that share a step form a block
//     that reads the entity state from BEFORE the block and commits AFTER it.
//   * Rows are grouped per entity (orig / dest) with a counting sort. OpenMP then
//     parallelises over ENTITIES. Every output index belongs to exactly one entity,
//     so exactly one thread ever writes it: no races, no atomics, no locks.
//   * Per-entity state (count, Welford mean, M2, last step) lives in locals
//     (registers / thread stack), never in shared memory, so there is no
//     read-modify-write on shared cache lines. Output slots are write-once.
//   * Variance uses Welford's online algorithm (numerically stable).

#include <stdint.h>

#include <cmath>
#include <new>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
  #define SF_API __declspec(dllexport)
#else
  #define SF_API __attribute__((visibility("default")))
#endif

#define SF_ABI_VERSION 2

namespace {

enum : int32_t {
    SF_OK = 0,
    SF_ERR_NULL = -1,
    SF_ERR_SIZE = -2,
    SF_ERR_UNSORTED = -3,
    SF_ERR_RANGE = -4,
    SF_ERR_ALLOC = -5,
};

// Rows of every entity, contiguous and in ascending row (== ascending step) order.
struct Grouped {
    std::vector<int64_t> offsets;  // n_ids + 1
    std::vector<int64_t> rows;     // n_rows
};

// Stable counting sort of row indices by key. O(n_rows + n_ids).
void group_by_key(const int64_t* key, int64_t n_rows, int64_t n_ids, Grouped& g) {
    g.offsets.assign(static_cast<size_t>(n_ids) + 1, 0);
    g.rows.resize(static_cast<size_t>(n_rows));
    for (int64_t i = 0; i < n_rows; ++i) {
        ++g.offsets[static_cast<size_t>(key[i]) + 1];
    }
    for (int64_t e = 0; e < n_ids; ++e) {
        g.offsets[static_cast<size_t>(e) + 1] += g.offsets[static_cast<size_t>(e)];
    }
    std::vector<int64_t> cursor(g.offsets.begin(), g.offsets.end() - 1);
    for (int64_t i = 0; i < n_rows; ++i) {
        g.rows[static_cast<size_t>(cursor[static_cast<size_t>(key[i])]++)] = i;
    }
}

inline int resolve_threads(int32_t n_threads) {
    if (n_threads > 0) return static_cast<int>(n_threads);
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // namespace

extern "C" {

SF_API int32_t sf_abi_version(void) { return SF_ABI_VERSION; }

SF_API int32_t sf_extract_features(
    const int64_t* step,
    const int64_t* orig_id,
    const int64_t* dest_id,
    const double*  amount,
    int64_t        n_rows,
    int64_t        n_orig_ids,
    int64_t        n_dest_ids,
    int64_t*       out_orig_tx_count,
    int64_t*       out_dest_tx_count,
    double*        out_orig_rolling_mean_amt,
    double*        out_dest_rolling_mean_amt,
    double*        out_amount_zscore_dest,
    int64_t*       out_time_since_last_dest_tx,
    int32_t        n_threads)
{
    // ---- 1. validation (sequential) -------------------------------------------------
    if (!step || !orig_id || !dest_id || !amount || !out_orig_tx_count ||
        !out_dest_tx_count || !out_orig_rolling_mean_amt || !out_dest_rolling_mean_amt ||
        !out_amount_zscore_dest || !out_time_since_last_dest_tx) {
        return SF_ERR_NULL;
    }
    if (n_rows < 0 || n_orig_ids < 0 || n_dest_ids < 0) return SF_ERR_SIZE;

    for (int64_t i = 1; i < n_rows; ++i) {
        if (step[i] < step[i - 1]) return SF_ERR_UNSORTED;
    }
    for (int64_t i = 0; i < n_rows; ++i) {
        if (orig_id[i] < 0 || orig_id[i] >= n_orig_ids ||
            dest_id[i] < 0 || dest_id[i] >= n_dest_ids) {
            return SF_ERR_RANGE;
        }
    }
    if (n_rows == 0) return SF_OK;

    const int nt = resolve_threads(n_threads);

    try {
        // ---- 2/3a. sender pass: count + expanding mean ------------------------------
        {
            Grouped g;
            group_by_key(orig_id, n_rows, n_orig_ids, g);
            const int64_t* offsets = g.offsets.data();
            const int64_t* rows = g.rows.data();

#pragma omp parallel for schedule(dynamic, 4096) num_threads(nt)
            for (int64_t e = 0; e < n_orig_ids; ++e) {
                const int64_t end = offsets[e + 1];
                int64_t cnt = 0;
                double mean = 0.0;
                int64_t j = offsets[e];
                while (j < end) {
                    const int64_t s = step[rows[j]];
                    int64_t k = j;
                    while (k < end && step[rows[k]] == s) ++k;
                    // Block [j, k): read the pre-block state.
                    for (int64_t q = j; q < k; ++q) {
                        const int64_t r = rows[q];
                        out_orig_tx_count[r] = cnt;
                        out_orig_rolling_mean_amt[r] = (cnt > 0) ? mean : 0.0;
                    }
                    // Commit the block.
                    for (int64_t q = j; q < k; ++q) {
                        const double x = amount[rows[q]];
                        ++cnt;
                        mean += (x - mean) / static_cast<double>(cnt);
                    }
                    j = k;
                }
            }
        }

        // ---- 2/3b. receiver pass: count, mean, z-score, recency --------------------
        {
            Grouped g;
            group_by_key(dest_id, n_rows, n_dest_ids, g);
            const int64_t* offsets = g.offsets.data();
            const int64_t* rows = g.rows.data();

#pragma omp parallel for schedule(dynamic, 4096) num_threads(nt)
            for (int64_t e = 0; e < n_dest_ids; ++e) {
                const int64_t end = offsets[e + 1];
                int64_t cnt = 0;
                double mean = 0.0;
                double m2 = 0.0;       // Welford sum of squared deviations
                int64_t last_step = 0; // valid only when cnt > 0
                int64_t j = offsets[e];
                while (j < end) {
                    const int64_t s = step[rows[j]];
                    int64_t k = j;
                    while (k < end && step[rows[k]] == s) ++k;

                    // Block [j, k): every row sees only strictly earlier steps.
                    double sd = 0.0;
                    if (cnt >= 2) {
                        const double var = m2 / static_cast<double>(cnt);  // population
                        if (var > 0.0) sd = std::sqrt(var);
                    }
                    for (int64_t q = j; q < k; ++q) {
                        const int64_t r = rows[q];
                        out_dest_tx_count[r] = cnt;
                        out_dest_rolling_mean_amt[r] = (cnt > 0) ? mean : 0.0;
                        double z = 0.0;
                        if (sd > 0.0) {
                            z = (amount[r] - mean) / sd;
                            if (!std::isfinite(z)) z = 0.0;
                        }
                        out_amount_zscore_dest[r] = z;
                        out_time_since_last_dest_tx[r] = (cnt > 0) ? (s - last_step) : -1;
                    }
                    // Commit the block (Welford update).
                    for (int64_t q = j; q < k; ++q) {
                        const double x = amount[rows[q]];
                        ++cnt;
                        const double delta = x - mean;
                        mean += delta / static_cast<double>(cnt);
                        m2 += delta * (x - mean);
                    }
                    last_step = s;
                    j = k;
                }
            }
        }
    } catch (...) {
        return SF_ERR_ALLOC;
    }
    return SF_OK;
}

}  // extern "C"
