# Sentinalstream — Architecture

Real-time card/payment fraud scoring on the PaySim dataset. A C++/OpenMP engine computes causal behavioral features, Python trains and compares four models, and a Streamlit + Plotly "Command Center" serves scoring, explainability and drift monitoring.

```
data/paysim.csv ──► Python prep ──► cpp_engine (ctypes, zero-copy) ──► 12 features
                                                                          │
                       chronological split (train/val/test, step-snapped) ┤
                                                                          ▼
                            ml/ (4 models) ──► ml/artifacts/model_comparison.json
                                   │                 lightgbm_model.txt
                                   ▼
                            xai_drift/ (SHAP + drift) ──► xai_drift/outputs/*.json
                                   │
                                   ▼
                            app/dashboard.py, app/components.py (Streamlit + Plotly)
```

## Repository layout

| Path | Purpose |
|---|---|
| `cpp_engine/` | `feature_extractor.cpp`, `build_win.sh` / `build_linux.sh`, `wrapper.py` (ctypes loader + pure-Python reference), `benchmark.py` and `benchmark_results.json`. Built `libsentinel.dll` / `libsentinel.so` are git-ignored |
| `data/` | `paysim.csv` (local only, ignored) and `demo_stream.parquet` (tracked sample) |
| `ml/artifacts/` | Trained models and reports. Tracked: `lightgbm_model.txt` and `*.json`. Ignored: `*.pkl`, `*.joblib` |
| `xai_drift/` | SHAP and drift code. Outputs go to `xai_drift/outputs/` |
| `app/` | `dashboard.py` (main) and `components.py` (widgets and charts) |
| `tests/` | Leakage, causality, ABI and schema tests |

---

## 1. Feature schema (12 columns, fixed order)

**Source:** PaySim CSV at `data/paysim.csv`. Raw columns: `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud`.

The model sees exactly these 12 features, in this order. Each can be computed at **pre-authorization time** from the incoming request and from earlier history.

| # | Column | dtype | Computed in | Definition |
|---|---|---|---|---|
| 0 | `amount` | float64 | Python (raw) | Transaction amount |
| 1 | `type_code` | int64 | Python | Fixed map: CASH_IN=0, CASH_OUT=1, DEBIT=2, PAYMENT=3, TRANSFER=4 |
| 2 | `hour_of_day` | int64 | Python | `step % 24`, range 0–23 |
| 3 | `is_merchant_dest` | int64 | Python | 1 if `nameDest` starts with `'M'`, else 0 |
| 4 | `oldbalanceOrg` | float64 | Python (raw) | Sender balance **before** the transaction |
| 5 | `oldbalanceDest` | float64 | Python (raw) | Receiver balance **before** the transaction |
| 6 | `orig_tx_count` | int64 | C++ / OpenMP | Number of earlier transactions by this sender |
| 7 | `dest_tx_count` | int64 | C++ / OpenMP | Number of earlier transactions received by this receiver |
| 8 | `orig_rolling_mean_amt` | float64 | C++ / OpenMP | Expanding mean of `amount` over the sender's earlier transactions; `0.0` if none |
| 9 | `dest_rolling_mean_amt` | float64 | C++ / OpenMP | Expanding mean of `amount` over the receiver's earlier incoming transactions; `0.0` if none |
| 10 | `amount_zscore_dest` | float64 | C++ / OpenMP | `(amount − dest_rolling_mean_amt) / dest_std_prior` (see below) |
| 11 | `time_since_last_dest_tx` | int64 | C++ / OpenMP | `step − (step of the receiver's most recent earlier transaction)`, in hours; `-1` if there is none |

### Causality and the meaning of "rolling"

- **"Earlier" always means strictly smaller `step`.** Rows sharing a `step` never see each other, so the result does not depend on row order inside a step. No row ever sees a later row.
- Despite the `*_rolling_*` column names, the statistics are **expanding (running) statistics over the entire earlier history**. They are *not* fixed-size windows. This keeps per-account state to a few numbers (count, running mean, Welford M2, last step) instead of a buffer of K amounts per account.
- The history is cumulative over the whole timeline, so validation and test rows use train-period history. That is legitimate past information.
- `amount_zscore_dest` uses the receiver's expanding **population** standard deviation (Welford running update) over earlier transactions. It is **`0.0` whenever `dest_tx_count < 2` or the standard deviation is `0`**, so it can never be NaN or infinite.
- `time_since_last_dest_tx` is `-1` when the receiver has no earlier transaction. The `-1` sentinel is used as-is by LightGBM and Random Forest. In the Logistic Regression and Isolation Forest pipelines, `-1` is converted to missing and **imputed with the median computed on the train split only** (median of the non-sentinel train values). The imputer is fitted on train, then applied unchanged to val, test and the app.

### Dropped / excluded columns

| Column | Why |
|---|---|
| `newbalanceOrig`, `newbalanceDest` | Post-transaction balances do not exist at scoring time |
| `errorBalanceOrig`, `errorBalanceDest` | Functions of the post-transaction balances (not built at all) |
| `isFlaggedFraud` | Output of the simulator's own fixed rule, and almost constant |
| `step` | Used as the sort and split key and as the C++ time axis. Not a model feature, because it would not generalize to future time |
| `nameOrig`, `nameDest` | Factorized to dense int64 ids `orig_id` / `dest_id` for C++ only. Never fed to a model |
| `isFraud` | Target, int64 |

### Why post-transaction balances are excluded

1. A real authorization system scores a transaction **before** it settles. At that moment `newbalanceOrig` and `newbalanceDest` do not exist, so any feature derived from them is unavailable in production.
2. **PaySim cancellation caveat.** PaySim is a simulator that includes a fraud-detection / cancellation mechanism. The balance bookkeeping of transactions it treats as fraud is inconsistent with that of legitimate ones. Balance-consistency features (`new − old ± amount`) therefore separate the classes through a **simulator artifact** rather than through real-world behavior. Models that use them reach near-perfect metrics that would not carry over to production.
3. `isFlaggedFraud` is produced by the simulator's fixed rule (large transfers), so it is not an independent signal.
4. `oldbalanceOrg` and `oldbalanceDest` are kept because they are known before authorization. Caveat: PaySim records `oldbalanceDest = 0` for merchant (`M…`) receivers, which is why `is_merchant_dest` is an explicit feature.
5. Metrics on PaySim are still optimistic relative to real data, because the data is synthetic.
6. Enforcement is a unit test (see section 2).

---

## 2. Chronological split (~70 / 15 / 15, step-snapped)

1. Stable-sort all rows by `step` ascending (`kind="stable"`). Ties keep file order. Never shuffle.
2. Let `N` be the row count. Compute the cumulative row count per distinct `step`.
3. Cut step `s1` is the smallest step where cumulative rows ≥ 0.70·N. Cut step `s2` is the smallest step where cumulative rows ≥ 0.85·N.
4. Train is `step ≤ s1`. Val is `s1 < step ≤ s2`. Test is `step > s2`. **No step straddles two partitions.** Sizes are therefore approximately 70/15/15, and the actual counts are written to `model_comparison.json`.
5. **Leakage invariants**, enforced in `tests/`:
   - `max(step_train) < min(step_val)` and `max(step_val) < min(step_test)`.
   - **Forbidden-feature test:** the feature list must equal the 12 names in section 1, in order, and must not contain any of `newbalanceOrig, newbalanceDest, errorBalanceOrig, errorBalanceDest, isFlaggedFraud, isFraud, step, nameOrig, nameDest`.
   - **Causality test:** changing the `amount` or `step` of any rows at or after step `t` leaves every feature of rows at step `≤ t` unchanged.
   - Scalers, imputers (including the `time_since_last_dest_tx` median), thresholds, class weights, `scale_pos_weight` and Isolation Forest fitting use **train only**. Hyperparameter and threshold selection use **val only**. Test is scored once, at the end.
   - Drift reference is train. Drift targets are val and test.
6. The run aborts if any partition has no fraud rows.

---

## 3. Models and app

| Model | Configuration | Role |
|---|---|---|
| Logistic Regression | `class_weight="balanced"`, train-fit scaling, train-median imputation of the `-1` sentinel | Linear baseline |
| Isolation Forest | Unsupervised: fit on train **features only, no labels**; score = `-score_samples`; train-median imputation of the `-1` sentinel; threshold chosen on val | Anomaly baseline |
| Random Forest | `class_weight="balanced_subsample"` | Strong baseline |
| **LightGBM** | `scale_pos_weight` tuned on val AUPRC over `(n_neg/n_pos) × {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}`; search results recorded in the JSON | **Primary scorer** |

Decision thresholds are chosen on val (maximizing F1) and applied unchanged to test.

**Tracked for cloud deployment:** `ml/artifacts/lightgbm_model.txt` (LightGBM native text model), `ml/artifacts/model_comparison.json`, and small JSON metadata/config files (decision threshold, drift configuration) in `ml/artifacts/` and `xai_drift/outputs/`. Large `*.pkl` / `*.joblib` files are git-ignored.

**App: Streamlit + Plotly.** `app/dashboard.py` is the entry point and `app/components.py` holds reusable widgets and charts. The Command Center has 4 tabs:
1. **Live Stream** replays `data/demo_stream.parquet` chronologically through LightGBM, with an alert feed and running fraud-rate charts.
2. **Model Comparison** reads `model_comparison.json` (metrics table, PR curves, confusion matrices).
3. **Explainability** shows global SHAP importance from `shap_global.json` and a per-transaction SHAP explanation computed live.
4. **Drift Monitor** reads `drift_report.json` (PSI per feature, status, prediction drift).

**`data/demo_stream.parquet`** (about 3 MB, tracked in git):
- Built from the **test partition only**, after the features are computed over the full timeline, so the rolling features are correct.
- Keeps every fraud row there (capped) and a seeded random sample of legitimate rows, sorted by `step`. The row count is tuned to stay ≤ 3 MB.
- Columns: `step`, the 12 features, `isFraud`. Precomputed features mean deployment does not need the C++ DLL.

---

## 4. C ABI — `cpp_engine/feature_extractor.cpp`

**Build.** The library is named `libsentinel.dll` (Windows) / `libsentinel.so` (Linux). `cpp_engine/wrapper.py` picks the right file by platform.

```
# Windows, MSYS2 UCRT64 shell:  bash cpp_engine/build_win.sh
g++ -O3 -std=c++17 -fopenmp -shared -static -o cpp_engine/libsentinel.dll cpp_engine/feature_extractor.cpp

# Linux:  bash cpp_engine/build_linux.sh
g++ -O3 -std=c++17 -fopenmp -fPIC -shared -o cpp_engine/libsentinel.so cpp_engine/feature_extractor.cpp
```

`-static` means the DLL loads through `ctypes.CDLL` without MSYS2 on `PATH`. `*.sh` files are pinned to LF endings in `.gitattributes`.

```cpp
#include <stdint.h>

#ifdef _WIN32
  #define SF_API __declspec(dllexport)
#else
  #define SF_API __attribute__((visibility("default")))
#endif

#define SF_ABI_VERSION 2

extern "C" {

/* Returns SF_ABI_VERSION. Python refuses to proceed on mismatch. */
SF_API int32_t sf_abi_version(void);

/*
 * Computes causal behavioral features #6-#11 (see ARCHITECTURE.md section 1).
 *
 * Inputs (read-only, 1-D, C-contiguous, aligned, length n_rows):
 *   step      int64    MUST be sorted non-decreasing
 *   orig_id   int64    dense ids in [0, n_orig_ids)
 *   dest_id   int64    dense ids in [0, n_dest_ids)
 *   amount    float64
 *
 * Outputs (written in place, length n_rows, caller-allocated, may be uninitialised):
 *   out_orig_tx_count           int64
 *   out_dest_tx_count           int64
 *   out_orig_rolling_mean_amt   float64   (expanding mean; 0.0 if no earlier tx)
 *   out_dest_rolling_mean_amt   float64   (expanding mean; 0.0 if no earlier tx)
 *   out_amount_zscore_dest      float64   (0.0 if dest_tx_count < 2 or std == 0)
 *   out_time_since_last_dest_tx int64     (-1 when no earlier tx)
 *
 * Semantics: for row i, "earlier" = rows with step strictly < step[i].
 * n_threads <= 0 means the OpenMP default.
 *
 * Returns 0 on success, otherwise a negative code:
 *   -1 null pointer   -2 n_rows < 0 or n_*_ids < 0   -3 step not sorted
 *   -4 id out of range   -5 allocation failure
 */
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
    int32_t        n_threads);

}
```

### Algorithm (where OpenMP is used)

1. Validate the inputs, including sorted `step` and ids in range (one sequential pass).
2. For each key (orig, dest), build a grouped index with a counting sort: `offsets` (n_ids+1 entries) and `rows` (n_rows entries), both int64. Each entity's rows stay in ascending step order. This is O(n) and sequential.
3. Run `#pragma omp parallel for schedule(dynamic, 4096)` **over entities**. Entities are independent. Each thread walks one entity's rows in step order, keeping the running count, Welford mean and M2, and last step in local variables. Rows with equal `step` are processed as a block that reads the state **before** the block and commits **after** it, which gives the strict "earlier step" rule.
4. Every output element is written by exactly one thread, so there are no races and no atomics.

### Python side (`ctypes`, zero copies)

```python
import ctypes as C, numpy as np
from numpy.ctypeslib import ndpointer
I64  = ndpointer(np.int64,   ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
F64  = ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
I64W = ndpointer(np.int64,   ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
F64W = ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
lib.sf_extract_features.argtypes = [I64, I64, I64, F64,
                                    C.c_int64, C.c_int64, C.c_int64,
                                    I64W, I64W, F64W, F64W, F64W, I64W,
                                    C.c_int32]
lib.sf_extract_features.restype = C.c_int32
```

`ndpointer` raises `TypeError` on a wrong dtype or layout and never copies silently. Output arrays are allocated with `np.empty(n, dtype)` and filled in place by C++. `cpp_engine/wrapper.py` converts the `ctypes.ArgumentError` raised by `ndpointer` into a `TypeError`, and non-zero return codes into `SFError`. Tests (`tests/test_cpp_parity.py`) confirm zero-copy by comparing `arr.ctypes.data` before and after the call, and compare the output against the pure-Python reference (`wrapper.extract_features_py`) within 1e-6 on edge cases and random data.

`cpp_engine/benchmark.py` times the reference against the C++ kernel at 1/2/4/8 threads on 200,000 synthetic rows and writes `cpp_engine/benchmark_results.json` (top-level `n_rows`; per-run `wall_seconds`, `speedup_vs_python`, `peak_rss_mb`).

---

## 5. JSON schemas (draft 2020-12)

Every file carries `schema_version: "1.0.0"`. Timestamps are ISO-8601 UTC. All 12 feature names form this exact list, used by every schema:

`["amount","type_code","hour_of_day","is_merchant_dest","oldbalanceOrg","oldbalanceDest","orig_tx_count","dest_tx_count","orig_rolling_mean_amt","dest_rolling_mean_amt","amount_zscore_dest","time_since_last_dest_tx"]`

### 5a. `ml/artifacts/model_comparison.json`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version","generated_at","dataset","split","feature_columns","models","primary_model"],
  "properties": {
    "schema_version": {"const": "1.0.0"},
    "generated_at": {"type": "string", "format": "date-time"},
    "dataset": {
      "type": "object", "additionalProperties": false,
      "required": ["name","n_rows","fraud_rate"],
      "properties": {
        "name": {"type": "string"},
        "n_rows": {"type": "integer", "minimum": 1},
        "fraud_rate": {"type": "number", "minimum": 0, "maximum": 1}
      }
    },
    "split": {
      "type": "object", "additionalProperties": false,
      "required": ["train","val","test"],
      "properties": {
        "train": {"$ref": "#/$defs/partition"},
        "val":   {"$ref": "#/$defs/partition"},
        "test":  {"$ref": "#/$defs/partition"}
      }
    },
    "feature_columns": {
      "const": ["amount","type_code","hour_of_day","is_merchant_dest","oldbalanceOrg","oldbalanceDest","orig_tx_count","dest_tx_count","orig_rolling_mean_amt","dest_rolling_mean_amt","amount_zscore_dest","time_since_last_dest_tx"]
    },
    "models": {
      "type": "array", "minItems": 4, "maxItems": 4,
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["name","role","supervised","params","train_seconds","threshold","artifact_path","val","test"],
        "properties": {
          "name": {"enum": ["logistic_regression","isolation_forest","random_forest","lightgbm"]},
          "role": {"enum": ["primary","baseline"]},
          "supervised": {"type": "boolean"},
          "params": {"type": "object"},
          "train_seconds": {"type": "number", "minimum": 0},
          "threshold": {"type": "number", "description": "Chosen on val only (max F1). Raw score scale for isolation_forest"},
          "artifact_path": {"type": "string"},
          "tuning": {
            "type": "object", "additionalProperties": false,
            "required": ["scale_pos_weight_selected","search"],
            "description": "Present for lightgbm only",
            "properties": {
              "scale_pos_weight_selected": {"type": "number", "exclusiveMinimum": 0},
              "search": {
                "type": "array", "minItems": 1,
                "items": {
                  "type": "object", "additionalProperties": false,
                  "required": ["scale_pos_weight","val_auprc"],
                  "properties": {
                    "scale_pos_weight": {"type": "number", "exclusiveMinimum": 0},
                    "val_auprc": {"type": "number", "minimum": 0, "maximum": 1}
                  }
                }
              }
            }
          },
          "val":  {"$ref": "#/$defs/metrics"},
          "test": {"$ref": "#/$defs/metrics"}
        }
      }
    },
    "primary_model": {"const": "lightgbm"}
  },
  "$defs": {
    "partition": {
      "type": "object", "additionalProperties": false,
      "required": ["n_rows","n_fraud","step_min","step_max"],
      "properties": {
        "n_rows": {"type": "integer", "minimum": 1},
        "n_fraud": {"type": "integer", "minimum": 1},
        "step_min": {"type": "integer"},
        "step_max": {"type": "integer"}
      }
    },
    "metrics": {
      "type": "object", "additionalProperties": false,
      "required": ["auprc","roc_auc","precision","recall","f1","confusion_matrix"],
      "properties": {
        "auprc": {"type": "number", "minimum": 0, "maximum": 1},
        "roc_auc": {"type": "number", "minimum": 0, "maximum": 1},
        "precision": {"type": "number", "minimum": 0, "maximum": 1},
        "recall": {"type": "number", "minimum": 0, "maximum": 1},
        "f1": {"type": "number", "minimum": 0, "maximum": 1},
        "confusion_matrix": {
          "type": "object", "additionalProperties": false,
          "required": ["tn","fp","fn","tp"],
          "properties": {
            "tn": {"type": "integer", "minimum": 0}, "fp": {"type": "integer", "minimum": 0},
            "fn": {"type": "integer", "minimum": 0}, "tp": {"type": "integer", "minimum": 0}
          }
        }
      }
    }
  }
}
```

### 5b. `xai_drift/outputs/shap_global.json`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object", "additionalProperties": false,
  "required": ["schema_version","generated_at","model","background","n_explained","features"],
  "properties": {
    "schema_version": {"const": "1.0.0"},
    "generated_at": {"type": "string", "format": "date-time"},
    "model": {"const": "lightgbm"},
    "background": {"const": "train"},
    "n_explained": {"type": "integer", "minimum": 1},
    "features": {
      "type": "array", "minItems": 12, "maxItems": 12,
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["name","mean_abs_shap","rank"],
        "properties": {
          "name": {"$ref": "#/$defs/feature_name"},
          "mean_abs_shap": {"type": "number", "minimum": 0},
          "rank": {"type": "integer", "minimum": 1, "maximum": 12}
        }
      }
    }
  },
  "$defs": {
    "feature_name": {"enum": ["amount","type_code","hour_of_day","is_merchant_dest","oldbalanceOrg","oldbalanceDest","orig_tx_count","dest_tx_count","orig_rolling_mean_amt","dest_rolling_mean_amt","amount_zscore_dest","time_since_last_dest_tx"]}
  }
}
```

### 5c. `xai_drift/outputs/drift_report.json`

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object", "additionalProperties": false,
  "required": ["schema_version","generated_at","reference","thresholds","comparisons"],
  "properties": {
    "schema_version": {"const": "1.0.0"},
    "generated_at": {"type": "string", "format": "date-time"},
    "reference": {"const": "train"},
    "thresholds": {
      "type": "object", "additionalProperties": false,
      "required": ["psi_warn","psi_alert","ks_pvalue","dataset_drift_min_alert_features"],
      "properties": {
        "psi_warn": {"const": 0.1}, "psi_alert": {"const": 0.25},
        "ks_pvalue": {"const": 0.01}, "dataset_drift_min_alert_features": {"const": 3}
      }
    },
    "comparisons": {
      "type": "array", "minItems": 2, "maxItems": 2,
      "items": {
        "type": "object", "additionalProperties": false,
        "required": ["target","n_rows","features","prediction_drift","dataset_drift"],
        "properties": {
          "target": {"enum": ["val","test"]},
          "n_rows": {"type": "integer", "minimum": 1},
          "features": {
            "type": "array", "minItems": 12, "maxItems": 12,
            "items": {
              "type": "object", "additionalProperties": false,
              "required": ["name","psi","ks_stat","ks_pvalue","status"],
              "properties": {
                "name": {"enum": ["amount","type_code","hour_of_day","is_merchant_dest","oldbalanceOrg","oldbalanceDest","orig_tx_count","dest_tx_count","orig_rolling_mean_amt","dest_rolling_mean_amt","amount_zscore_dest","time_since_last_dest_tx"]},
                "psi": {"type": "number", "minimum": 0},
                "ks_stat": {"type": "number", "minimum": 0, "maximum": 1},
                "ks_pvalue": {"type": "number", "minimum": 0, "maximum": 1},
                "status": {"enum": ["ok","warn","alert"]}
              }
            }
          },
          "prediction_drift": {
            "type": "object", "additionalProperties": false,
            "required": ["psi","mean_score_reference","mean_score_target"],
            "properties": {
              "psi": {"type": "number", "minimum": 0},
              "mean_score_reference": {"type": "number", "minimum": 0, "maximum": 1},
              "mean_score_target": {"type": "number", "minimum": 0, "maximum": 1}
            }
          },
          "dataset_drift": {"type": "boolean", "description": "true if at least 3 features have status=alert"}
        }
      }
    }
  }
}
```

PSI uses 10 quantile bins taken from train, with `±inf` outer edges and an epsilon of 1e-6. A feature's `status` is `alert` if PSI ≥ 0.25, `warn` if PSI ≥ 0.1, otherwise `ok`. Discrete features (`type_code`, `hour_of_day`, `is_merchant_dest`) use category frequencies instead of quantile bins.
