# SentinelStream

**Pre-authorization payment fraud detection engine (`v1.1.0`)** combining C++17 feature extraction, leak-free LightGBM scoring, live TreeSHAP explainability, and PSI/KS drift monitoring.

**[Live Web Terminal](https://sentinelstream.streamlit.app)** · **[Architecture Spec](ARCHITECTURE.md)** · **[Latest Release (v1.1.0)](https://github.com/dheeraj-2026/sentinelstream/releases/latest)** · **[License](LICENSE)**

| Metric | Result | Context |
|---|---|---|
| **Feature Engine Speedup** | **37.7×** | `12.0 ms` (C++17 / 4 threads) vs. `451.0 ms` (Pure Python) on 200,000 txns |
| **Held-Out Test AUPRC** | **0.924** | `96.2%` Precision, `77.8%` Recall on `918,617` future transactions |
| **Customer Friction** | **1.4 / 10,000** | `124` false alarms across `914,611` legitimate payments at `τ = 0.9800` |
| **Live Auditability** | **~10 ms / txn** | Single-transaction TreeSHAP attribution for analyst review |
| **Automated Verification** | **54 / 54** | All unit, parity, leakage, schema, and UI tests passing on CI |

---

## What It Solves

On instant payment rails (**UPI**, **IMPS**, **NEFT**), funds settle in seconds and can be layered across mule accounts before a batch review runs. Catching fraud after settlement is too late; risk scoring must run **pre-authorization** using only signals available at the moment a transfer is initiated.

1. **Zero Future Leakage & Strict Causality** — Uses only pre-transaction balances, request metadata, and strictly prior account history. Post-settlement fields (`newbalanceOrig`, `newbalanceDest`) and rule-engine labels (`isFlaggedFraud`) are banned and enforced by tests.
2. **Low-Latency C++17 Extraction** — Computes stateful behavioral velocity features in compiled C++17 with OpenMP parallelization and zero-copy NumPy bindings.
3. **Chronological Validation** — Trained and evaluated strictly forward in time across all **6,362,620** PaySim transactions (**8,213** frauds, **0.129%**), never on random shuffles.
4. **Explainable & Drift-Aware** — Pairs risk scores with per-transaction TreeSHAP attributions and PSI/KS distribution monitoring to detect shifting fraud regimes.

```text
Payment Request
       │
       ▼
┌─────────────────────────┐
│  C++17 OpenMP Engine    │  6 causal velocity signals + 6 raw features (zero-copy)
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  LightGBM Risk Scorer   │  Pre-authorization probability vs. threshold (τ = 0.9800)
└────────────┬────────────┘
             │
             ├──► TreeSHAP Explainer   (~10 ms/txn local & global feature attribution)
             ├──► PSI / KS Monitor     (feature & prediction drift alerts)
             └──► 5-Tab Web Terminal   (interactive replay, benchmarks, and audit views)
```

---

## Benchmarks & Engineering Details

### 1. C++17 OpenMP Feature Engine (`cpp_engine/`)

Computes 6 stateful, strictly causal behavioral velocity signals (`orig_tx_count`, `dest_tx_count`, `orig_rolling_mean_amt`, `dest_rolling_mean_amt`, `amount_zscore_dest`, `time_since_last_dest_tx`) alongside 6 base transaction features. Exposed to Python via zero-copy shared library bindings (`.so` / `.dll`) and verified against a pure-Python reference implementation to within **`2.8 × 10⁻¹⁴`** max absolute difference.

Benchmarked on 200,000 synthetic transactions (8-core Windows laptop, `cpp_engine/benchmark_results.json`):

| Engine | Median Latency | Speedup vs. Python |
|---|---:|---:|
| Pure Python | 451.0 ms | 1.0× |
| C++17 OpenMP (1 thread) | 18.6 ms | 24.3× |
| **C++17 OpenMP (4 threads)** | **12.0 ms** | **37.7×** |
| C++17 OpenMP (8 threads) | 13.9 ms | 32.4× |

### 2. Chronological Data Split & Fraud Shift (`data/`)

All 6,362,620 PaySim rows are partitioned strictly by hourly time step (`data/split_metadata.json`). Fraud prevalence rises by **`5.343×`** from training to held-out future traffic (`0.082%` → `0.436%`), highlighting why random train/test splits overstate real-world performance.

| Split | Rows | Confirmed Frauds | Fraud Rate | Time Window (Hours) |
|---|---:|---:|---:|---:|
| Train | 4,463,587 | 3,643 | 0.082% | 1–323 |
| Validation | 980,416 | 564 | 0.058% | 324–378 |
| Test (Held-Out Future) | 918,617 | 4,006 | 0.436% | 379–743 |

### 3. Model Comparison on Held-Out Future Traffic (`ml/`)

Decision thresholds are tuned strictly on the validation window and evaluated once on the held-out test window (`ml/artifacts/model_comparison.json`):

| Model | AUPRC | Precision | Recall | F1 | False Alarms | Frauds Caught |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest (unsupervised) | 0.019 | 2.7% | 22.2% | 0.048 | 32,289 | 888 / 4,006 |
| Logistic Regression | 0.149 | 14.0% | 32.7% | 0.196 | 8,086 | 1,311 / 4,006 |
| Random Forest | 0.845 | 95.8% | 66.8% | 0.787 | 118 | 2,677 / 4,006 |
| **LightGBM (Primary)** | **0.924** | **96.2%** | **77.8%** | **0.860** | **124** | **3,118 / 4,006** |

- **Why AUPRC instead of accuracy:** With only `0.129%` fraud overall, a model that approves every transfer scores `99.87%` accuracy while catching zero fraud. AUPRC and precision directly measure fraud ranking quality and genuine-customer friction.
- **Imbalance stabilization:** Extreme positive-class weighting (`scale_pos_weight ≈ 306.1`) can destabilize boosted tree leaves; capping leaf updates (`max_delta_step=1.0`), adding L2 regularization (`reg_lambda=1.0`), and setting `boost_from_average=False` keep training numerically stable.

### 4. Explainability & Drift Monitoring (`xai_drift/`)

- **Global & Local TreeSHAP (`xai_drift/outputs/shap_global.json`):** Computed over 500 training background samples, ranking `is_merchant_dest` (`1.334`), `type_code` (`0.882`), and `oldbalanceOrg` (`0.588`) as the top global drivers by mean |SHAP|, with live single-transaction explanations running in **~10 ms/row**.
- **PSI & KS Drift Monitoring (`xai_drift/outputs/drift_report.json`):** Tracks all 12 features and prediction scores against the training distribution. Only `time_since_last_dest_tx` triggers a PSI alert (`0.268` on validation, `0.647` on test due to longer inter-transaction gaps in later hours), while `hour_of_day` logs a `warn` (`0.112`) on test; overall `dataset_drift` remains stable (`false`) on both splits.

---

## Interactive Web Terminal (`app/`)

Explore the live deployment at **[sentinelstream.streamlit.app](https://sentinelstream.streamlit.app)**. The interface supports responsive desktop and mobile layouts and includes 4 synchronized visual themes: **Warm Ledger**, **Obsidian Ops**, **Paper Slate**, and **Quant Terminal**.

- **Overview** — Summarizes pre-authorization latency, fraud interception, customer friction, and end-to-end pipeline architecture.
- **Live Stream** — Replays chronological transactions from `data/demo_stream.parquet` step-by-step with real-time LightGBM scoring and a blocked-alerts queue.
- **Model Comparison** — Compares all four models across held-out test metrics, precision-recall curves, confusion matrices, and C++17 throughput benchmarks.
- **Explainability** — Combines global mean |SHAP| rankings with live single-transaction TreeSHAP waterfalls and plain-English decision summaries.
- **Drift Monitor** — Displays train-vs-validation and train-vs-test PSI/KS diagnostics alongside an interactive drift injection slider for stress-testing.

---

## Quick Start

SentinelStream runs out of the box from tracked demo artifacts (`data/demo_stream.parquet`, trained model, and precomputed JSON reports) — **no dataset download required**. Requires Python 3.10+.

```bash
# 1. Clone the repository
git clone https://github.com/dheeraj-2026/sentinelstream.git
cd sentinelstream

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the web terminal
streamlit run app/dashboard.py
```

### Optional C++ Build & Test Suite

The C++ shared library is optional for launching the dashboard, and required to run the 24 C++ parity tests (otherwise skipped automatically):

```bash
# Build the C++17 OpenMP shared library
# Windows (MSYS2 UCRT64): bash cpp_engine/build_win.sh
# Linux:                  bash cpp_engine/build_linux.sh

# Run the full test suite (54 passed with C++ library built)
pytest -v
```

| Test Suite | Tests | Coverage |
|---|---:|---|
| `tests/test_cpp_parity.py` | 24 | Numerical parity with Python reference, zero-copy bindings, ABI & error handling |
| `tests/test_no_leakage.py` | 11 | Chronological split ordering, banned-feature enforcement, causality, stream replay schema |
| `tests/test_drift.py` | 6 | PSI/KS drift stability, synthetic drift injection, drift report schema validation |
| `tests/test_ml_pipeline.py` | 4 | Model artifact loading and benchmark output schema validation |
| `tests/test_shap.py` | 3 | Live single-row TreeSHAP attribution and global SHAP report schema validation |
| `tests/test_ui.py` | 6 | 5-tab Streamlit boot, stepping controls, theme switching, and drift stress-test UI |

<details>
<summary><strong>Optional: Rebuild the full pipeline from raw PaySim CSV</strong></summary>

Download the PaySim dataset to `data/paysim.csv` (git-ignored) and run:

```bash
python data/prepare_dataset.py --input data/paysim.csv --output-dir data
python -m ml.train
python -m xai_drift.generate_reports
```

</details>

---

## Repository Structure

```text
sentinelstream/
├── app/                   # 5-tab Streamlit terminal, Plotly components, 4-theme system
├── .streamlit/            # Streamlit configuration and default theme tokens
├── cpp_engine/            # C++17 OpenMP feature extractor, build scripts, ctypes wrapper, benchmarks
├── data/                  # Chronological splitter, stream simulator, EDA audit, tracked demo stream
├── ml/                    # 4-model training/evaluation pipeline and saved LightGBM artifacts
├── xai_drift/             # TreeSHAP explainer, PSI/KS drift monitor, precomputed JSON reports
├── tests/                 # 54 automated tests covering parity, leakage, ML, SHAP, drift, and UI
├── ARCHITECTURE.md        # Feature contract, C ABI specification, split rules, JSON schemas
└── LICENSE                # Proprietary all-rights-reserved license
```

---

## Scope & Real-World Banking Context

SentinelStream is an **academic prototype** evaluated on a single machine using the synthetic PaySim dataset; all metrics above reflect PaySim benchmarks rather than live bank traffic. Deploying this pattern at production scale on rails like **UPI**, **IMPS**, or **NEFT** would additionally require:

- **Distributed streaming state:** Horizontally scalable, fault-tolerant state management (e.g., Kafka + Flink with distributed low-latency stores) instead of single-node in-memory arrays.
- **Production signals & rail integration:** Device fingerprints, mule-network account graphs, and direct integration with NPCI payment switches and Core Banking Systems (CBS), calibrated on real labeled transaction history.

---

## License

`Copyright (c) 2026 Dheeraj Mittal and the SentinelStream Contributors. All Rights Reserved.`

Public visibility of this repository is strictly for portfolio review, academic evaluation, and demonstration. See [`LICENSE`](LICENSE) for full terms.
