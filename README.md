# SentinelStream

> A research-grade prototype of a real-time payment fraud detection engine (`v1.0.0`).
> Technical contract and design details: [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## 1. What SentinelStream Is

SentinelStream is a **small, research-grade prototype** of the kind of fraud engine a bank runs on every payment. Its job is to flag a fraudulent transfer **before the money leaves the account**, not hours later.

To make that realistic, the system only uses information that exists **at the moment a payment is started**: the amount, the type, the balances *before* the transfer, and the earlier history of the sender and receiver. It never looks at anything that happens afterwards (no post-transaction balances, no future transactions). This is called strict **pre-authorization** scoring with **zero future-data leakage**.

It is built and tested on **PaySim**, a public synthetic dataset of **6,362,620** mobile-money transactions, of which **8,213 (0.129%)** are fraud.

---

## 2. Milestones Complete (5/5 Verified on `main`)

| # | Milestone | Scope | Status |
|---|---|---|---|
| 1 | High-speed C++17 feature engine | `cpp_engine/` — 12 features, OpenMP parallelization, zero-copy Python bindings, benchmark | ✅ Done & Merged |
| 2 | Leak-free data pipeline, simulator & EDA | `data/` — chronological PaySim split, `stream_simulator.py`, `eda_audit.py` | ✅ Done & Merged |
| 3 | 4-model ML benchmark + stabilized LightGBM | `ml/` — Isolation Forest, Logistic Regression, Random Forest, LightGBM (primary) | ✅ Done & Merged |
| 4 | Explainability (SHAP) & drift monitoring | `xai_drift/` — global/local TreeSHAP, PSI/KS drift reports, `inject_drift` | ✅ Done & Merged |
| 5 | 5-tab Streamlit Command Center & themes | `app/` & `.streamlit/config.toml` — 4 synchronized themes, Overview, Live Stream, Model Comparison, Explainability, Drift Monitor | ✅ Done & Merged |

All **54 / 54 `pytest` tests** pass across 6 test suites (0 failed, 0 skipped).

### 2.1 High-speed C++17 feature engine — `cpp_engine/`

- Computes the **12 features** the model uses. Six are behavioral "velocity" features computed in C++ (e.g. how many earlier transactions the sender has made, how unusual this amount is for the receiver, hours since the receiver was last paid).
- Every feature is **causal**: a transaction can only see transactions from strictly earlier time steps.
- Called from Python with zero data copying (`cpp_engine/wrapper.py`), and automatically checked against a pure-Python reference implementation.
- **Measured speed** (`cpp_engine/benchmark_results.json`, 200,000 synthetic rows, 8-CPU Windows laptop):

| Engine | Time | Speedup vs. Python |
|---|---:|---:|
| Pure Python | 451.0 ms | 1.0× |
| C++ (1 thread) | 18.6 ms | 24.3× |
| C++ (4 threads, best) | **12.0 ms** | **37.7×** |
| C++ (8 threads) | 13.9 ms | 32.4× |

C++ and Python outputs match to within 2.8 × 10⁻¹⁴ (floating-point noise).

### 2.2 Leak-free data pipeline, stream simulator & EDA audit — `data/`

- All 6,362,620 PaySim rows are sorted by time and split **chronologically** (the model is always tested on the *future*, never on a random shuffle). Source: `data/split_metadata.json`.

| Split | Rows | Fraud cases | Fraud rate | Time steps (hours) |
|---|---:|---:|---:|---|
| Train | 4,463,587 | 3,643 | 0.082% | 1–323 |
| Validation | 980,416 | 564 | 0.058% | 324–378 |
| Test | 918,617 | 4,006 | 0.436% | 379–743 |

- **EDA audit (`data/eda_audit.py`, `data/eda_audit_summary.json`):** Highlights a **`5.343×` train-to-test fraud shift ratio** (`0.082%` train vs. `0.436%` test; `0.129%` overall), underscoring why chronological evaluation and drift monitoring are required instead of random train/test splits. The tracked demo stream (`data/demo_stream.parquet`, 99,325 rows across steps 379–382, 38 frauds) has zero missing values, matches the exact canonical feature schema, and spans transaction amounts from median `62,099` (mean `134,220`, p95 `411,780`, max `8,317,724`).
- **Stream simulator (`data/stream_simulator.py`):** Replays `data/demo_stream.parquet` chronologically by fixed batch or hourly step while strictly validating schema, dtypes, finiteness, monotonic `step` order, and absence of forbidden columns.
- Post-transaction fields (`newbalanceOrig`, `newbalanceDest`) and the simulator's own rule flag (`isFlaggedFraud`) are **banned**; automated tests fail if they ever reach the model or simulator.

### 2.3 Four-model benchmark + stabilized LightGBM — `ml/`

Results on the **held-out test period**, from `ml/artifacts/model_comparison.json`. Decision thresholds were chosen on the validation period only.

| Model | AUPRC | Precision | Recall | F1 | False alarms | Frauds caught |
|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest (unsupervised) | 0.019 | 2.7% | 22.2% | 0.048 | 32,289 | 888 / 4,006 |
| Logistic Regression | 0.149 | 14.0% | 32.7% | 0.196 | 8,086 | 1,311 / 4,006 |
| Random Forest | 0.845 | 95.8% | 66.8% | 0.787 | 118 | 2,677 / 4,006 |
| **LightGBM (primary)** | **0.924** | **96.2%** | **77.8%** | **0.860** | **124** | **3,118 / 4,006** |

**Why not just report accuracy?** Fraud is only ~0.13% of transactions, so a model that approves *everything* would be 99.87% "accurate" and catch zero fraud. What matters is **precision** (when we block a payment, are we right?) and **AUPRC** (how well the model ranks fraud above legitimate traffic across all thresholds). LightGBM catches 78% of test-period fraud while wrongly flagging just 124 of 914,611 legitimate payments (~0.01%).

**Stabilization fix:** fraud is so rare that LightGBM weights each fraud case ~306× more heavily than a normal one, which can make individual tree-leaf values blow up during training. Capping each leaf's update (`max_delta_step=1.0`), adding L2 regularization (`reg_lambda=1.0`), and disabling `boost_from_average` keeps training numerically stable (`ml/train.py`).

### 2.4 Explainability & drift monitoring — `xai_drift/`

- **Global & local SHAP** (`xai_drift/shap_explainer.py`, `xai_drift/outputs/shap_global.json`): TreeSHAP over the primary LightGBM model (500 train background samples) ranks `is_merchant_dest` (#1, mean |SHAP| `1.334`), `type_code` (#2, `0.882`), and `oldbalanceOrg` (#3, `0.588`) as the top global drivers, and supports live single-transaction explanations (~10 ms/row) for the dashboard.
- **PSI / KS drift monitoring** (`xai_drift/drift_monitor.py`, `xai_drift/outputs/drift_report.json`): Compares full `val` (980,416 rows) and `test` (918,617 rows) splits against `train` across all 12 features plus prediction scores. Only `time_since_last_dest_tx` triggers a PSI alert (`val = 0.268`, `test = 0.647`, reflecting longer inter-transaction gaps in later hours), while `hour_of_day` is a `warn` on `test` (`0.112`); `dataset_drift` remains `false` on both splits (`< 3` alert features). Includes an `inject_drift` helper for interactive dashboard stress-testing.

### 2.5 5-Tab Streamlit Command Center — `app/`

Built with Streamlit and Plotly (`app/dashboard.py`, `app/components.py`, `app/themes.py`, `.streamlit/config.toml`), running entirely from tracked repository artifacts (no git-ignored PaySim CSV or full Parquet splits required). Includes a synchronized **4-theme design token system** (**Warm Ledger** default editorial cream/terracotta, **Obsidian Ops** dark carbon, **Paper Slate** institutional light mode, and **Quant Terminal** charcoal/tungsten) with responsive tablet/mobile breakpoints, theme-synchronized Plotly charts (`style_plotly`), and an Executive Command Bar sourced directly from loaded model/benchmark artifacts:

1. **Overview** — Plain-English executive landing page framed around instant digital payment rails (UPI, IMPS, NEFT), with a 4-card human-impact KPI strip (C++17 speed, frauds intercepted, customer friction per 10k legit transfers, live TreeSHAP audit latency), a 4-step visual pre-authorization pipeline, a guided tab map, and a collapsible plain-English risk/ML glossary.
2. **Live Stream** — Replays `data/demo_stream.parquet` chronologically through `StreamSimulator` and the LightGBM model with both sidebar and mobile-friendly inline Step / Reset controls, equal-height tabular KPI cards, an uncluttered Step 0 buffer summary (with the 12-signal schema in an expander), hourly volume & alert charts, and a live blocked-alerts queue.
3. **Model Comparison** — Displays held-out test metrics from `ml/artifacts/model_comparison.json`, selectable metric comparison bars, a live 4-hour demo-stream PR curve with an explicit sample-vs-full-test AUPRC explanation, a spacious 2×2 confusion-matrix grid with banking translations, and the C++17 OpenMP speedup benchmark (`cpp_engine/benchmark_results.json`).
4. **Explainability** — Visualizes global mean |SHAP| feature importance (`xai_drift/outputs/shap_global.json`) alongside live single-transaction TreeSHAP waterfalls (neutral stone baseline/final anchors, crimson fraud pushes, emerald legit pushes), a plain-English customer-friction Decision Summary, and decoded feature values.
5. **Drift Monitor** — Shows precomputed train-vs-validation/future-test PSI gauges and formatted KS feature tables (`xai_drift/outputs/drift_report.json`) plus an interactive drift stress-test slider (`xai_drift.inject_drift`) with centered, dynamically scaled PSI gauges.

### 2.6 Automated quality guardrails — `tests/`

**54 / 54 `pytest` tests pass** on `main` (0 failed, 0 skipped):

| File | Tests | What it checks |
|---|---:|---|
| `tests/test_cpp_parity.py` | 24 | C++ matches Python, zero-copy calls, ABI/error handling |
| `tests/test_no_leakage.py` | 11 | Chronological split, banned features, causality, `StreamSimulator` schema & column normalization |
| `tests/test_drift.py` | 6 | PSI/KS drift stability, `inject_drift`, schema validation (§5c) |
| `tests/test_ml_pipeline.py` | 4 | Model artifacts + JSON Schema (Draft 2020-12) validation (§5a) |
| `tests/test_shap.py` | 3 | Single-row TreeSHAP + global SHAP schema validation (§5b) |
| `tests/test_ui.py` | 6 | Streamlit `AppTest` 5-tab boot, sidebar + inline stepping & drift injection, 4-theme switching, visual audit formatting & waterfall anchors, dynamic PSI gauge & CWD-safe boot, zero git-ignored data deps |

---

## 3. What This Architecture Could Mean for Indian Banks at Scale

> [!IMPORTANT]
> SentinelStream is an **academic miniature**: one machine, one C++ library, and a synthetic dataset. The numbers above are PaySim results, not real-bank results. This section describes what the same **architectural pattern** would address on real Indian payment rails (**UPI, IMPS, NEFT/RTGS, and card networks**).

- **Decisions before settlement, not after.** UPI alone handles hundreds of millions of transactions a day under tight latency budgets. Computing behavioral features in compiled C++ (37.7× faster than Python in our batch benchmark) is the kind of design that lets fraud scoring fit *inside* the authorization window — targeting sub-millisecond decisions — so a scam is stopped before funds reach a mule account, not traced hours later after they have been layered away.
- **Fewer blocked genuine customers.** Tuning for precision and AUPRC rather than accuracy means catching most fraud while keeping false declines rare. At bank scale, every false decline is a frustrated customer and a call-center ticket — especially during peaks like festival sales and salary days.
- **Built for extreme imbalance and changing scams.** Real traffic is well over 99.8% legitimate, and fraud tactics shift constantly (mule accounts, "digital arrest" and phishing bursts, rapid pass-through transfers). Chronological validation, a stabilized gradient-boosting model, and live PSI/KS drift alerts on `main` target these real failure modes instead of the optimistic results of random train/test splits.
- **Explainable, auditable decisions.** Pairing fast tree-based scoring with per-transaction SHAP explanations gives fraud analysts a human-readable reason for each flag — useful for dispute resolution, customer communication, and RBI-facing audit and compliance work.

**What scaling to a real bank would still require:**

- **Distributed, streaming infrastructure:** per-account state held in a distributed store and updated by a stream processor (e.g. Kafka + Flink), with high availability, instead of a single in-memory process.
- **Richer real-world signals and integration:** account-graph / mule-network features, device fingerprints and location, plus integration with NPCI switches and the bank's core banking system (CBS), validated on real labeled bank data.

---

## 4. Quick Start (Launch Dashboard & Verify)

Requires Python 3.10+ (developed on Python 3.12).

```bash
# 1. Clone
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

# 4. Launch the 5-tab Streamlit Command Center (no dataset download required)
streamlit run app/dashboard.py
```

**Run tests & optional C++ build:**

```bash
# (Optional) Build the C++ library — without it, the 24 C++ parity tests are skipped
# Windows (MSYS2 UCRT64 shell): bash cpp_engine/build_win.sh
# Linux:                        bash cpp_engine/build_linux.sh

# Run the full test suite (expect 54 passed with the C++ library built)
pytest -v
```

**Inspect the committed artifacts (no dataset download needed):**

```bash
# Test-period AUPRC for all four models
python -c "import json; d=json.load(open('ml/artifacts/model_comparison.json')); [print(m['name'], round(m['test']['auprc'], 3)) for m in d['models']]"

# Top 3 global SHAP features and test-split drift status
python -c "import json; s=json.load(open('xai_drift/outputs/shap_global.json')); d=json.load(open('xai_drift/outputs/drift_report.json')); print('Top SHAP:', [(f['name'], f['mean_abs_shap']) for f in s['features'][:3]]); print('Drift:', [(c['target'], c['dataset_drift']) for c in d['comparisons']])"

# EDA audit summary & demo stream stats
python -c "import json; e=json.load(open('data/eda_audit_summary.json')); print('Train->Test fraud shift:', e['paysim_reference_rates']['test_to_train_shift_ratio'], 'x | Demo rows:', e['demo_stream']['n_rows'], '| Frauds:', e['demo_stream']['fraud_count'])"

# Re-run the C++ vs. Python benchmark (needs the C++ library; overwrites cpp_engine/benchmark_results.json)
python cpp_engine/benchmark.py
```

**Rebuild the full pipeline** (requires the PaySim CSV placed at `data/paysim.csv`, which is not tracked in git):

```bash
python data/prepare_dataset.py --input data/paysim.csv --output-dir data
python -m ml.train
python -m xai_drift.generate_reports
```

---

## Repository Layout

| Path | Contents |
|---|---|
| `app/` | `dashboard.py` (5-tab Command Center), `components.py` (theme-synchronized Plotly charts & hairline KPI/table widgets), `themes.py` (4 synchronized themes + responsive breakpoints: Warm Ledger [default], Obsidian Ops, Paper Slate, Quant Terminal) |
| `.streamlit/` | `config.toml` (default Warm Ledger cream theme synced for zero-flash startup locally & on Streamlit Community Cloud) |
| `cpp_engine/` | `feature_extractor.cpp`, `build_win.sh`, `build_linux.sh`, `wrapper.py`, `benchmark.py`, `benchmark_results.json` |
| `data/` | `prepare_dataset.py`, `stream_simulator.py`, `eda_audit.py`, `eda_audit_summary.json`, `split_metadata.json`, `demo_stream.parquet` |
| `ml/` | `train.py`, `evaluate.py`, `artifacts/lightgbm_model.txt`, `artifacts/model_comparison.json` |
| `xai_drift/` | `drift_monitor.py`, `shap_explainer.py`, `generate_reports.py`, `outputs/drift_report.json`, `outputs/shap_global.json` |
| `tests/` | `test_cpp_parity.py`, `test_no_leakage.py`, `test_ml_pipeline.py`, `test_drift.py`, `test_shap.py`, `test_ui.py` |
| `ARCHITECTURE.md` | Feature contract, C ABI, split rules, JSON schemas |
