# SentinelStream

> **Status:** Active development — temporary repository overview for teammates on `main`.

## 1. Project Overview

**SentinelStream** is a real-time financial fraud detection system built on the PaySim dataset. It combines a zero-copy **C++17 / OpenMP** causal behavioral feature engine, a leak-free **4-model ML pipeline** (Logistic Regression, Isolation Forest, Random Forest, LightGBM), **SHAP explainability & PSI/KS drift monitoring**, and a **Streamlit + Plotly Command Center**.

---

## 2. Current Build Status

| Module | Owner | Branch | Status |
|---|---|---|---|
| `cpp_engine/` & `ARCHITECTURE.md` | Dheeraj | `feat/cpp-engine` | **Done & Merged** |
| `data/` | Nandana | `feat/data-pipeline` | **Core Pipeline & Leakage Tests Done** *(Stream simulator & EDA pending)* |
| `ml/` | Aditya | `feat/ml-models` | **Pending** |
| `xai_drift/` | Shreya | `feat/xai-drift` | **Pending** |
| `app/` | Triyam | `feat/ui-deploy` | **Pending** |

---

## 3. Verified Engineering Highlights (So Far)

### C++17 / OpenMP Feature Engine Benchmark
Measured on **200,000 synthetic rows** (`cpp_engine/benchmark_results.json`, median of 5 timed runs for C++ vs. 1 run for Pure Python; `max_abs_diff_vs_python = 2.84e-14`, zero-copy `ctypes` ABI):

| Configuration | Latency (ms) | Speedup vs. Python | Peak RSS (MB) |
|---|---:|---:|---:|
| Pure Python | 451.04 | 1.00× | 109.69 |
| C++ OpenMP (1 thread) | 18.57 | 24.29× | 52.38 |
| C++ OpenMP (2 threads) | 12.83 | 35.15× | 52.38 |
| C++ OpenMP (4 threads) | **11.98** | **37.66×** | 52.58 |
| C++ OpenMP (8 threads) | 13.94 | 32.35× | 52.65 |

*Note (Amdahl's Law):* At 8 threads on 200k rows, the sequential `O(n)` validation + counting-sort phase and thread/memory contention outweigh additional entity-walk parallelism, causing latency to dip slightly below the 4-thread peak (`37.66×`).

### PaySim Chronological Split (`data/split_metadata.json`)
- **Dataset:** `6,362,620` rows (`8,213` fraud, `0.129%` fraud rate), stable-sorted by `step` and step-snapped at `s1 = 323`, `s2 = 378` with **zero temporal or post-transaction leakage** (`max(step_train) < min(step_val) < min(step_test)`):
  - **Train:** `4,463,587` rows (`70.15%`) · `3,643` fraud · steps `1–323`
  - **Val:** `980,416` rows (`15.41%`) · `564` fraud · steps `324–378`
  - **Test:** `918,617` rows (`14.44%`) · `4,006` fraud · steps `379–743`
- **Tracked Demo Stream:** `data/demo_stream.parquet` — **2.92 MB** (`3,062,482` bytes), `99,325` rows (`38` fraud, steps `379–382`, test partition only, all 12 precomputed causal features).

### Test Suite
- **32 / 32 `pytest` tests passing** — `24` C++ parity, zero-copy & ABI tests + `8` chronological leakage, causality & schema tests.

---

## 4. Teammate Quick-Start

> **Before writing code:** Read [`ARCHITECTURE.md`](ARCHITECTURE.md) first — it defines the 12-feature contract, C ABI, split invariants, and exact JSON schemas. **Never push directly to `main`**; always work on your `feat/...` branch and open a Pull Request.

```bash
# 1. Clone the repository
git clone https://github.com/dheeraj-2026/sentinelstream.git
cd sentinelstream

# 2. Checkout your assigned feature branch (replace with your branch name)
git checkout -b feat/ml-models origin/main
# (or if your branch already exists on remote: git checkout feat/data-pipeline)

# 3. Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt

# 5. (Optional) Rebuild the C++ shared library if not present locally
# Windows (MSYS2 UCRT64): bash cpp_engine/build_win.sh
# Linux:                  bash cpp_engine/build_linux.sh

# 6. Verify your setup
pytest -v
```
