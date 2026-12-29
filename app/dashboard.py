"""SentinelStream Command Center - run with:  streamlit run app/dashboard.py   (owner: Triyam)"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

for _p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import components as C
from themes import DEFAULT_THEME_NAME, THEME_NAMES, get_theme

ROOT = Path(__file__).resolve().parents[1]
P = dict(
    model=ROOT / "ml/artifacts/lightgbm_model.txt",
    cmp=ROOT / "ml/artifacts/model_comparison.json",
    stream=ROOT / "data/demo_stream.parquet",
    bench=ROOT / "cpp_engine/benchmark_results.json",
    shap=ROOT / "xai_drift/outputs/shap_global.json",
    drift=ROOT / "xai_drift/outputs/drift_report.json",
)
TYPES = {0: "CASH_IN", 1: "CASH_OUT", 2: "DEBIT", 3: "PAYMENT", 4: "TRANSFER"}
METRIC_LABELS = {
    "auprc": "AUPRC",
    "f1": "F1 Score",
    "precision": "Precision",
    "recall": "Recall",
    "roc_auc": "ROC-AUC",
}
SPLIT_LABELS = {
    "val": "Validation Window (VAL)",
    "test": "Held-Out Future Window (TEST)",
}

st.set_page_config(
    page_title="SentinelStream | Pre-Authorization Risk Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("workspace_theme", DEFAULT_THEME_NAME)
st.session_state.setdefault("pos", 0)
st.session_state.setdefault("per_tick", 200)
theme = get_theme(st.session_state["workspace_theme"])
C.inject_css(theme)


@st.cache_resource
def load_model():
    import lightgbm as lgb

    return lgb.Booster(model_file=str(P["model"]))


@st.cache_data
def load_stream():
    """Replay data via Nandana's StreamSimulator (schema + chronology validated); plain parquet read as fallback."""
    try:
        from data.stream_simulator import StreamSimulator

        sim = StreamSimulator.from_parquet(P["stream"])
        df = pd.concat(sim.iter_batches(50_000), ignore_index=True)
        info = dict(vars(sim.stats))
    except Exception:
        df = pd.read_parquet(P["stream"]).sort_values("step", kind="stable").reset_index(drop=True)
        info = None
    df["score"] = load_model().predict(df[C.FEATURES])
    df["id"] = ["TXN%06d" % i for i in df.index]
    df["type"] = df["type_code"].map(TYPES)
    return df, info


@st.cache_resource
def load_explainer():
    """Shreya's SentinelShapExplainer if the xai_drift package + shap are installed, else None."""
    try:
        from xai_drift.shap_explainer import SentinelShapExplainer

        return SentinelShapExplainer(P["model"])
    except Exception:
        return None


@st.cache_data
def measure_audit_latency_ms(sample_row_values: tuple[float, ...]) -> float:
    """Measure warm single-transaction TreeSHAP explanation latency in milliseconds."""
    row = pd.Series(sample_row_values, index=C.FEATURES)
    ex = load_explainer()
    if ex is not None:
        res = ex.explain_transaction(row, top_k=6)
        return float(res["latency_ms"])
    frame = row.to_frame().T
    t0 = time.perf_counter()
    load_model().predict(frame, pred_contrib=True)
    return (time.perf_counter() - t0) * 1000.0


def parse_benchmark(d):
    """Tolerant reader for cpp_engine/benchmark_results.json -> (labels, speedups, rss_mb, max_diff)."""
    runs = None
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            runs = v
            break
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            runs = [{"label": k, **x} for k, x in v.items()]
            break
    if not runs:
        return None
    labels, sp, rss, diffs = [], [], [], []
    for i, r in enumerate(runs):
        lab = (
            r.get("label")
            or r.get("name")
            or r.get("engine")
            or (f"C++ {r['threads']}T" if "threads" in r else f"run {i}")
        )
        labels.append(str(lab))
        sp.append(float(r.get("speedup_vs_python", 1.0)))
        rss.append(r.get("peak_rss_mb"))
        if r.get("max_abs_diff_vs_python") is not None:
            diffs.append(float(r["max_abs_diff_vs_python"]))
    max_diff = max(diffs) if diffs else None
    return labels, sp, rss, max_diff


# ---------- guard: required artifacts ----------
missing = [k for k in ("model", "stream", "cmp") if not P[k].exists()]
if missing:
    C.command_header(pos=0, total_rows=0, model_label="LightGBM", auprc=0.0, threshold=0.0)
    st.error(
        "Missing required artifacts: "
        + ", ".join(str(P[k].relative_to(ROOT)) for k in missing)
        + ". Run `git pull` on main and start the app from the repo root."
    )
    st.stop()

cmp = C.load_json(P["cmp"])
lgbm = next(m for m in cmp["models"] if m["name"] == "lightgbm")
THR = float(lgbm["threshold"])
PRIMARY_LABEL = C.format_model_name(lgbm["name"])
bench = C.load_json(P["bench"])
parsed_bench = parse_benchmark(bench) if bench else None
max_speedup = max(parsed_bench[1]) if parsed_bench else None

df, stream_info = load_stream()
N = len(df)


def _advance_stream() -> None:
    tick = int(st.session_state.get("per_tick", 200))
    st.session_state.pos = min(int(st.session_state.pos) + tick, N)


def _reset_stream() -> None:
    st.session_state.pos = 0


# ---------- sidebar: theme, stream replay, telemetry ----------
with st.sidebar:
    C.sidebar_section("Workspace Theme", first=True)
    st.selectbox("Theme", THEME_NAMES, key="workspace_theme")
    st.caption(theme.description)

    C.sidebar_section("Stream Replay")
    per_tick = st.slider("Transactions per tick", 10, 1000, key="per_tick", step=10)
    play = st.toggle("Auto-play (1 tick / second)")
    c1, c2 = st.columns(2)
    c1.button("Step", key="sb_step", on_click=_advance_stream)
    c2.button("Reset", key="sb_reset", on_click=_reset_stream)

    pos = min(int(st.session_state.pos), N)
    st.progress(min(pos / max(N, 1), 1.0), text=f"{pos:,} / {N:,} replayed")

    C.sidebar_section("Pipeline Telemetry")
    telemetry_rows = [
        ("Primary Engine", PRIMARY_LABEL),
        ("Block Cutoff", f"τ = {THR:.4f}"),
        ("Replay Buffer", f"{N:,} rows"),
    ]
    if stream_info:
        telemetry_rows.extend(
            [
                ("Sample Frauds", f"{stream_info['fraud_count']:,}"),
                ("Hour Window", f"{stream_info['step_min']}–{stream_info['step_max']} hrs"),
                ("Schema Check", "Verified"),
            ]
        )
    else:
        telemetry_rows.append(("Schema Check", "Fallback"))
    if max_speedup is not None:
        telemetry_rows.append(("C++17 Speedup", f"{max_speedup:.1f}×"))
    C.sidebar_telemetry(telemetry_rows)

# ---------- executive command bar ----------
pos = min(int(st.session_state.pos), N)
C.command_header(
    pos=pos,
    total_rows=N,
    model_label=PRIMARY_LABEL,
    auprc=float(lgbm["test"]["auprc"]),
    threshold=THR,
    max_speedup=max_speedup,
)

t_overview, t1, t2, t3, t4 = st.tabs(
    ["Overview", "Live Stream", "Model Comparison", "Explainability", "Drift Monitor"]
)

# ---------- Tab 0: Overview (Plain-English + Indian Banking POV) ----------
with t_overview:
    dataset_total_rows = int(cmp.get("dataset", {}).get("n_rows", N))
    lgbm_cm = lgbm["test"]["confusion_matrix"]
    total_legit_test = int(lgbm_cm["tn"]) + int(lgbm_cm["fp"])
    total_fraud_test = int(lgbm_cm["tp"]) + int(lgbm_cm["fn"])
    fp_per_10k = (int(lgbm_cm["fp"]) / max(total_legit_test, 1)) * 10_000
    audit_ms = measure_audit_latency_ms(tuple(float(df.iloc[0][f]) for f in C.FEATURES))

    C.overview_hero(dataset_rows=dataset_total_rows)

    C.kpi_cards(
        [
            (
                "Engine Speed",
                f"{max_speedup:.1f}× faster" if max_speedup is not None else "C++17 OpenMP",
                "compiled C++17 · zero checkout lag",
                "ok",
            ),
            (
                "Frauds Intercepted",
                f"{lgbm['test']['recall']:.1%}",
                f"{lgbm_cm['tp']:,} of {total_fraud_test:,} test frauds stopped",
                "ok",
            ),
            (
                "Customer Friction",
                f"{fp_per_10k:.1f} / 10k",
                f"{lgbm_cm['fp']:,} false blocks in {total_legit_test / 100_000:.2f}L legit txns",
                "ok",
            ),
            (
                "Live Auditability",
                f"~{max(1, round(audit_ms)):d} ms",
                "per-payment TreeSHAP reason log",
                "muted",
            ),
        ]
    )

    C.section_header(
        "How Every Payment Is Screened",
        meta="CAUSAL PRE-AUTHORIZATION PIPELINE",
        subtitle="Four sequential checks execute inside the authorization window before funds settle into a recipient account.",
    )
    C.overview_pipeline_strip(threshold=THR)

    C.section_header(
        "Workspace Guide",
        meta="4 OPERATIONAL TABS",
        subtitle="Move from left to right across the tabs above to replay live traffic, verify model benchmarks, audit explanations, or test drift.",
    )
    C.overview_tab_map()
    C.overview_glossary(threshold=THR)

# ---------- Tab 1: Live Stream ----------
with t1:
    with st.expander("How to read this tab", expanded=False):
        st.markdown(
            "- **Step through payments:** Each click of **Step** feeds the next chronological batch of transfers into the pre-authorization scorer.\n"
            f"- **Blocking rule:** Any payment scoring at or above **τ = {THR:.4f}** is automatically flagged before money leaves the sender's account.\n"
            "- **Live quality check:** **Alert Precision** shows how often our blocks are genuinely fraud, while **Cumulative Recall** shows what share of frauds seen so far we stopped."
        )

    act_info, act_step, act_reset = st.columns([3.2, 1.1, 0.9])
    with act_info:
        st.caption(
            f"Inline Stream Controls  ·  Cursor at {pos:,} / {N:,} payments  ·  Batch size: {per_tick:,} txns/step"
        )
    with act_step:
        st.button(f"Step (+{per_tick:,} txns)", key="inline_step", on_click=_advance_stream)
    with act_reset:
        st.button("Reset Stream", key="inline_reset", on_click=_reset_stream)

    seen = df.iloc[:pos]
    alerts = seen[seen.score >= THR]
    tp, n_fraud = int(alerts.isFraud.sum()), int(seen.isFraud.sum())
    C.kpi_cards(
        [
            (
                "Txns Processed",
                f"{pos:,}",
                f"of {N:,} buffered ({pos / max(N, 1):.1%})",
                "muted",
            ),
            (
                "Alerts Triggered",
                f"{len(alerts):,}",
                f"{tp:,} confirmed fraud · τ = {THR:.4f}",
                "alert" if len(alerts) else "muted",
            ),
            (
                "Alert Precision",
                f"{tp / len(alerts):.1%}" if len(alerts) else "—",
                "true frauds among blocked transfers",
                "ok" if len(alerts) else "muted",
            ),
            (
                "Cumulative Recall",
                f"{tp / n_fraud:.1%}" if n_fraud else "—",
                f"{tp:,} of {n_fraud:,} frauds intercepted",
                "ok" if n_fraud else "muted",
            ),
        ]
    )
    if pos == 0:
        C.stream_empty_state(df, THR, stream_info, per_tick)
    else:
        C.section_header(
            "Hourly Traffic & Pre-Authorization Blocks",
            meta=f"STEPS {int(seen['step'].min())}–{int(seen['step'].max())}",
            subtitle="Left shows total hourly transfer volume; right shows how many transfers crossed the automatic fraud-blocking threshold.",
        )
        vol = seen.groupby("step").size().tail(48)
        alr = alerts.groupby("step").size().reindex(vol.index, fill_value=0)
        a, b = st.columns(2)
        a.plotly_chart(C.volume_line(vol.index, vol.values, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)
        b.plotly_chart(C.alert_bars(alr.index, alr.values, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)
        C.section_header(
            "Pre-Authorization Fraud Alert Queue",
            meta=f"LATEST {min(len(alerts), 10)} OF {len(alerts):,} BLOCKS",
            subtitle="Most recent payments stopped at authorization time, paired with their ground-truth audit outcome.",
        )
        if len(alerts):
            t = alerts.tail(10).iloc[::-1].copy()
            t["status"] = "BLOCKED"
            t["actual"] = np.where(t.isFraud == 1, "FRAUD", "LEGIT")
            C.alerts_table(t[["id", "step", "type", "amount", "score", "status", "actual"]])
        else:
            st.caption("No transactions in the replayed window have crossed the decision threshold yet.")

# ---------- Tab 2: Model Comparison ----------
with t2:
    with st.expander("How to read this tab", expanded=False):
        st.markdown(
            "- **Why AUPRC instead of Accuracy:** Because 99.87% of transfers are legitimate, a model that approves everything looks 99.87% 'accurate' while catching zero fraud. **AUPRC** and **Precision** measure whether our blocks actually target real fraud.\n"
            "- **Chronological test split:** Every model is trained on earlier weeks and tested strictly on future weeks (`918,617` held-out payments) so no future patterns leak backward.\n"
            "- **C++17 benchmark:** Confirms the compiled feature engine produces identical numbers to Python up to `37.7×` faster."
        )

    lgbm_cm = lgbm["test"]["confusion_matrix"]
    C.kpi_cards(
        [
            ("Held-Out Test AUPRC", f"{lgbm['test']['auprc']:.4f}", f"{PRIMARY_LABEL} primary model", "ok"),
            ("Test Precision @ τ", f"{lgbm['test']['precision']:.2%}", f"τ = {THR:.4f} (val-tuned)", "ok"),
            ("Test Recall @ τ", f"{lgbm['test']['recall']:.2%}", f"{lgbm_cm['tp']:,} frauds intercepted", "ok"),
            ("Test False Alarms", f"{lgbm_cm['fp']:,}", f"across {lgbm_cm['tn'] + lgbm_cm['fp']:,} legit txns", "muted"),
        ]
    )

    test_meta = cmp.get("split", {}).get("test", {})
    split_tag = (
        f"{test_meta['n_rows']:,} ROWS · STEPS {test_meta['step_min']}–{test_meta['step_max']}"
        if test_meta
        else "HELD-OUT TEST PERIOD"
    )
    C.section_header(
        "Held-Out Test Period Benchmark",
        meta=split_tag,
        subtitle="Head-to-head comparison of four candidate models evaluated on unseen future payment traffic.",
    )

    rows = [
        {
            "Model": C.format_model_name(m["name"]),
            "Role": m["role"].upper(),
            "Threshold": float(m["threshold"]),
            "AUPRC": float(m["test"]["auprc"]),
            "ROC-AUC": float(m["test"]["roc_auc"]),
            "Precision": float(m["test"]["precision"]),
            "Recall": float(m["test"]["recall"]),
            "F1": float(m["test"]["f1"]),
            "False alarms": int(m["test"]["confusion_matrix"]["fp"]),
            "Frauds caught": int(m["test"]["confusion_matrix"]["tp"]),
        }
        for m in cmp["models"]
    ]
    st.dataframe(
        pd.DataFrame(rows),
        **C.STRETCH,
        hide_index=True,
        column_config={
            "Threshold": st.column_config.NumberColumn("Threshold τ", format="%.2f"),
            "AUPRC": st.column_config.NumberColumn("AUPRC", format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
            "F1": st.column_config.NumberColumn("F1", format="%.4f"),
            "False alarms": st.column_config.NumberColumn("False Alarms (FP)", format="%,d"),
            "Frauds caught": st.column_config.NumberColumn("Frauds Caught (TP)", format="%,d"),
        },
    )

    metric = st.radio(
        "Metric",
        ["auprc", "f1", "precision", "recall", "roc_auc"],
        horizontal=True,
        format_func=lambda m: METRIC_LABELS.get(m, m.upper()),
    )
    a, b = st.columns(2)
    a.plotly_chart(C.metric_bars(cmp["models"], metric, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)
    from sklearn.metrics import average_precision_score, precision_recall_curve

    pr, rc, _ = precision_recall_curve(df.isFraud, df.score)
    demo_auprc = float(average_precision_score(df.isFraud, df.score))
    b.plotly_chart(C.pr_curve(pr, rc, demo_auprc, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)

    demo_frauds = int(stream_info["fraud_count"]) if stream_info else int(df["isFraud"].sum())
    demo_hrs = (
        int(stream_info["step_max"]) - int(stream_info["step_min"]) + 1
        if stream_info
        else int(df["step"].nunique())
    )
    test_hrs = (
        int(test_meta["step_max"]) - int(test_meta["step_min"]) + 1
        if test_meta
        else 365
    )
    test_frauds = int(test_meta.get("n_fraud", lgbm_cm["tp"] + lgbm_cm["fn"]))
    C.callout_box(
        f"Why Demo Slice AUPRC ({demo_auprc:.3f}) Differs from Full Held-Out Test AUPRC ({lgbm['test']['auprc']:.4f})",
        f"The left bar chart and table above report the complete {test_hrs}-hour held-out test split "
        f"({test_meta.get('n_rows', 918617):,} payments, {test_frauds:,} frauds). "
        f"To keep this repository lightweight without gigabyte downloads, the right-hand Precision-Recall curve is computed live on the tracked "
        f"{demo_hrs}-hour demo slice ({N:,} payments, {demo_frauds} frauds), where a few borderline cases naturally make small-sample AUPRC lower and steppier.",
    )

    C.section_header(
        "Confusion Matrices",
        meta="2×2 HELD-OUT TEST GRID",
        subtitle="Exact payment counts for legitimate approvals, false customer blocks, missed frauds, and intercepted frauds across all four models.",
    )
    models_list = cmp["models"]
    for row_start in range(0, len(models_list), 2):
        cols = st.columns(2)
        for col, m in zip(cols, models_list[row_start : row_start + 2]):
            col.plotly_chart(
                C.confusion_heatmap(m["test"]["confusion_matrix"], m["name"], theme=theme),
                config=C.PLOTLY_CONFIG,
                **C.STRETCH,
            )
    st.caption(
        "Banking translation: Top-left (TN) = genuine customers paid smoothly · Top-right (FP) = genuine customers inconvenienced by a false block · "
        "Bottom-left (FN) = fraud that slipped past pre-authorization · Bottom-right (TP) = fraud stopped before money left the account."
    )

    bench_rows = f"{bench['n_rows']:,} SYNTHETIC ROWS" if bench and "n_rows" in bench else "ENGINE BENCHMARK"
    C.section_header(
        "C++17 OpenMP Feature Engine Speedup",
        meta=bench_rows,
        subtitle="Throughput gain from computing causal account velocity in compiled multi-threaded C++17 instead of pure Python loops.",
    )
    if parsed_bench:
        labels, sp, rss, max_diff = parsed_bench
        st.plotly_chart(C.speedup_bars(labels, sp, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)
        notes = []
        if any(r is not None for r in rss):
            notes.append("Peak RSS (MB): " + " · ".join(f"{l}: {r:.1f}" for l, r in zip(labels, rss) if r is not None))
        if max_diff is not None:
            notes.append(f"Max numerical parity delta vs Python: {max_diff:.2e}")
        if notes:
            st.caption("  |  ".join(notes))
    else:
        st.info("cpp_engine/benchmark_results.json not found or in an unexpected shape.")

# ---------- Tab 3: Explainability ----------
with t3:
    with st.expander("How to read this tab", expanded=False):
        st.markdown(
            "- **Top chart (Global Drivers):** Shows which payment clues carry the most weight overall across hundreds of audited transactions.\n"
            "- **Bottom chart (Single-Payment Waterfall):** Starts from the neutral baseline (`Base value`, stone) and adds each clue's push—**crimson** bars raise fraud suspicion, **emerald** bars support legitimacy—arriving at `Final log-odds` (stone).\n"
            f"- **Customer-friction threshold:** Even an elevated risk score (for example `p = 0.95`) is **APPROVED** unless it reaches **τ = {THR:.4f}**, protecting genuine customers from hair-trigger freezes."
        )

    sg = C.load_json(P["shap"])
    if sg:
        C.section_header(
            "Global TreeSHAP Attribution",
            meta=f"N = {sg.get('n_explained', 0):,} · BACKGROUND: {str(sg.get('background', 'train')).upper()}",
            subtitle="Overall ranking of the 12 pre-authorization clues by how strongly they move the model's fraud score.",
        )
        st.plotly_chart(C.shap_global_bar(sg["features"], theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)

    pool = alerts.tail(50) if pos and len(alerts) else df.nlargest(50, "score")
    pool_meta = (
        f"LIVE STREAM ALERTS ({len(pool)} RECENT)"
        if pos and len(alerts)
        else "TOP 50 HIGHEST-RISK BUFFERED TRANSACTIONS"
    )
    C.section_header(
        "Single-Transaction Forensic Attribution",
        meta=pool_meta,
        subtitle="Select any flagged or high-risk transfer to audit the exact clues behind its pre-authorization decision.",
    )
    pick = st.selectbox(
        "Transaction",
        pool.index[::-1],
        format_func=lambda i: (
            f"{df.at[i, 'id']}  ·  score {df.at[i, 'score']:.4f}  ·  "
            f"{df.at[i, 'type']}  ·  amount {df.at[i, 'amount']:,.2f}"
        ),
    )
    ex = load_explainer()
    if ex is not None:
        r = ex.explain_transaction(df.loc[pick, C.FEATURES], top_k=6)
        contribs = {f["name"]: f["shap_value"] for f in r["all_features"]}
        base, ms = r["base_value"], r["latency_ms"]
        src = "xai_drift.SentinelShapExplainer"
    else:
        t0 = time.perf_counter()
        raw = load_model().predict(df.loc[[pick], C.FEATURES], pred_contrib=True)[0]
        contribs, base, ms = dict(zip(C.FEATURES, raw[:-1])), raw[-1], (time.perf_counter() - t0) * 1000
        src = "LightGBM built-in TreeSHAP"

    tx_score = float(df.at[pick, "score"])
    is_flagged = tx_score >= THR
    actual_fraud = bool(df.at[pick, "isFraud"])
    top_driver_name, top_driver_val = max(contribs.items(), key=lambda kv: abs(kv[1]))

    if is_flagged:
        decision_summary = (
            f"Blocked before settlement: risk clues led by {top_driver_name} ({top_driver_val:+.2f} log-odds) "
            f"pushed fraud probability to {tx_score:.2%}, crossing the τ = {THR:.4f} ({THR:.2%}) automatic block cutoff."
        )
    elif tx_score >= 0.50:
        decision_summary = (
            f"Approved at pre-authorization: although risk signals ({top_driver_name}: {top_driver_val:+.2f} log-odds) "
            f"elevated the score to {tx_score:.2%}, it stayed below the strict τ = {THR:.4f} ({THR:.2%}) customer-friction cutoff tuned to prevent false freezes."
        )
    else:
        decision_summary = (
            f"Approved at pre-authorization: payment clues kept fraud probability at {tx_score:.2%}, "
            f"well below the τ = {THR:.4f} ({THR:.2%}) automatic blocking cutoff."
        )

    a, b = st.columns([1.95, 1.05])
    with a:
        st.plotly_chart(C.shap_waterfall(contribs, base, theme=theme), config=C.PLOTLY_CONFIG, **C.STRETCH)
        st.caption(f"Attribution engine: {src}")
    with b:
        C.status_banner(
            "DECISION: FLAGGED" if is_flagged else "DECISION: APPROVED",
            f"p = {tx_score:.4f} vs τ = {THR:.4f}",
            tone="alert" if is_flagged else "ok",
        )
        C.callout_box("Decision Summary", decision_summary)
        m1, m2 = st.columns(2)
        m1.metric("Ground Truth", "FRAUD" if actual_fraud else "LEGIT")
        m2.metric("SHAP Latency", f"{ms:.1f} ms")
        feat_frame = (
            pd.DataFrame(
                {
                    "Feature": C.FEATURES,
                    "Observed": [C.format_feature_value(f, float(df.at[pick, f])) for f in C.FEATURES],
                    "SHAP": [float(contribs[f]) for f in C.FEATURES],
                }
            )
            .assign(_abs=lambda d: d["SHAP"].abs())
            .sort_values("_abs", ascending=False)
            .drop(columns="_abs")
        )
        st.dataframe(
            feat_frame,
            **C.STRETCH,
            hide_index=True,
            height=250,
            column_config={
                "Feature": st.column_config.TextColumn("Signal"),
                "Observed": st.column_config.TextColumn("Observed Value"),
                "SHAP": st.column_config.NumberColumn("Log-Odds Δ", format="%+.4f"),
            },
        )

# ---------- Tab 4: Drift Monitor ----------
with t4:
    with st.expander("How to read this tab", expanded=False):
        st.markdown(
            "- **What drift means in banking:** Customer and fraudster habits shift over time—for instance during Diwali/festive shopping spikes, salary-day surges, or when scam rings switch to rapid pass-through mule accounts.\n"
            "- **PSI gauge zones:** **< 0.10** (emerald) = normal day-to-day variation · **0.10–0.25** (amber) = noticeable shift worth watching · **>= 0.25** (crimson) = major distribution shift.\n"
            "- **Retraining guardrail:** Dataset-level drift is declared only when **3 or more** of the 12 signals enter `ALERT`, avoiding false retraining alarms from a single noisy clock/recency feature."
        )

    rep = C.load_json(P["drift"])
    if rep:
        C.section_header(
            "Historical Split Distribution Drift",
            meta=f"REFERENCE: {str(rep.get('reference', 'train')).upper()} · PSI WARN 0.10 / ALERT 0.25",
            subtitle="Compares training-period payment behavior against later validation and future test windows (such as longer recipient gaps in later weeks).",
        )
        tgt = st.radio(
            "Compare train against",
            [c["target"] for c in rep["comparisons"]],
            horizontal=True,
            format_func=lambda s: SPLIT_LABELS.get(str(s).lower(), f"{str(s).upper()} split"),
        )
        cc = next(c for c in rep["comparisons"] if c["target"] == tgt)
        n_split_alerts = sum(f["status"] == "alert" for f in cc["features"])
        a, b = st.columns([1.05, 1.95])
        with a:
            st.plotly_chart(
                C.psi_gauge(cc["prediction_drift"]["psi"], "Prediction-Score PSI", theme=theme),
                config=C.PLOTLY_CONFIG,
                **C.STRETCH,
            )
            C.status_banner(
                "DATASET DRIFT DETECTED" if cc["dataset_drift"] else "DATASET REGIME STABLE",
                f"{n_split_alerts} / 12 alert features (trigger >= 3)",
                tone="alert" if cc["dataset_drift"] else ("warn" if n_split_alerts else "ok"),
            )
            pred_meta = cc.get("prediction_drift", {})
            if "mean_score_reference" in pred_meta and "mean_score_target" in pred_meta:
                st.caption(
                    f"Window volume: {cc['n_rows']:,} payments  ·  "
                    f"Mean risk score: {pred_meta['mean_score_target']:.4f} "
                    f"(train baseline {pred_meta['mean_score_reference']:.4f})"
                )
        with b:
            C.drift_table(sorted(cc["features"], key=lambda f: -f["psi"]))
    else:
        st.info("xai_drift/outputs/drift_report.json not found.")

    C.section_header(
        "Interactive Drift Stress-Test",
        meta="LIVE PSI + TWO-SAMPLE KS",
        subtitle="Drag the slider to simulate a sudden market shock—such as festive transfer surges or a coordinated mule-account burst—and test whether the 3-feature retraining alarm fires.",
    )
    intensity = st.slider("Inject drift (0 = none, 1 = severe)", 0.0, 1.0, 0.0, 0.05)
    try:
        from xai_drift.drift_monitor import compute_feature_drift, inject_drift
    except ImportError as e:
        st.warning(f"Needs the xai_drift package on the repo root ({e}).")
    else:
        idx = np.random.default_rng(0).permutation(N)
        ref_df, cur_df = df.iloc[idx[: N // 2]], inject_drift(df.iloc[idx[N // 2 :]], intensity)
        feats = compute_feature_drift(ref_df, cur_df)
        worst = max(feats, key=lambda f: f["psi"])
        n_alert = sum(f["status"] == "alert" for f in feats)
        status = C.drift_status(worst["psi"])
        tone = "ok" if status == "Stable" else ("warn" if status == "Warning" else "alert")

        a, b = st.columns([1.05, 1.35])
        with a:
            st.plotly_chart(
                C.psi_gauge(worst["psi"], f"Worst Feature PSI · {worst['name']}", theme=theme),
                config=C.PLOTLY_CONFIG,
                **C.STRETCH,
            )
        with b:
            C.status_banner(
                f"REGIME: {status.upper()}",
                f"worst PSI = {worst['psi']:.3f} ({worst['name']})",
                tone=tone,
            )
            m = load_model()
            cur_mean = float(m.predict(cur_df[C.FEATURES]).mean())
            ref_mean = float(m.predict(ref_df[C.FEATURES]).mean())
            C.kpi_cards(
                [
                    (
                        "Features in Alert",
                        f"{n_alert} / 12",
                        "RETRAIN TRIGGERED (>= 3)" if n_alert >= 3 else "within 3-feature operational bound",
                        "alert" if n_alert >= 3 else ("warn" if n_alert > 0 else "ok"),
                    ),
                    (
                        "Mean Fraud Score",
                        f"{cur_mean:.4f}",
                        f"reference baseline {ref_mean:.4f}",
                        "warn" if abs(cur_mean - ref_mean) >= 0.005 else "muted",
                    ),
                ]
            )
        C.drift_table(sorted(feats, key=lambda f: -f["psi"]))
        st.caption(
            "Thresholds: Stable < 0.10 · Warning 0.10–0.25 · Alert >= 0.25. "
            "KS p-value < 0.001 indicates a statistically significant shift between baseline and live distributions."
        )

# ---------- auto-play tick ----------
if play and st.session_state.pos < N:
    time.sleep(1.0)
    st.session_state.pos = min(int(st.session_state.pos) + int(per_tick), N)
    st.rerun()
