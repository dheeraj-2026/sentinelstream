"""SentinelStream Command Center - run with:  streamlit run app/dashboard.py   (owner: Triyam)"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

for _p in (str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import components as C

ROOT = Path(__file__).resolve().parents[1]
P = dict(model=ROOT / "ml/artifacts/lightgbm_model.txt", cmp=ROOT / "ml/artifacts/model_comparison.json",
         stream=ROOT / "data/demo_stream.parquet", bench=ROOT / "cpp_engine/benchmark_results.json",
         shap=ROOT / "xai_drift/outputs/shap_global.json", drift=ROOT / "xai_drift/outputs/drift_report.json")
TYPES = {0: "CASH_IN", 1: "CASH_OUT", 2: "DEBIT", 3: "PAYMENT", 4: "TRANSFER"}

st.set_page_config(page_title="SentinelStream", page_icon="🛡️", layout="wide")
C.inject_css()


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
        df, info = pd.concat(sim.iter_batches(50_000), ignore_index=True), dict(vars(sim.stats))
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


def parse_benchmark(d):
    """Tolerant reader for cpp_engine/benchmark_results.json -> (labels, speedups, rss_mb)."""
    runs = None
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            runs = v; break
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in v.values()):
            runs = [{"label": k, **x} for k, x in v.items()]; break
    if not runs:
        return None
    labels, sp, rss = [], [], []
    for i, r in enumerate(runs):
        lab = r.get("label") or r.get("name") or r.get("engine") or (f"C++ {r['threads']}T" if "threads" in r else f"run {i}")
        labels.append(str(lab)); sp.append(float(r.get("speedup_vs_python", 1.0))); rss.append(r.get("peak_rss_mb"))
    return labels, sp, rss


# ---------- guard: required artifacts ----------
missing = [k for k in ("model", "stream", "cmp") if not P[k].exists()]
st.title("SentinelStream Command Center")
st.caption("Real-time pre-authorization fraud scoring | C++ OpenMP features | LightGBM | SHAP | PSI/KS drift")
if missing:
    st.error("Missing files: " + ", ".join(str(P[k].relative_to(ROOT)) for k in missing) +
             ". Run `git pull` on main and start the app from the repo root.")
    st.stop()

cmp = C.load_json(P["cmp"])
lgbm = next(m for m in cmp["models"] if m["name"] == "lightgbm")
THR = lgbm["threshold"]
df, stream_info = load_stream()
N = len(df)

# ---------- sidebar: stream controls ----------
st.session_state.setdefault("pos", 0)
with st.sidebar:
    st.header("Stream controls")
    per_tick = st.slider("Transactions per tick", 10, 1000, 200, 10)
    play = st.toggle("Auto-play (1 tick / second)")
    c1, c2 = st.columns(2)
    if c1.button("Step"): st.session_state.pos += per_tick
    if c2.button("Reset"): st.session_state.pos = 0
    st.progress(min(st.session_state.pos / N, 1.0), text=f"{min(st.session_state.pos, N):,} / {N:,} replayed")
    st.caption(f"Decision threshold (val-tuned): {THR:.4f}")
    if stream_info:
        st.caption(f"Stream: {stream_info['fraud_count']} frauds in {stream_info['n_rows']:,} rows, "
                   f"steps {stream_info['step_min']}-{stream_info['step_max']} (validated by StreamSimulator)")
pos = min(st.session_state.pos, N)

t1, t2, t3, t4 = st.tabs(["Live Stream", "Model Comparison", "Explainability", "Drift Monitor"])

# ---------- Tab 1: Live Stream ----------
with t1:
    seen = df.iloc[:pos]
    alerts = seen[seen.score >= THR]
    tp, n_fraud = int(alerts.isFraud.sum()), int(seen.isFraud.sum())
    C.kpi_cards([("Transactions processed", f"{pos:,}", f"of {N:,} in demo stream", "muted"),
                 ("Fraud alerts triggered", f"{len(alerts):,}", f"{tp} confirmed fraud", "down" if len(alerts) else "muted"),
                 ("Precision so far", f"{tp / len(alerts):.1%}" if len(alerts) else "-", "of alerts that were real", "up"),
                 ("Recall so far", f"{tp / n_fraud:.1%}" if n_fraud else "-", f"{tp} of {n_fraud} frauds caught", "up")])
    if pos == 0:
        st.info("Press **Step** or switch on **Auto-play** in the sidebar to start replaying transactions.")
    else:
        vol = seen.groupby("step").size().tail(48)
        alr = alerts.groupby("step").size().reindex(vol.index, fill_value=0)
        a, b = st.columns(2)
        a.plotly_chart(C.volume_line(vol.index, vol.values), **C.STRETCH)
        b.plotly_chart(C.alert_bars(alr.index, alr.values), **C.STRETCH)
        st.subheader("Machine Learning Fraud Alerts (latest 10)")
        if len(alerts):
            t = alerts.tail(10).iloc[::-1].copy()
            t["status"] = "Flagged"; t["actual"] = np.where(t.isFraud == 1, "Fraud", "Legit")
            C.alerts_table(t[["id", "step", "type", "amount", "score", "status", "actual"]])
        else:
            st.caption("No alerts yet.")

# ---------- Tab 2: Model Comparison ----------
with t2:
    rows = [{"Model": m["name"], "Role": m["role"], "AUPRC": m["test"]["auprc"], "ROC-AUC": m["test"]["roc_auc"],
             "Precision": m["test"]["precision"], "Recall": m["test"]["recall"], "F1": m["test"]["f1"],
             "False alarms": m["test"]["confusion_matrix"]["fp"], "Frauds caught": m["test"]["confusion_matrix"]["tp"]}
            for m in cmp["models"]]
    st.subheader("Held-out test period")
    st.dataframe(pd.DataFrame(rows), **C.STRETCH, hide_index=True)
    metric = st.radio("Metric", ["auprc", "f1", "precision", "recall", "roc_auc"], horizontal=True)
    a, b = st.columns(2)
    a.plotly_chart(C.metric_bars(cmp["models"], metric), **C.STRETCH)
    from sklearn.metrics import precision_recall_curve, average_precision_score
    pr, rc, _ = precision_recall_curve(df.isFraud, df.score)
    b.plotly_chart(C.pr_curve(pr, rc, average_precision_score(df.isFraud, df.score)), **C.STRETCH)
    st.caption("PR curve is computed live on the small demo sample (only a few dozen fraud rows), so it is noisy and "
               "will not match the full-test AUPRC in the table.")
    st.subheader("Confusion matrices (test)")
    for col, m in zip(st.columns(4), cmp["models"]):
        col.plotly_chart(C.confusion_heatmap(m["test"]["confusion_matrix"], m["name"]), **C.STRETCH)
    st.subheader("C++ OpenMP speed-up")
    bench = C.load_json(P["bench"])
    parsed = parse_benchmark(bench) if bench else None
    if parsed:
        labels, sp, rss = parsed
        st.plotly_chart(C.speedup_bars(labels, sp), **C.STRETCH)
        if any(r is not None for r in rss):
            st.caption("Peak RSS (MB): " + ", ".join(f"{l}: {r:.0f}" for l, r in zip(labels, rss) if r is not None))
    else:
        st.info("cpp_engine/benchmark_results.json not found or in an unexpected shape.")

# ---------- Tab 3: Explainability ----------
with t3:
    sg = C.load_json(P["shap"])
    if sg:
        st.plotly_chart(C.shap_global_bar(sg["features"]), **C.STRETCH)
    st.subheader("Explain one transaction")
    pool = alerts.tail(50) if pos and len(alerts) else df.nlargest(50, "score")
    st.caption("Showing recent alerts from the live stream." if pos and len(alerts) else
               "No live alerts yet - showing the 50 highest-scoring transactions.")
    pick = st.selectbox("Transaction", pool.index[::-1],
                        format_func=lambda i: f"{df.at[i, 'id']}  |  score {df.at[i, 'score']:.3f}  |  {df.at[i, 'type']}  |  amount {df.at[i, 'amount']:,.0f}")
    ex = load_explainer()
    if ex is not None:
        r = ex.explain_transaction(df.loc[pick, C.FEATURES], top_k=6)
        contribs, base, ms = {f["name"]: f["shap_value"] for f in r["all_features"]}, r["base_value"], r["latency_ms"]
        src = "xai_drift.SentinelShapExplainer"
    else:
        t0 = time.perf_counter()
        raw = load_model().predict(df.loc[[pick], C.FEATURES], pred_contrib=True)[0]  # last col = base value
        contribs, base, ms = dict(zip(C.FEATURES, raw[:-1])), raw[-1], (time.perf_counter() - t0) * 1000
        src = "LightGBM built-in TreeSHAP (xai_drift/shap not importable)"
    a, b = st.columns([2, 1])
    a.plotly_chart(C.shap_waterfall(contribs, base), **C.STRETCH)
    b.metric("Fraud score", f"{df.at[pick, 'score']:.3f}", "FLAGGED" if df.at[pick, "score"] >= THR else "below threshold")
    b.metric("Explanation time", f"{ms:.1f} ms")
    b.caption(f"Source: {src}")
    b.write("**Actual label:** " + ("Fraud" if df.at[pick, "isFraud"] else "Legit"))
    b.dataframe(df.loc[pick, C.FEATURES].rename("value").to_frame(), **C.STRETCH)

# ---------- Tab 4: Drift Monitor ----------
with t4:
    rep = C.load_json(P["drift"])
    if rep:
        tgt = st.radio("Compare train against", [c["target"] for c in rep["comparisons"]], horizontal=True)
        cc = next(c for c in rep["comparisons"] if c["target"] == tgt)
        a, b = st.columns([1, 2])
        a.plotly_chart(C.psi_gauge(cc["prediction_drift"]["psi"], "Prediction-score PSI"), **C.STRETCH)
        a.metric("Dataset drift", "YES" if cc["dataset_drift"] else "No", f"{sum(f['status'] == 'alert' for f in cc['features'])} alert features (need 3)")
        with b:
            C.drift_table(sorted(cc["features"], key=lambda f: -f["psi"]))
    else:
        st.info("xai_drift/outputs/drift_report.json not found.")
    st.subheader("Interactive drift stress-test")
    intensity = st.slider("Inject drift (0 = none, 1 = severe)", 0.0, 1.0, 0.0, 0.05)
    try:
        from xai_drift.drift_monitor import inject_drift, compute_feature_drift
    except ImportError as e:
        st.warning(f"Needs the xai_drift package on the repo root ({e}).")
    else:
        idx = np.random.default_rng(0).permutation(N)
        ref_df, cur_df = df.iloc[idx[: N // 2]], inject_drift(df.iloc[idx[N // 2:]], intensity)
        feats = compute_feature_drift(ref_df, cur_df)
        worst = max(feats, key=lambda f: f["psi"])
        n_alert = sum(f["status"] == "alert" for f in feats)
        a, b = st.columns(2)
        a.plotly_chart(C.psi_gauge(worst["psi"], f"Worst feature PSI: {worst['name']}"), **C.STRETCH)
        status = C.drift_status(worst["psi"])
        (b.success if status == "Stable" else b.warning if status == "Warning" else b.error)(f"**{status}** - worst PSI {worst['psi']:.3f}")
        b.metric("Features in alert", f"{n_alert} / 12", "DATASET DRIFT - retrain!" if n_alert >= 3 else "below the 3-feature limit",
                 delta_color="inverse" if n_alert >= 3 else "off")
        m = load_model()
        b.metric("Mean fraud score", f"{m.predict(cur_df[C.FEATURES]).mean():.4f}", f"reference {m.predict(ref_df[C.FEATURES]).mean():.4f}", delta_color="off")
        C.drift_table(sorted(feats, key=lambda f: -f["psi"]))
        st.caption("Stable < 0.10 | Warning 0.10-0.25 | Alert >= 0.25. Reference and current are random halves of the demo stream; "
                   "drift is applied with xai_drift.inject_drift.")

# ---------- auto-play tick ----------
if play and st.session_state.pos < N:
    time.sleep(1.0)
    st.session_state.pos += per_tick
    st.rerun()
