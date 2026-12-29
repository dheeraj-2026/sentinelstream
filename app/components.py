"""Reusable widgets/charts for the SentinelStream Command Center (owner: Triyam).
Every function takes plain data (dicts / DataFrames) so teammates can feed it their own outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Streamlit >=1.50 wants width="stretch"; older versions want **STRETCH
_v = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}

GREEN, RED, BLUE, MUTED, CARD = "#22c55e", "#ef5b3c", "#1a7fe6", "#9aa3b2", "#2a2f38"
FEATURES = ["amount", "type_code", "hour_of_day", "is_merchant_dest", "oldbalanceOrg", "oldbalanceDest",
            "orig_tx_count", "dest_tx_count", "orig_rolling_mean_amt", "dest_rolling_mean_amt",
            "amount_zscore_dest", "time_since_last_dest_tx"]


def load_json(path: Path):
    """Return parsed JSON, or None if the file is missing/broken (tabs then show a friendly notice)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _style(fig, height=320):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color="#ffffff"))
    fig.update_xaxes(gridcolor="#2b3039"); fig.update_yaxes(gridcolor="#2b3039")
    return fig


def inject_css():
    st.markdown("""<style>
    .kpi{background:#2a2f38;border-radius:14px;padding:20px 24px}
    .kpi p{margin:0;font-size:16px}.kpi h2{margin:6px 0 4px;font-size:32px}
    .up{color:#22c55e}.down{color:#ef5b3c}.muted{color:#9aa3b2}
    </style>""", unsafe_allow_html=True)


def kpi_cards(items):
    """items: list of (label, value, delta_text, 'up'|'down'|'')"""
    for col, (label, value, delta, direction) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="kpi"><p>{label}</p><h2>{value}</h2><span class="{direction}">{delta}</span></div>',
                     unsafe_allow_html=True)


def volume_line(steps, counts, title="Transaction volume per hour"):
    fig = go.Figure(go.Scatter(x=steps, y=counts, mode="lines", line=dict(color="#a9b4c4", width=2.5, shape="spline"),
                               fill="tozeroy", fillcolor="rgba(154,163,178,0.15)"))
    fig.update_layout(title=title, xaxis_title="step (hour)")
    return _style(fig)


def alert_bars(steps, counts, title="Fraud alerts per hour"):
    fig = go.Figure(go.Bar(x=steps, y=counts, marker_color="#3a4150", marker_line=dict(color=RED, width=1)))
    fig.update_layout(title=title, xaxis_title="step (hour)")
    return _style(fig)


def alerts_table(df: pd.DataFrame):
    """df needs: id, step, amount, type, score, status, actual"""
    st.dataframe(df, **STRETCH, hide_index=True, column_config={
        "score": st.column_config.ProgressColumn("Fraud score", min_value=0, max_value=1, format="%.3f"),
        "amount": st.column_config.NumberColumn("Amount", format="%.0f")})


def pr_curve(precision, recall, auprc, title="Precision-Recall (LightGBM, demo stream)"):
    fig = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", line=dict(color=BLUE, width=3),
                               fill="tozeroy", fillcolor="rgba(26,127,230,0.15)"))
    fig.update_layout(title=f"{title}  |  AUPRC = {auprc:.3f}", xaxis_title="Recall", yaxis_title="Precision",
                      yaxis_range=[0, 1.02], xaxis_range=[0, 1])
    return _style(fig)


def metric_bars(models, metric="auprc", split="test"):
    names = [m["name"].replace("_", " ").title() for m in models]
    vals = [m[split][metric] for m in models]
    colors = [BLUE if m["role"] == "primary" else "#3a4150" for m in models]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=colors, text=[f"{v:.3f}" for v in vals], textposition="outside"))
    fig.update_layout(title=f"{metric.upper()} on {split} period", yaxis_range=[0, 1.1])
    return _style(fig)


def confusion_heatmap(cm: dict, title):
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    fig = go.Figure(go.Heatmap(z=z, x=["Pred legit", "Pred fraud"], y=["Actual legit", "Actual fraud"],
                               text=[[f"{v:,}" for v in r] for r in z], texttemplate="%{text}",
                               colorscale=[[0, "#1b1f26"], [1, BLUE]], showscale=False))
    fig.update_layout(title=title, yaxis_autorange="reversed")
    return _style(fig, 280)


def speedup_bars(labels, speedups):
    fig = go.Figure(go.Bar(x=labels, y=speedups, marker_color=[MUTED] + [BLUE] * (len(labels) - 1),
                           text=[f"{s:.1f}x" for s in speedups], textposition="outside"))
    fig.update_layout(title="C++ OpenMP speedup vs pure Python", yaxis_title="speedup (x)")
    return _style(fig)


def shap_global_bar(features):
    f = sorted(features, key=lambda r: r["mean_abs_shap"])
    fig = go.Figure(go.Bar(x=[r["mean_abs_shap"] for r in f], y=[r["name"] for r in f], orientation="h", marker_color=BLUE))
    fig.update_layout(title="Global SHAP importance (mean |SHAP|)")
    return _style(fig, 420)


def shap_waterfall(contribs: dict, base: float, top_k=6):
    """contribs: {feature: signed log-odds contribution}. Shows top_k + 'other'."""
    items = sorted(contribs.items(), key=lambda kv: -abs(kv[1]))
    top, rest = items[:top_k], sum(v for _, v in items[top_k:])
    names = ["Base value"] + [k for k, _ in top] + (["Other features"] if rest else []) + ["Final (log-odds)"]
    vals = [base] + [v for _, v in top] + ([rest] if rest else []) + [0]
    fig = go.Figure(go.Waterfall(x=names, y=vals, measure=["absolute"] + ["relative"] * (len(names) - 2) + ["total"],
                                 increasing=dict(marker_color=RED), decreasing=dict(marker_color=GREEN),
                                 totals=dict(marker_color=BLUE), connector=dict(line=dict(color="#3a4150"))))
    fig.update_layout(title="Why was this transaction scored this way? (red = pushes toward fraud)")
    return _style(fig, 380)


def psi_gauge(psi_value, title="PSI"):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=psi_value, title=dict(text=title),
        gauge=dict(axis=dict(range=[0, 1]), bar=dict(color="#ffffff"),
                   steps=[dict(range=[0, .1], color="#14532d"), dict(range=[.1, .25], color="#854d0e"),
                          dict(range=[.25, 1], color="#7f1d1d")],
                   threshold=dict(line=dict(color=RED, width=4), value=.25))))
    return _style(fig, 260)


def drift_status(psi_value):
    return "Stable" if psi_value < 0.10 else ("Warning" if psi_value < 0.25 else "Drift Alert")


def drift_table(features):
    if not features:
        st.caption("No drift metrics available.")
        return
    df = pd.DataFrame(features)[["name", "psi", "ks_stat", "ks_pvalue", "status"]]
    st.dataframe(df, **STRETCH, hide_index=True, column_config={
        "psi": st.column_config.NumberColumn("PSI", format="%.3f"),
        "ks_stat": st.column_config.NumberColumn("KS stat", format="%.3f"),
        "ks_pvalue": st.column_config.NumberColumn("KS p-value", format="%.2g")})


def psi(ref, cur, bins=10):
    """PSI with quantile bins fitted on the reference (ARCHITECTURE sec.5c: +-inf edges, eps 1e-6)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))
