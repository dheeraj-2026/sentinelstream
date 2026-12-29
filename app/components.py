"""Institutional UI components and theme-synchronized Plotly charts for SentinelStream."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from themes import (
    FONT_MONO,
    FONT_SANS,
    Theme,
    get_theme,
    responsive_layout_css,
    theme_css_variables,
)

# Streamlit >=1.50 wants width="stretch"; older versions want use_container_width=True
_v = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
STRETCH = {"width": "stretch"} if _v >= (1, 50) else {"use_container_width": True}
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": False}


def render_plotly(fig: go.Figure, host=None) -> None:
    """Render a Plotly figure with responsive width and strictly locked static pixel height."""
    target = host if host is not None else st
    fixed_height = int(fig.layout.height or 340)
    fig.update_layout(height=fixed_height, autosize=False)
    if _v >= (1, 50):
        target.plotly_chart(
            fig,
            width="stretch",
            height=fixed_height,
            theme=None,
            config=PLOTLY_CONFIG,
        )
    else:
        target.plotly_chart(
            fig,
            use_container_width=True,
            theme=None,
            config=PLOTLY_CONFIG,
        )

FEATURES = [
    "amount",
    "type_code",
    "hour_of_day",
    "is_merchant_dest",
    "oldbalanceOrg",
    "oldbalanceDest",
    "orig_tx_count",
    "dest_tx_count",
    "orig_rolling_mean_amt",
    "dest_rolling_mean_amt",
    "amount_zscore_dest",
    "time_since_last_dest_tx",
]

FEATURE_DESCRIPTIONS = {
    "amount": "Transfer value requested at initiation",
    "type_code": "Payment rail (CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER)",
    "hour_of_day": "Clock-hour bucket of day (step mod 24)",
    "is_merchant_dest": "Recipient type (1 = Merchant M*, 0 = Personal account)",
    "oldbalanceOrg": "Sender balance immediately before transfer",
    "oldbalanceDest": "Recipient balance immediately before transfer",
    "orig_tx_count": "Prior transfers sent by origin account (causal C++17 state)",
    "dest_tx_count": "Prior transfers received by destination account (causal C++17 state)",
    "orig_rolling_mean_amt": "Sender historical average transfer size",
    "dest_rolling_mean_amt": "Recipient historical average transfer size",
    "amount_zscore_dest": "How unusual this amount is for the recipient (in standard deviations)",
    "time_since_last_dest_tx": "Hours elapsed since recipient was last paid (-1 if first-time recipient)",
}

PAYMENT_TYPES = {0: "CASH_IN", 1: "CASH_OUT", 2: "DEBIT", 3: "PAYMENT", 4: "TRANSFER"}
MODEL_DISPLAY_NAMES = {
    "lightgbm": "LightGBM",
    "random_forest": "Random Forest",
    "logistic_regression": "Logistic Regression",
    "isolation_forest": "Isolation Forest",
}


def format_model_name(name: str) -> str:
    """Normalize internal model keys into canonical institutional display casing."""
    raw = str(name).strip()
    low = raw.lower()
    if low in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[low]
    return raw.replace("_", " ").title().replace("Lightgbm", "LightGBM")


def format_feature_value(feature: str, raw_value: float) -> str:
    """Format raw numeric feature values into human-readable operational strings."""
    val = float(raw_value)
    if feature == "type_code":
        code = int(round(val))
        return f"{PAYMENT_TYPES.get(code, 'UNKNOWN')} ({code})"
    if feature == "is_merchant_dest":
        flag = int(round(val))
        return f"Merchant ({flag})" if flag == 1 else f"Personal ({flag})"
    if feature == "time_since_last_dest_tx":
        hrs = int(round(val))
        return "First-time recipient (-1)" if hrs < 0 else f"{hrs:,} hrs"
    if feature == "hour_of_day":
        hr = int(round(val))
        return f"{hr:02d}:00 (hr {hr})"
    if feature in ("orig_tx_count", "dest_tx_count"):
        return f"{int(round(val)):,}"
    if feature == "amount_zscore_dest":
        return f"{val:+.3f} σ"
    return f"{val:,.2f}"


def format_ks_pvalue(pvalue: float) -> str:
    """Render KS p-values cleanly without raw scientific-notation clutter."""
    p = float(pvalue)
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def _resolve_theme(theme: Theme | str | None = None) -> Theme:
    if isinstance(theme, Theme):
        return theme
    if isinstance(theme, str):
        return get_theme(theme)
    active = st.session_state.get("workspace_theme")
    return get_theme(active)


def load_json(path: Path):
    """Return parsed JSON, or None if the file is missing/broken."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def inject_css(theme: Theme | str | None = None) -> None:
    """Inject workspace theme CSS variables, typography, hairlines, and responsive breakpoints."""
    t = _resolve_theme(theme)
    css_vars = theme_css_variables(t)
    responsive_css = responsive_layout_css()
    st.markdown(
        f"""<style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root, .stApp {{
            {css_vars}
        }}

        /* Main surfaces & typography */
        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {{
            background-color: var(--ss-canvas-bg) !important;
            color: var(--ss-text-primary) !important;
            font-family: var(--ss-font-sans);
        }}

        .stMarkdown, p, h1, h2, h3, h4, h5, h6, label,
        [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"] p {{
            font-family: var(--ss-font-sans);
        }}
        .stMarkdown p, .stMarkdown li {{
            color: var(--ss-text-primary);
        }}
        [data-testid="stCaptionContainer"] p {{
            color: var(--ss-text-muted) !important;
        }}
        [data-testid="stCheckbox"] label span,
        [data-testid="stCheckbox"] label p,
        [data-testid="stToggle"] label p {{
            color: var(--ss-text-primary) !important;
        }}

        /* Keep Material Symbols intact for sidebar collapse/expand & expander chevrons */
        [data-testid="stIconMaterial"],
        .material-symbols-rounded {{
            font-family: 'Material Symbols Rounded' !important;
        }}

        /* Chrome trimming — opaque sticky header so Deploy toolbar never bleeds over scrolled content */
        [data-testid="stHeader"] {{
            background-color: var(--ss-bg) !important;
            border-bottom: 1px solid var(--ss-border) !important;
        }}
        [data-testid="stHeaderActionElements"],
        .stMarkdown a.header-anchor {{
            display: none !important;
        }}
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stHeader"] button {{
            color: var(--ss-text-secondary) !important;
        }}
        #MainMenu, footer, [data-testid="stDecoration"] {{
            display: none !important;
        }}

        [data-testid="stMainBlockContainer"],
        .main .block-container {{
            padding-top: 3.45rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1480px !important;
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background-color: var(--ss-sidebar-bg) !important;
            border-right: 1px solid var(--ss-border) !important;
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 0.85rem !important;
            padding-left: 1.1rem !important;
            padding-right: 1.1rem !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label {{
            color: var(--ss-text-primary);
        }}
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: var(--ss-text-muted) !important;
            font-size: 0.75rem !important;
            line-height: 1.4;
        }}

        /* Tabular numerals enforcement */
        .ss-tabular,
        .ss-kpi-value,
        .ss-pill,
        .ss-telemetry-val,
        .ss-manifest-table td,
        .ss-pipe-step,
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"],
        [data-testid="stDataFrame"],
        [data-testid="stTable"],
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stSliderThumbValue"],
        [data-testid="stProgress"] p {{
            font-family: var(--ss-font-mono) !important;
            font-variant-numeric: tabular-nums !important;
        }}

        /* Tabs */
        [data-testid="stTabs"] [data-baseweb="tab-list"] {{
            gap: 1.55rem;
            border-bottom: 1px solid var(--ss-border) !important;
            background: transparent !important;
            padding-bottom: 0 !important;
            margin-bottom: 0.75rem;
        }}
        [data-testid="stTabs"] button[data-baseweb="tab"] {{
            background: transparent !important;
            border: none !important;
            color: var(--ss-text-muted) !important;
            font-family: var(--ss-font-sans) !important;
            font-size: 0.83rem !important;
            font-weight: 500 !important;
            letter-spacing: 0.01em;
            padding: 0.55rem 0.1rem 0.7rem 0.1rem !important;
            box-shadow: none !important;
        }}
        [data-testid="stTabs"] button[data-baseweb="tab"]:hover {{
            color: var(--ss-text-primary) !important;
        }}
        [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--ss-text-primary) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
            background-color: var(--ss-accent) !important;
            height: 2px !important;
        }}
        [data-testid="stTabs"] [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Expanders */
        [data-testid="stExpander"] {{
            background-color: var(--ss-card-bg) !important;
            border: 1px solid var(--ss-border) !important;
            border-radius: 6px !important;
            box-shadow: none !important;
            margin-bottom: 0.75rem;
        }}
        [data-testid="stExpander"] summary {{
            color: var(--ss-text-secondary) !important;
            font-size: 0.80rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stExpander"] summary:hover {{
            color: var(--ss-text-primary) !important;
        }}

        /* Buttons */
        .stButton > button {{
            background-color: var(--ss-card-bg) !important;
            color: var(--ss-text-primary) !important;
            border: 1px solid var(--ss-border-strong) !important;
            border-radius: 5px !important;
            font-family: var(--ss-font-sans) !important;
            font-size: 0.80rem !important;
            font-weight: 500 !important;
            padding: 0.36rem 0.75rem !important;
            width: 100%;
            box-shadow: none !important;
            transition: background-color 120ms ease, border-color 120ms ease;
        }}
        .stButton > button:hover {{
            background-color: var(--ss-hover-bg) !important;
            border-color: var(--ss-accent) !important;
            color: var(--ss-text-primary) !important;
        }}
        .stButton > button:focus:not(:active) {{
            border-color: var(--ss-accent) !important;
            box-shadow: none !important;
        }}

        /* Selectboxes & dropdown menus */
        div[data-baseweb="select"] > div {{
            background-color: var(--ss-card-bg) !important;
            color: var(--ss-text-primary) !important;
            border: 1px solid var(--ss-border-strong) !important;
            border-radius: 5px !important;
            box-shadow: none !important;
            font-size: 0.81rem !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div {{
            color: var(--ss-text-primary) !important;
        }}
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"] {{
            background-color: var(--ss-card-bg) !important;
            border: 1px solid var(--ss-border-strong) !important;
            box-shadow: none !important;
        }}
        ul[data-baseweb="menu"] li {{
            background-color: var(--ss-card-bg) !important;
            color: var(--ss-text-primary) !important;
            font-size: 0.81rem !important;
        }}
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {{
            background-color: var(--ss-hover-bg) !important;
        }}

        /* Widget labels, radios, sliders, progress */
        [data-testid="stWidgetLabel"] p {{
            color: var(--ss-text-secondary) !important;
            font-size: 0.77rem !important;
            font-weight: 500 !important;
            letter-spacing: 0.01em;
        }}
        [data-testid="stRadio"] label span,
        [data-testid="stRadio"] label p {{
            color: var(--ss-text-primary) !important;
            font-size: 0.80rem !important;
        }}
        [data-testid="stProgress"] > div > div {{
            background-color: var(--ss-elevated-bg) !important;
            border-radius: 3px !important;
        }}
        [data-testid="stProgress"] > div > div > div > div {{
            background-color: var(--ss-accent) !important;
        }}
        [data-testid="stProgress"] p {{
            color: var(--ss-text-secondary) !important;
            font-size: 0.73rem !important;
        }}

        /* Plotly & DataFrame containers — keep native Streamlit height/containment untouched to prevent ResizeObserver loops */
        [data-testid="stPlotlyChart"] {{
            padding: 0;
            box-sizing: border-box;
            border-radius: 6px;
            outline: 1px solid var(--ss-border);
            outline-offset: -1px;
            overflow: hidden;
        }}
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--ss-border) !important;
            border-radius: 6px !important;
            overflow: hidden;
        }}

        /* Native st.metric blocks */
        [data-testid="stMetric"] {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 12px 14px;
        }}
        [data-testid="stMetricLabel"] p {{
            text-transform: uppercase;
            letter-spacing: 0.06em;
            font-size: 0.68rem !important;
            font-weight: 600 !important;
            color: var(--ss-text-muted) !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--ss-text-primary) !important;
            font-size: 1.32rem !important;
            font-weight: 600 !important;
        }}

        /* Executive Command Header */
        .ss-cmd-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px 16px;
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 11px 16px;
            margin-bottom: 12px;
        }}
        .ss-cmd-left {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .ss-mark {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 26px;
            height: 26px;
            border-radius: 4px;
            background-color: var(--ss-elevated-bg);
            border: 1px solid var(--ss-border-strong);
            color: var(--ss-accent);
            font-family: var(--ss-font-mono);
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: -0.03em;
            flex-shrink: 0;
        }}
        .ss-wordmark {{
            font-size: 1.02rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: var(--ss-text-primary);
        }}
        .ss-divider-v {{
            width: 1px;
            height: 15px;
            background-color: var(--ss-border-strong);
        }}
        .ss-subtitle {{
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--ss-text-muted);
        }}
        .ss-status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 2px 8px;
            border-radius: 4px;
            font-family: var(--ss-font-mono);
            font-size: 0.69rem;
            font-weight: 500;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            border: 1px solid var(--ss-border);
            background-color: var(--ss-elevated-bg);
            color: var(--ss-text-secondary);
            white-space: nowrap;
        }}
        .ss-status-badge.active {{
            border-color: var(--ss-ok-border);
            background-color: var(--ss-ok-bg);
            color: var(--ss-ok);
        }}
        .ss-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background-color: currentColor;
            display: inline-block;
        }}
        .ss-cmd-right {{
            display: flex;
            align-items: center;
            gap: 7px;
            flex-wrap: wrap;
        }}
        .ss-pill {{
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 9px;
            border-radius: 4px;
            background-color: var(--ss-elevated-bg);
            border: 1px solid var(--ss-border);
            color: var(--ss-text-secondary);
            font-size: 0.73rem;
            font-weight: 500;
            white-space: nowrap;
        }}
        .ss-pill strong {{
            color: var(--ss-text-primary);
            font-weight: 600;
        }}

        /* Sidebar sections & single-line aligned telemetry */
        .ss-sb-section {{
            padding-top: 10px;
            margin-top: 10px;
            border-top: 1px solid var(--ss-border);
        }}
        .ss-sb-section.first {{
            padding-top: 2px;
            margin-top: 0;
            border-top: none;
        }}
        .ss-sb-heading {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ss-text-muted);
            margin: 0 0 8px 0;
        }}
        .ss-telemetry-card {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 5px;
            padding: 8px 10px;
            margin-top: 4px;
        }}
        .ss-telemetry-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 8px;
            padding: 4px 0;
            border-bottom: 1px solid var(--ss-border);
            font-size: 0.73rem;
        }}
        .ss-telemetry-row:last-child {{
            border-bottom: none;
        }}
        .ss-telemetry-key {{
            color: var(--ss-text-muted);
            white-space: nowrap;
        }}
        .ss-telemetry-val {{
            color: var(--ss-text-primary);
            font-weight: 500;
            font-size: 0.73rem;
            white-space: nowrap;
            text-align: right;
        }}

        /* Section headers with optional plain-English subtitle */
        .ss-sec-hdr {{
            margin: 14px 0 10px 0;
        }}
        .ss-sec-hdr-top {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 12px;
            padding-bottom: 6px;
            border-bottom: 1px solid var(--ss-border);
        }}
        .ss-sec-title {{
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--ss-text-primary);
            margin: 0;
        }}
        .ss-sec-meta {{
            font-family: var(--ss-font-mono);
            font-variant-numeric: tabular-nums;
            font-size: 0.72rem;
            color: var(--ss-text-muted);
        }}
        .ss-sec-sub {{
            margin: 6px 0 0 0;
            font-size: 0.80rem;
            line-height: 1.45;
            color: var(--ss-text-secondary);
        }}

        /* Flat 1px hairline KPI cards — shared CSS grid for strict equal height */
        .ss-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(var(--ss-kpi-cols, 4), minmax(0, 1fr));
            gap: 12px;
            align-items: stretch;
            margin-bottom: 12px;
        }}
        .ss-kpi {{
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 98px;
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 13px 16px;
            box-sizing: border-box;
            min-width: 0;
        }}
        .ss-kpi-label {{
            margin: 0;
            font-size: clamp(0.63rem, 0.72vw, 0.69rem);
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ss-text-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ss-kpi-value {{
            margin: 6px 0 5px 0;
            font-size: 1.56rem;
            font-weight: 600;
            line-height: 1.15;
            letter-spacing: -0.02em;
            color: var(--ss-text-primary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ss-kpi-sub {{
            display: block;
            font-size: 0.73rem;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .ss-tone-ok, .ss-tone-up {{ color: var(--ss-ok); }}
        .ss-tone-warn {{ color: var(--ss-warn); }}
        .ss-tone-alert, .ss-tone-down {{ color: var(--ss-alert); }}
        .ss-tone-muted {{ color: var(--ss-text-secondary); }}

        /* Semantic callout banner & plain-English callout card */
        .ss-banner {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 10px 14px;
            border-radius: 6px;
            border: 1px solid var(--ss-border);
            background-color: var(--ss-card-bg);
            font-size: 0.81rem;
            margin-bottom: 8px;
        }}
        .ss-banner.ok {{
            background-color: var(--ss-ok-bg);
            border-color: var(--ss-ok-border);
            color: var(--ss-ok);
        }}
        .ss-banner.warn {{
            background-color: var(--ss-warn-bg);
            border-color: var(--ss-warn-border);
            color: var(--ss-warn);
        }}
        .ss-banner.alert {{
            background-color: var(--ss-alert-bg);
            border-color: var(--ss-alert-border);
            color: var(--ss-alert);
        }}
        .ss-callout {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-left: 3px solid var(--ss-accent);
            border-radius: 6px;
            padding: 11px 14px;
            margin: 8px 0 12px 0;
        }}
        .ss-callout-title {{
            font-size: 0.77rem;
            font-weight: 600;
            color: var(--ss-text-primary);
            margin: 0 0 3px 0;
        }}
        .ss-callout-body {{
            font-size: 0.78rem;
            line-height: 1.48;
            color: var(--ss-text-secondary);
            margin: 0;
        }}

        /* Overview Hero, 4-Step Pipeline Strip & Tab Map */
        .ss-hero {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-left: 3px solid var(--ss-accent);
            border-radius: 6px;
            padding: 18px 20px 14px 20px;
            margin-bottom: 14px;
        }}
        .ss-hero-eyebrow {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--ss-accent);
            margin: 0 0 6px 0;
        }}
        .ss-hero-title {{
            font-size: 1.18rem;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: var(--ss-text-primary);
            margin: 0 0 8px 0;
            line-height: 1.3;
        }}
        .ss-hero-body {{
            font-size: 0.85rem;
            line-height: 1.55;
            color: var(--ss-text-secondary);
            margin: 0 0 11px 0;
            max-width: 980px;
        }}
        .ss-hero-note {{
            font-size: 0.75rem;
            line-height: 1.45;
            color: var(--ss-text-muted);
            padding-top: 9px;
            border-top: 1px solid var(--ss-border);
            margin: 0;
        }}
        .ss-pipe-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 12px;
            align-items: stretch;
            margin-bottom: 14px;
        }}
        .ss-pipe-card {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 13px 15px;
            display: flex;
            flex-direction: column;
            gap: 5px;
        }}
        .ss-pipe-step {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: var(--ss-accent);
        }}
        .ss-pipe-title {{
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--ss-text-primary);
            margin: 0;
        }}
        .ss-pipe-desc {{
            font-size: 0.77rem;
            line-height: 1.45;
            color: var(--ss-text-secondary);
            margin: 0;
        }}
        .ss-nav-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
            margin-bottom: 12px;
        }}
        .ss-nav-card {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 11px 14px;
        }}
        .ss-nav-name {{
            font-size: 0.80rem;
            font-weight: 600;
            color: var(--ss-text-primary);
            margin: 0 0 3px 0;
        }}
        .ss-nav-desc {{
            font-size: 0.77rem;
            line-height: 1.42;
            color: var(--ss-text-secondary);
            margin: 0;
        }}

        /* Empty state & manifest panels */
        .ss-prompt-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border-strong);
            border-left: 3px solid var(--ss-accent);
            border-radius: 6px;
            padding: 12px 16px;
            margin: 4px 0 12px 0;
        }}
        .ss-prompt-title {{
            font-size: 0.83rem;
            font-weight: 600;
            color: var(--ss-text-primary);
            margin-bottom: 2px;
        }}
        .ss-prompt-desc {{
            font-size: 0.78rem;
            color: var(--ss-text-secondary);
        }}
        .ss-panel {{
            background-color: var(--ss-card-bg);
            border: 1px solid var(--ss-border);
            border-radius: 6px;
            padding: 13px 15px;
            margin-bottom: 10px;
        }}
        .ss-panel-title {{
            font-size: 0.69rem;
            font-weight: 600;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: var(--ss-text-muted);
            padding-bottom: 8px;
            margin: 0 0 8px 0;
            border-bottom: 1px solid var(--ss-border);
        }}
        .ss-manifest-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.77rem;
        }}
        .ss-manifest-table th {{
            text-align: left;
            font-size: 0.67rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ss-text-muted);
            padding: 5px 6px;
            border-bottom: 1px solid var(--ss-border);
        }}
        .ss-manifest-table td {{
            padding: 6px 6px;
            border-bottom: 1px solid var(--ss-border);
            color: var(--ss-text-primary);
            font-size: 0.76rem;
        }}
        .ss-manifest-table tr:last-child td {{
            border-bottom: none;
        }}
        .ss-manifest-table td.desc {{
            font-family: var(--ss-font-sans) !important;
            color: var(--ss-text-secondary);
        }}

        {responsive_css}
        </style>""",
        unsafe_allow_html=True,
    )


def command_header(
    *,
    pos: int,
    total_rows: int,
    model_label: str,
    auprc: float,
    threshold: float,
    max_speedup: float | None = None,
) -> None:
    """Render the top Executive Command Bar using real loaded artifact metadata."""
    if pos <= 0:
        status_cls, status_txt = "", "STANDBY · READY"
    elif pos >= total_rows:
        status_cls, status_txt = "active", "REPLAY COMPLETE"
    else:
        status_cls, status_txt = "active", "STREAM ACTIVE"

    canonical_model = format_model_name(model_label)
    pills = [
        f"<strong>{html.escape(canonical_model)}</strong> &middot; {auprc:.3f} AUPRC",
    ]
    if max_speedup is not None:
        pills.append(f"<strong>C++17</strong> &middot; {max_speedup:.1f}&times;")
    pills.append(f"&tau; = <strong>{threshold:.4f}</strong>")
    pills.append(f"<strong>{total_rows:,}</strong> rows")
    pills_html = "".join(f'<span class="ss-pill">{p}</span>' for p in pills)

    st.markdown(
        f"""
        <div class="ss-cmd-bar">
            <div class="ss-cmd-left">
                <span class="ss-mark">SS</span>
                <span class="ss-wordmark">SentinelStream</span>
                <span class="ss-divider-v"></span>
                <span class="ss-subtitle">Pre-Authorization Risk Terminal</span>
                <span class="ss-status-badge {status_cls}">
                    <span class="ss-dot"></span>{status_txt}
                </span>
            </div>
            <div class="ss-cmd-right">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_section(title: str, *, first: bool = False) -> None:
    """Render a clean hairline-separated sidebar section header."""
    cls = "ss-sb-section first" if first else "ss-sb-section"
    st.markdown(
        f'<div class="{cls}"><p class="ss-sb-heading">{html.escape(title)}</p></div>',
        unsafe_allow_html=True,
    )


def sidebar_telemetry(rows: list[tuple[str, str]]) -> None:
    """Render compact single-line monospace key-value telemetry rows inside a 1px card."""
    body = "".join(
        f'<div class="ss-telemetry-row">'
        f'<span class="ss-telemetry-key">{html.escape(k)}</span>'
        f'<span class="ss-telemetry-val">{html.escape(v)}</span>'
        f"</div>"
        for k, v in rows
    )
    st.markdown(f'<div class="ss-telemetry-card">{body}</div>', unsafe_allow_html=True)


def section_header(title: str, meta: str | None = None, subtitle: str | None = None) -> None:
    """Render an institutional uppercase section header without Streamlit heading anchor icons."""
    meta_html = f'<span class="ss-sec-meta">{html.escape(meta)}</span>' if meta else ""
    sub_html = f'<p class="ss-sec-sub">{html.escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="ss-sec-hdr">'
        f'<div class="ss-sec-hdr-top">'
        f'<div class="ss-sec-title" role="heading" aria-level="3">{html.escape(title)}</div>'
        f"{meta_html}</div>"
        f"{sub_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def callout_box(title: str, body: str) -> None:
    """Render a high-contrast plain-English explanatory callout card."""
    st.markdown(
        f'<div class="ss-callout">'
        f'<p class="ss-callout-title">{html.escape(title)}</p>'
        f'<p class="ss-callout-body">{html.escape(body)}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def status_banner(label: str, detail: str, tone: str = "ok") -> None:
    """Render a flat 1px semantic banner ('ok' | 'warn' | 'alert')."""
    tone_cls = tone if tone in ("ok", "warn", "alert") else "ok"
    st.markdown(
        f'<div class="ss-banner {tone_cls}">'
        f"<strong>{html.escape(label)}</strong>"
        f'<span class="ss-tabular">{html.escape(detail)}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def kpi_cards(items: list[tuple[str, str, str, str]]) -> None:
    """Render strictly equal-height flat 1px hairline KPI cards in a shared CSS grid."""
    if not items:
        return
    cards_html = []
    for label, value, sub_caption, tone in items:
        tone_key = tone if tone in ("ok", "warn", "alert", "muted", "up", "down") else "muted"
        cards_html.append(
            f'<div class="ss-kpi">'
            f'<p class="ss-kpi-label" title="{html.escape(str(label))}">{html.escape(str(label))}</p>'
            f'<div class="ss-kpi-value" title="{html.escape(str(value))}">{html.escape(str(value))}</div>'
            f'<span class="ss-kpi-sub ss-tone-{tone_key}" title="{html.escape(str(sub_caption))}">'
            f"{html.escape(str(sub_caption))}</span>"
            f"</div>"
        )
    st.markdown(
        f'<div class="ss-kpi-grid" style="--ss-kpi-cols: {len(items)};">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def overview_hero(dataset_rows: int) -> None:
    """Render the plain-English Indian digital banking overview hero."""
    st.markdown(
        f"""
        <div class="ss-hero">
            <p class="ss-hero-eyebrow">Real-Time Pre-Authorization Fraud Screening</p>
            <h2 class="ss-hero-title">
                Intercept fraudulent transfers in milliseconds — before money leaves the sender's account.
            </h2>
            <p class="ss-hero-body">
                On instant Indian payment rails such as UPI, IMPS, and NEFT, stolen funds moved into a mule account can be layered out within minutes.
                SentinelStream evaluates every transfer at authorization time—before settlement—using only clues known the moment a customer taps Pay:
                transfer amount, payment channel, pre-transfer account balances, and causal sender/recipient velocity computed in compiled C++17.
            </p>
            <p class="ss-hero-note">
                <strong>Benchmark Transparency:</strong> Evaluated on the public {dataset_rows:,}-transaction PaySim mobile-money dataset
                with strict chronological train/validation/test splits as a reproducible research proxy for high-throughput instant payment rails.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def overview_pipeline_strip(threshold: float) -> None:
    """Render the 4-step visual pre-authorization pipeline strip."""
    steps = [
        (
            "Step 01 · Initiation",
            "Payment Initiated",
            "A customer starts an instant transfer; only pre-settlement request fields and pre-transfer balances are visible.",
        ),
        (
            "Step 02 · Feature Engine",
            "C++17 Instant Risk Clues",
            "OpenMP extracts 12 causal pre-authorization signals—account velocity, rolling averages, amount z-score, and recipient recency.",
        ),
        (
            "Step 03 · Scoring",
            "LightGBM Risk Score",
            f"Calibrated trees score fraud probability in sub-millisecond batches and enforce the validation-tuned τ = {threshold:.4f} block cutoff.",
        ),
        (
            "Step 04 · Governance",
            "Explain & Watch for Drift",
            "TreeSHAP records per-payment reasons for analysts while PSI/KS monitors flag festive spending surges or new scam patterns.",
        ),
    ]
    cards = "".join(
        f'<div class="ss-pipe-card">'
        f'<span class="ss-pipe-step">{html.escape(step_tag)}</span>'
        f'<p class="ss-pipe-title">{html.escape(title)}</p>'
        f'<p class="ss-pipe-desc">{html.escape(desc)}</p>'
        f"</div>"
        for step_tag, title, desc in steps
    )
    st.markdown(f'<div class="ss-pipe-grid">{cards}</div>', unsafe_allow_html=True)


def overview_tab_map() -> None:
    """Render a 4-card guided map of the operational workspace tabs."""
    tabs = [
        (
            "Live Stream",
            "Step through 99,325 chronological payments batch-by-batch to watch real-time fraud blocks, precision, and hourly throughput.",
        ),
        (
            "Model Comparison",
            "Compare LightGBM against Random Forest, Logistic Regression, and Isolation Forest on 9.19L held-out test payments plus C++17 speedups.",
        ),
        (
            "Explainability",
            "Inspect top global risk drivers and per-payment TreeSHAP log-odds waterfalls explaining why any individual transfer was approved or blocked.",
        ),
        (
            "Drift Monitor",
            "Audit train-vs-future distribution shifts (PSI & KS) and simulate sudden festive traffic surges or emerging scam waves.",
        ),
    ]
    cards = "".join(
        f'<div class="ss-nav-card">'
        f'<p class="ss-nav-name">{html.escape(name)}</p>'
        f'<p class="ss-nav-desc">{html.escape(desc)}</p>'
        f"</div>"
        for name, desc in tabs
    )
    st.markdown(f'<div class="ss-nav-grid">{cards}</div>', unsafe_allow_html=True)


def overview_glossary(threshold: float) -> None:
    """Render a collapsible plain-English risk & ML glossary."""
    terms = [
        (
            "Pre-Authorization",
            "Screening a transfer in the brief authorization window before money moves—never peeking at post-transfer balances or future activity.",
        ),
        (
            "AUPRC",
            "Area Under the Precision-Recall Curve. Measures how cleanly a model ranks rare frauds (0.13%) above legitimate payments without being fooled by 99.87% normal traffic.",
        ),
        (
            f"Decision Threshold (τ = {threshold:.4f})",
            "The minimum risk score needed to block a transfer automatically—set high on validation data so genuine customers rarely face false declines.",
        ),
        (
            "SHAP / Log-Odds",
            "Breaks a payment's risk score into feature-by-feature contributions. Positive bars (crimson) push toward a fraud block; negative bars (emerald) support approval.",
        ),
        (
            "PSI / Data Drift",
            "Population Stability Index measures how much live payment patterns have shifted from training history (< 0.10 stable, 0.10–0.25 watch, >= 0.25 alert).",
        ),
    ]
    rows_html = "".join(
        f"<tr><td style='width:28%;font-weight:600'>{html.escape(term)}</td>"
        f"<td class='desc'>{html.escape(defn)}</td></tr>"
        for term, defn in terms
    )
    with st.expander("Plain-English Risk & ML Glossary", expanded=False):
        st.markdown(
            f'<table class="ss-manifest-table"><tbody>{rows_html}</tbody></table>',
            unsafe_allow_html=True,
        )


def stream_empty_state(
    df: pd.DataFrame,
    threshold: float,
    stream_info: dict | None,
    per_tick: int,
) -> None:
    """Render a clean, unclutttered Step 0 readiness view with technical schema tucked in an expander."""
    n_rows = len(df)
    n_fraud = int(stream_info["fraud_count"]) if stream_info else int(df["isFraud"].sum())
    step_min = int(stream_info["step_min"]) if stream_info else int(df["step"].min())
    step_max = int(stream_info["step_max"]) if stream_info else int(df["step"].max())
    n_flagged_total = int((df["score"] >= threshold).sum())
    validator_tag = "Verified by StreamSimulator (chronological + leak-free)" if stream_info else "Parquet fallback loader"

    st.markdown(
        f"""
        <div class="ss-prompt-bar">
            <div>
                <div class="ss-prompt-title">Replay Cursor Ready at Step 0</div>
                <div class="ss-prompt-desc">
                    Click <strong>Step (+{per_tick:,} txns)</strong> above—or use the sidebar replay controls—to start screening queued payments in chronological order.
                </div>
            </div>
            <span class="ss-pill">READY &middot; <strong>0 / {n_rows:,}</strong> SCREENED</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    type_counts = df["type"].value_counts()
    channel_summary = " · ".join(f"{k} {v:,}" for k, v in type_counts.head(3).items())
    manifest_rows = [
        ("Stream Integrity Check", validator_tag),
        ("Queued Payment Volume", f"{n_rows:,} transactions"),
        ("Time Window Covered", f"Hours {step_min:,}–{step_max:,} ({step_max - step_min + 1:,} hours)"),
        ("Known Frauds in Sample", f"{n_fraud:,} transfers ({n_fraud / max(n_rows, 1):.2%})"),
        ("Blocking Cutoff (val-tuned)", f"τ = {threshold:.4f} ({n_flagged_total:,} alerts across full buffer)"),
        ("Dominant Payment Channels", channel_summary),
    ]
    manifest_html = "".join(
        f"<tr><td class='desc'>{html.escape(k)}</td><td style='text-align:right'>{html.escape(v)}</td></tr>"
        for k, v in manifest_rows
    )
    st.markdown(
        f'<div class="ss-panel">'
        f'<p class="ss-panel-title">Queued Replay Buffer Summary</p>'
        f'<table class="ss-manifest-table"><tbody>{manifest_html}</tbody></table>'
        f"</div>",
        unsafe_allow_html=True,
    )

    feat_rows = []
    for name in FEATURES:
        dtype_str = str(df[name].dtype)
        med = float(df[name].median())
        desc = FEATURE_DESCRIPTIONS.get(name, "")
        feat_rows.append(
            f"<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td>{html.escape(dtype_str)}</td>"
            f"<td style='text-align:right'>{med:,.2f}</td>"
            f"<td class='desc'>{html.escape(desc)}</td>"
            f"</tr>"
        )
    with st.expander("Inspect 12 Pre-Authorization Signals (Technical Schema)", expanded=False):
        st.markdown(
            f'<table class="ss-manifest-table">'
            f"<thead><tr><th>Feature</th><th>Dtype</th><th style='text-align:right'>Sample Median</th><th>Plain-English Meaning</th></tr></thead>"
            f"<tbody>{''.join(feat_rows)}</tbody>"
            f"</table>",
            unsafe_allow_html=True,
        )


def style_plotly(
    fig: go.Figure,
    theme: Theme | str | None = None,
    *,
    height: int | None = 340,
    hovermode: str | None = None,
) -> go.Figure:
    """Apply active theme tokens and lock static figure height so charts never drift vertically."""
    t = _resolve_theme(theme)
    fixed_height = int(height if height is not None else (fig.layout.height or 340))
    layout_updates: dict = dict(
        template=t.plotly_template,
        autosize=False,
        height=fixed_height,
        paper_bgcolor=t.card_bg,
        plot_bgcolor=t.card_bg,
        colorway=list(t.colorway),
        font=dict(family=FONT_SANS, color=t.text_primary, size=12),
        title=dict(
            font=dict(family=FONT_SANS, size=13, color=t.text_primary),
            x=0.02,
            xanchor="left",
        ),
        margin=dict(l=26, r=28, t=50, b=50),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(family=FONT_SANS, size=11, color=t.text_secondary),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor=t.hover_card_bg,
            bordercolor=t.hover_card_border,
            font=dict(family=FONT_MONO, size=11, color=t.text_primary),
        ),
    )
    if hovermode is not None:
        layout_updates["hovermode"] = hovermode

    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        automargin=True,
        gridcolor=t.grid_color,
        gridwidth=1,
        linecolor=t.axis_line,
        linewidth=1,
        zerolinecolor=t.axis_line,
        tickfont=dict(family=FONT_MONO, size=11, color=t.text_secondary),
        title_font=dict(family=FONT_SANS, size=11, color=t.text_muted),
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor=t.grid_color,
        gridwidth=1,
        linecolor=t.axis_line,
        linewidth=1,
        zerolinecolor=t.axis_line,
        tickfont=dict(family=FONT_MONO, size=11, color=t.text_secondary),
        title_font=dict(family=FONT_SANS, size=11, color=t.text_muted),
    )
    return fig


def volume_line(
    steps,
    counts,
    title: str = "Transaction Throughput per Hourly Step",
    theme: Theme | str | None = None,
) -> go.Figure:
    """Render hourly throughput as integer-stepped bars so single-hour replay is immediately visible."""
    t = _resolve_theme(theme)
    hour_labels = [f"Hr {int(s)}" for s in steps]
    vals = [int(c) for c in counts]
    max_v = max(vals, default=0)
    y_top = max(10, int(np.ceil(max_v * 1.20)))
    bar_width = 0.36 if len(hour_labels) == 1 else (0.52 if len(hour_labels) <= 4 else None)
    fig = go.Figure(
        go.Bar(
            x=hour_labels,
            y=vals,
            width=bar_width,
            name="Transactions",
            marker=dict(color=t.accent_soft, line=dict(color=t.accent, width=1.4)),
            text=[f"{v:,}" for v in vals] if len(vals) <= 12 else None,
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=t.text_primary),
            cliponaxis=False,
            hovertemplate="%{x}<br>Payments: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Chronological hour step",
        yaxis_title="Transactions",
    )
    style_plotly(fig, t, height=325, hovermode="x unified")
    fig.update_layout(margin=dict(l=28, r=28, t=52, b=54))
    fig.update_xaxes(type="category")
    fig.update_yaxes(rangemode="tozero", range=[0, y_top])
    return fig


def alert_bars(
    steps,
    counts,
    title: str = "Blocked Fraud Alerts per Hourly Step",
    theme: Theme | str | None = None,
) -> go.Figure:
    """Render hourly blocked fraud alerts with non-negative integer y-axis and categorical hour labels."""
    t = _resolve_theme(theme)
    hour_labels = [f"Hr {int(s)}" for s in steps]
    vals = [max(0, int(c)) for c in counts]
    max_alerts = max(vals, default=0)
    y_top = max(2, max_alerts + max(1, int(np.ceil(max_alerts * 0.22))))
    bar_width = 0.36 if len(hour_labels) == 1 else (0.52 if len(hour_labels) <= 4 else None)
    fig = go.Figure(
        go.Bar(
            x=hour_labels,
            y=vals,
            width=bar_width,
            name="Blocked alerts",
            marker=dict(color=t.alert_bg, line=dict(color=t.alert, width=1.4)),
            text=[f"{v:,}" for v in vals] if len(vals) <= 12 else None,
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=t.text_primary),
            cliponaxis=False,
            hovertemplate="%{x}<br>Blocked alerts: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Chronological hour step",
        yaxis_title="Blocked alerts",
    )
    style_plotly(fig, t, height=325, hovermode="x unified")
    fig.update_layout(margin=dict(l=28, r=28, t=52, b=54))
    fig.update_xaxes(type="category")
    y_kwargs: dict = dict(rangemode="tozero", range=[0, y_top])
    if y_top <= 10:
        y_kwargs["dtick"] = 1
    fig.update_yaxes(**y_kwargs)
    return fig


def alerts_table(df: pd.DataFrame) -> None:
    """Render the live flagged transaction queue."""
    st.dataframe(
        df,
        **STRETCH,
        hide_index=True,
        column_config={
            "id": st.column_config.TextColumn("Transaction ID"),
            "step": st.column_config.NumberColumn("Hour Step", format="%d"),
            "type": st.column_config.TextColumn("Channel"),
            "amount": st.column_config.NumberColumn("Amount", format="%,.2f"),
            "score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=1, format="%.4f"),
            "status": st.column_config.TextColumn("Pre-Auth Action"),
            "actual": st.column_config.TextColumn("Audit Outcome"),
        },
    )


def pr_curve(
    precision,
    recall,
    auprc: float,
    title: str = "Precision-Recall Curve (4-Hr Demo Slice)",
    theme: Theme | str | None = None,
) -> go.Figure:
    t = _resolve_theme(theme)
    fig = go.Figure(
        go.Scatter(
            x=recall,
            y=precision,
            name="LightGBM",
            mode="lines",
            line=dict(color=t.accent, width=2.2),
            fill="tozeroy",
            fillcolor=t.accent_soft,
            hovertemplate="Recall: %{x:.3f}<br>Precision: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{title}  ·  AUPRC {auprc:.3f}",
        xaxis_title="Recall (share of frauds caught)",
        yaxis_title="Precision (share of blocks that are real fraud)",
        yaxis_range=[0, 1.04],
        xaxis_range=[0, 1.0],
    )
    style_plotly(fig, t, height=360, hovermode="x unified")
    fig.update_layout(margin=dict(l=28, r=28, t=52, b=60))
    return fig


def metric_bars(
    models,
    metric: str = "auprc",
    split: str = "test",
    theme: Theme | str | None = None,
) -> go.Figure:
    t = _resolve_theme(theme)
    names = [format_model_name(m["name"]) for m in models]
    vals = [float(m[split][metric]) for m in models]
    fills = [t.accent if m["role"] == "primary" else t.neutral_bar for m in models]
    borders = [t.accent if m["role"] == "primary" else t.border_strong for m in models]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker=dict(color=fills, line=dict(color=borders, width=1)),
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=t.text_primary),
            cliponaxis=False,
            hovertemplate="%{x}<br>" + metric.upper() + ": %{y:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"{metric.upper()} Comparison (Full Held-Out {split.title()} Split)",
        yaxis_range=[0, 1.18],
    )
    style_plotly(fig, t, height=360, hovermode="x unified")
    fig.update_layout(margin=dict(l=28, r=28, t=52, b=66))
    fig.update_xaxes(automargin=True)
    return fig


def confusion_heatmap(
    cm: dict,
    title: str,
    theme: Theme | str | None = None,
) -> go.Figure:
    """Render a spacious, unclipped 2x2 confusion matrix with canonical model naming."""
    t = _resolve_theme(theme)
    raw = [[int(cm["tn"]), int(cm["fp"])], [int(cm["fn"]), int(cm["tp"])]]
    z_log = np.log1p(raw).tolist()
    label = format_model_name(title)
    quadrant_notes = [
        ["Legit Cleared (TN)", "False Alarms (FP)"],
        ["Missed Frauds (FN)", "Frauds Blocked (TP)"],
    ]
    text_grid = [
        [f"{raw[r][c]:,}<br><span style='font-size:10px'>{quadrant_notes[r][c]}</span>" for c in range(2)]
        for r in range(2)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z_log,
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            customdata=raw,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(family=FONT_MONO, size=12, color=t.text_primary),
            colorscale=[[0.0, t.heatmap_low], [1.0, t.heatmap_high]],
            showscale=False,
            xgap=3,
            ygap=3,
            hovertemplate="%{y} → %{x}<br>Transactions: %{customdata:,}<extra></extra>",
        )
    )
    fig.update_layout(title=label, yaxis_autorange="reversed")
    style_plotly(fig, t, height=310)
    fig.update_layout(margin=dict(l=32, r=36, t=52, b=58))
    fig.update_xaxes(showgrid=False, automargin=True)
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


def speedup_bars(
    labels,
    speedups,
    theme: Theme | str | None = None,
) -> go.Figure:
    t = _resolve_theme(theme)
    vals = [float(s) for s in speedups]
    peak = max(vals) if vals else 1.0
    colors = [
        t.neutral_bar if i == 0 else (t.accent if s == peak else t.accent_secondary)
        for i, s in enumerate(vals)
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=vals,
            marker=dict(color=colors, line=dict(color=t.border_strong, width=1)),
            text=[f"{s:.1f}×" for s in vals],
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=t.text_primary),
            cliponaxis=False,
            hovertemplate="%{x}<br>Speedup: %{y:.2f}× vs Python<extra></extra>",
        )
    )
    fig.update_layout(
        title="C++17 OpenMP Feature Extraction Speedup vs Pure Python",
        yaxis_title="Speedup factor (×)",
        yaxis_range=[0, peak * 1.22],
    )
    style_plotly(fig, t, height=340, hovermode="x unified")
    fig.update_layout(margin=dict(l=28, r=28, t=52, b=58))
    return fig


def shap_global_bar(
    features,
    theme: Theme | str | None = None,
) -> go.Figure:
    t = _resolve_theme(theme)
    ordered = sorted(features, key=lambda r: r["mean_abs_shap"])
    vals = [float(r["mean_abs_shap"]) for r in ordered]
    names = [r["name"] for r in ordered]
    max_v = max(vals) if vals else 1.0
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(color=t.accent, line=dict(color=t.accent, width=0.5)),
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
            textfont=dict(family=FONT_MONO, size=11, color=t.text_secondary),
            cliponaxis=False,
            hovertemplate="%{y}<br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Global Risk Drivers Across Payments (Mean |SHAP| Log-Odds Impact)",
        xaxis_title="Average magnitude of impact on risk score (mean |SHAP|)",
        xaxis_range=[0, max_v * 1.18],
    )
    style_plotly(fig, t, height=460)
    fig.update_layout(margin=dict(l=32, r=46, t=52, b=56))
    fig.update_xaxes(automargin=True, title_standoff=12)
    fig.update_yaxes(automargin=True)
    return fig


def shap_waterfall(
    contribs: dict,
    base: float,
    top_k: int = 6,
    theme: Theme | str | None = None,
) -> go.Figure:
    """Signed TreeSHAP waterfall with neutral slate/stone anchors and unclipped right labels."""
    t = _resolve_theme(theme)
    items = sorted(contribs.items(), key=lambda kv: -abs(kv[1]))
    top, rest = items[:top_k], float(sum(v for _, v in items[top_k:]))

    names = ["Base value"]
    bases = [0.0]
    spans = [float(base)]
    colors = [t.anchor_bar]
    borders = [t.anchor_border]
    hover_rows = [f"Starting baseline: {float(base):+.4f} log-odds"]

    running = float(base)
    step_items = list(top) + ([("Other features", rest)] if abs(rest) > 1e-9 else [])
    connector_x: list[str | None] = []
    connector_y: list[float | None] = []

    prev_name = "Base value"
    for feat_name, delta_raw in step_items:
        delta = float(delta_raw)
        connector_x.extend([prev_name, feat_name, None])
        connector_y.extend([running, running, None])
        names.append(feat_name)
        bases.append(running)
        spans.append(delta)
        is_fraud_push = delta >= 0.0
        colors.append(t.alert if is_fraud_push else t.ok)
        borders.append(t.alert if is_fraud_push else t.ok)
        running += delta
        direction = "pushes toward FRAUD block" if is_fraud_push else "pushes toward LEGIT approval"
        hover_rows.append(
            f"Log-odds Δ: {delta:+.4f} ({direction})<br>Cumulative log-odds: {running:+.4f}"
        )
        prev_name = feat_name

    connector_x.extend([prev_name, "Final log-odds", None])
    connector_y.extend([running, running, None])
    names.append("Final log-odds")
    bases.append(0.0)
    spans.append(running)
    colors.append(t.anchor_bar)
    borders.append(t.anchor_border)
    hover_rows.append(f"Final combined log-odds: {running:+.4f}")

    fig = go.Figure()
    if connector_x:
        fig.add_trace(
            go.Scatter(
                x=connector_x,
                y=connector_y,
                mode="lines",
                line=dict(color=t.border_strong, width=1, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Bar(
            x=names,
            base=bases,
            y=spans,
            marker=dict(color=colors, line=dict(color=borders, width=1.1)),
            customdata=hover_rows,
            text=[f"{s:+.2f}" for s in spans],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(family=FONT_MONO, size=10),
            hovertemplate="<b>%{x}</b><br>%{customdata}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="Payment Score Breakdown (Stone = Baseline/Final · Crimson = Fraud Push · Emerald = Legit Push)",
        yaxis_title="Log-odds score",
    )
    style_plotly(fig, t, height=435)
    fig.update_layout(margin=dict(l=30, r=48, t=52, b=76))
    fig.update_xaxes(tickangle=-16, automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def _psi_axis_max(psi_value: float) -> float:
    """Expand PSI gauge ceiling cleanly when severe drift exceeds 1.0 so gauges never clip."""
    v = max(float(psi_value), 0.0)
    if v <= 0.90:
        return 1.0
    padded = v * 1.15
    for cap in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 50.0):
        if padded <= cap:
            return cap
    return float(np.ceil(padded / 10.0) * 10.0)


def psi_gauge(
    psi_value: float,
    title: str = "PSI",
    theme: Theme | str | None = None,
) -> go.Figure:
    """Render a strictly centered, unclipped Population Stability Index gauge."""
    t = _resolve_theme(theme)
    val = max(float(psi_value), 0.0)
    axis_max = _psi_axis_max(val)
    bar_color = t.ok if val < 0.10 else (t.warn if val < 0.25 else t.alert)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=val,
            domain=dict(x=[0.08, 0.92], y=[0.08, 0.86]),
            number=dict(
                valueformat=".3f",
                font=dict(family=FONT_MONO, size=24, color=t.text_primary),
            ),
            gauge=dict(
                shape="angular",
                bgcolor=t.elevated_bg,
                borderwidth=1,
                bordercolor=t.border,
                axis=dict(
                    range=[0, axis_max],
                    tickwidth=1,
                    tickcolor=t.axis_line,
                    tickfont=dict(family=FONT_MONO, size=10, color=t.text_muted),
                ),
                bar=dict(color=bar_color, thickness=0.34),
                steps=[
                    dict(range=[0, 0.10], color=t.gauge_ok_bg),
                    dict(range=[0.10, 0.25], color=t.gauge_warn_bg),
                    dict(range=[0.25, axis_max], color=t.gauge_alert_bg),
                ],
                threshold=dict(
                    line=dict(color=t.alert, width=2),
                    thickness=0.80,
                    value=0.25,
                ),
            ),
        )
    )
    fig.update_layout(title=title)
    style_plotly(fig, t, height=265)
    fig.update_layout(margin=dict(l=26, r=30, t=50, b=22))
    return fig


def drift_status(psi_value: float) -> str:
    return "Stable" if psi_value < 0.10 else ("Warning" if psi_value < 0.25 else "Drift Alert")


def drift_table(features) -> None:
    """Render all 12 feature PSI & KS drift signals cleanly without inner row cutoff."""
    if not features:
        st.caption("No drift metrics available.")
        return
    df = pd.DataFrame(features)[["name", "psi", "ks_stat", "ks_pvalue", "status"]].copy()
    df["ks_pvalue"] = df["ks_pvalue"].map(format_ks_pvalue)
    df["status"] = df["status"].str.upper()
    st.dataframe(
        df,
        **STRETCH,
        hide_index=True,
        height=458,
        column_config={
            "name": st.column_config.TextColumn("Feature Signal"),
            "psi": st.column_config.NumberColumn("PSI Shift", format="%.4f"),
            "ks_stat": st.column_config.NumberColumn("KS Distance", format="%.4f"),
            "ks_pvalue": st.column_config.TextColumn("KS p-value"),
            "status": st.column_config.TextColumn("Regime"),
        },
    )


def psi(ref, cur, bins: int = 10) -> float:
    """PSI with quantile bins fitted on the reference (+-inf edges, eps 1e-6)."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-6, None)
    c = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))
