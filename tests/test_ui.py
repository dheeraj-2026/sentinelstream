"""CI-safe Streamlit AppTest smoke & interaction tests for app/dashboard.py.

Verifies the 5-tab Command Center boots cleanly from tracked artifacts alone
(zero reliance on git-ignored data/paysim.csv or data/{train,val,test}.parquet)
and handles sidebar + inline stream stepping, 4-theme switching, visual audit
formatting, and drift injection with zero exceptions.
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
DASHBOARD_PATH = APP_DIR / "dashboard.py"
EXPECTED_TABS = [
    "Overview",
    "Live Stream",
    "Model Comparison",
    "Explainability",
    "Drift Monitor",
]
EXPECTED_THEMES = ["Warm Ledger", "Obsidian Ops", "Paper Slate", "Quant Terminal"]


def test_dashboard_boots_cleanly_with_five_tabs():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()

    assert at.exception == []
    assert at.error == []
    assert [t.label for t in at.tabs] == EXPECTED_TABS


def test_dashboard_sidebar_and_inline_stepping_and_drift_injection():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()
    assert at.exception == []

    # Step forward via sidebar "Step" button.
    sb_step = next(b for b in at.sidebar.button if b.label == "Step")
    sb_step.click().run()
    assert at.exception == []
    assert at.error == []
    assert at.session_state["pos"] == 200

    # Step forward via inline Live Stream button (mobile-friendly control).
    inline_step = at.button(key="inline_step")
    inline_step.click().run()
    assert at.exception == []
    assert at.error == []
    assert at.session_state["pos"] == 400

    # Reset via inline Live Stream reset button, then advance once more.
    inline_reset = at.button(key="inline_reset")
    inline_reset.click().run()
    assert at.exception == []
    assert at.session_state["pos"] == 0

    sb_step = next(b for b in at.sidebar.button if b.label == "Step")
    sb_step.click().run()
    assert at.session_state["pos"] == 200

    # Inject severe drift via the Drift Monitor slider and verify zero exceptions.
    drift_slider = next(s for s in at.slider if "Inject drift" in s.label)
    drift_slider.set_value(0.75).run()
    assert at.exception == []
    assert at.error == []


def test_dashboard_switches_across_all_four_themes():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()
    assert at.exception == []
    assert at.error == []
    assert at.session_state["workspace_theme"] == "Warm Ledger"

    # Advance one step first so live-stream Plotly charts are active while switching themes.
    step_btn = next(b for b in at.sidebar.button if b.label == "Step")
    step_btn.click().run()
    assert at.exception == []
    assert at.error == []

    for theme_name in ("Obsidian Ops", "Paper Slate", "Quant Terminal", "Warm Ledger"):
        theme_select = next(s for s in at.sidebar.selectbox if s.label == "Theme")
        assert list(theme_select.options) == EXPECTED_THEMES
        theme_select.select(theme_name).run()
        assert at.exception == []
        assert at.error == []
        assert at.session_state["workspace_theme"] == theme_name


def test_visual_audit_formatting_and_waterfall_anchors():
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import components as C
    from themes import THEMES

    assert C.format_model_name("lightgbm") == "LightGBM"
    assert C.format_model_name("Lightgbm") == "LightGBM"
    assert C.format_feature_value("type_code", 4) == "TRANSFER (4)"
    assert C.format_feature_value("is_merchant_dest", 0) == "Personal (0)"
    assert C.format_feature_value("is_merchant_dest", 1) == "Merchant (1)"
    assert C.format_feature_value("time_since_last_dest_tx", -1) == "First-time recipient (-1)"
    assert C.format_ks_pvalue(0.0) == "< 0.001"
    assert C.format_ks_pvalue(0.4991) == "0.499"

    for theme in THEMES.values():
        wf = C.shap_waterfall({"amount": 1.4, "is_merchant_dest": -0.8}, base=-5.2, theme=theme)
        bar_trace = next(tr for tr in wf.data if tr.type == "bar")
        colors = list(bar_trace.marker.color)
        assert colors[0] == theme.anchor_bar
        assert colors[-1] == theme.anchor_bar
        assert colors[0] not in (theme.alert, theme.ok)
        assert wf.layout.margin.b >= 60

    vol_fig = C.volume_line([379], [200])
    assert vol_fig.data[0].type == "bar"
    assert list(vol_fig.data[0].x) == ["Hr 379"]
    assert vol_fig.layout.yaxis.range[0] == 0
    assert vol_fig.layout.autosize is False
    assert isinstance(vol_fig.layout.height, int)

    alr_fig = C.alert_bars([379], [0])
    assert alr_fig.data[0].type == "bar"
    assert list(alr_fig.data[0].x) == ["Hr 379"]
    assert alr_fig.layout.yaxis.range[0] == 0
    assert alr_fig.layout.yaxis.range[1] >= 1
    assert alr_fig.layout.autosize is False

    cm_fig = C.confusion_heatmap({"tn": 900, "fp": 10, "fn": 5, "tp": 25}, "lightgbm")
    assert cm_fig.layout.autosize is False
    assert cm_fig.layout.height == 310

    sg_fig = C.shap_global_bar([{"name": f"f{i}", "mean_abs_shap": 0.1 * i} for i in range(12)])
    assert sg_fig.layout.autosize is False
    assert sg_fig.layout.height == 460

    # Ensure zero height: auto or contain: none rules remain on stPlotlyChart in CSS
    for css_src in (
        (APP_DIR / "themes.py").read_text(encoding="utf-8"),
        (APP_DIR / "components.py").read_text(encoding="utf-8"),
    ):
        assert "contain: none" not in css_src
        assert "height: auto !important" not in css_src


def test_psi_gauge_expands_dynamically_beyond_one_and_cwd_safe_boot(monkeypatch, tmp_path):
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import components as C
    from themes import PAPER_SLATE

    baseline_fig = C.psi_gauge(0.18, "Moderate PSI", theme=PAPER_SLATE)
    assert tuple(baseline_fig.data[0].gauge.axis.range) == (0, 1.0)
    assert tuple(baseline_fig.data[0].domain.x) == (0.08, 0.92)

    severe_fig = C.psi_gauge(9.78, "Severe PSI", theme=PAPER_SLATE)
    upper_bound = severe_fig.data[0].gauge.axis.range[1]
    assert upper_bound > 9.78

    # Verify CWD-safe AppTest launch from outside the repository root.
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()
    assert at.exception == []
    assert at.error == []


def test_dashboard_has_no_reliance_on_gitignored_datasets():
    src = DASHBOARD_PATH.read_text(encoding="utf-8")
    for ignored in ("paysim.csv", "train.parquet", "val.parquet", "test.parquet"):
        assert ignored not in src, f"Dashboard must not depend on git-ignored {ignored}"
