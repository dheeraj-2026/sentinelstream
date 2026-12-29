"""CI-safe Streamlit AppTest smoke & interaction tests for app/dashboard.py.

Verifies the 4-tab Command Center boots cleanly from tracked artifacts alone
(zero reliance on git-ignored data/paysim.csv or data/{train,val,test}.parquet)
and handles interactive stream stepping and drift injection with zero exceptions.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = REPO_ROOT / "app" / "dashboard.py"
EXPECTED_TABS = ["Live Stream", "Model Comparison", "Explainability", "Drift Monitor"]


def test_dashboard_boots_cleanly_with_four_tabs():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()

    assert at.exception == []
    assert at.error == []
    assert [t.label for t in at.tabs] == EXPECTED_TABS


def test_dashboard_interactive_step_and_drift_injection():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=60)
    at.run()
    assert at.exception == []

    # Step the live stream forward using the sidebar "Step" button.
    step_btn = next(b for b in at.sidebar.button if b.label == "Step")
    step_btn.click().run()
    assert at.exception == []
    assert at.error == []
    assert at.session_state["pos"] > 0

    # Inject severe drift via the Tab 4 slider and verify zero exceptions.
    drift_slider = next(s for s in at.slider if "Inject drift" in s.label)
    drift_slider.set_value(0.75).run()
    assert at.exception == []


def test_dashboard_has_no_reliance_on_gitignored_datasets():
    src = DASHBOARD_PATH.read_text(encoding="utf-8")
    for ignored in ("paysim.csv", "train.parquet", "val.parquet", "test.parquet"):
        assert ignored not in src, f"Dashboard must not depend on git-ignored {ignored}"
