from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from jsonschema import Draft202012Validator, FormatChecker

from xai_drift.drift_monitor import (
    FEATURE_COLUMNS,
    ROOT,
    compute_feature_drift,
    evaluate_split_drift,
    generate_drift_report,
    inject_drift,
)

DRIFT_REPORT_SCHEMA: dict = {
    "$schema": "https://json-schema.org",
    "type": "object",
    "required": ["schema_version", "generated_at", "reference", "thresholds", "comparisons"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": "1.0.0"},
        "generated_at": {"type": "string", "format": "date-time"},
        "reference": {"const": "train"},
        "thresholds": {
            "type": "object",
            "required": [
                "psi_warn",
                "psi_alert",
                "ks_pvalue",
                "dataset_drift_min_alert_features",
            ],
            "additionalProperties": False,
            "properties": {
                "psi_warn": {"const": 0.1},
                "psi_alert": {"const": 0.25},
                "ks_pvalue": {"const": 0.01},
                "dataset_drift_min_alert_features": {"const": 3},
            },
        },
        "comparisons": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {
                "type": "object",
                "required": ["target", "n_rows", "features", "prediction_drift", "dataset_drift"],
                "additionalProperties": False,
                "properties": {
                    "target": {"enum": ["val", "test"]},
                    "n_rows": {"type": "integer", "minimum": 1},
                    "features": {
                        "type": "array",
                        "minItems": 12,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "required": ["name", "psi", "ks_stat", "ks_pvalue", "status"],
                            "additionalProperties": False,
                            "properties": {
                                "name": {"enum": FEATURE_COLUMNS},
                                "psi": {"type": "number", "minimum": 0},
                                "ks_stat": {"type": "number", "minimum": 0, "maximum": 1},
                                "ks_pvalue": {"type": "number", "minimum": 0, "maximum": 1},
                                "status": {"enum": ["ok", "warn", "alert"]},
                            },
                        },
                    },
                    "prediction_drift": {
                        "type": "object",
                        "required": ["psi", "mean_score_reference", "mean_score_target"],
                        "additionalProperties": False,
                        "properties": {
                            "psi": {"type": "number", "minimum": 0},
                            "mean_score_reference": {"type": "number", "minimum": 0, "maximum": 1},
                            "mean_score_target": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                    },
                    "dataset_drift": {"type": "boolean"},
                },
            },
        },
    },
}


def _make_sample_df(n_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "amount": rng.lognormal(mean=8.0, sigma=1.2, size=n_rows),
            "type_code": rng.integers(0, 5, size=n_rows, dtype=np.int64),
            "hour_of_day": rng.integers(0, 24, size=n_rows, dtype=np.int64),
            "is_merchant_dest": rng.integers(0, 2, size=n_rows, dtype=np.int64),
            "oldbalanceOrg": rng.lognormal(mean=9.0, sigma=1.5, size=n_rows),
            "oldbalanceDest": rng.lognormal(mean=9.0, sigma=1.5, size=n_rows),
            "orig_tx_count": rng.integers(0, 15, size=n_rows, dtype=np.int64),
            "dest_tx_count": rng.integers(0, 15, size=n_rows, dtype=np.int64),
            "orig_rolling_mean_amt": rng.lognormal(mean=8.0, sigma=1.0, size=n_rows),
            "dest_rolling_mean_amt": rng.lognormal(mean=8.0, sigma=1.0, size=n_rows),
            "amount_zscore_dest": rng.normal(loc=0.0, scale=1.0, size=n_rows),
            "time_since_last_dest_tx": rng.integers(-1, 48, size=n_rows, dtype=np.int64),
        }
    )


def test_no_drift_stays_stable() -> None:
    train_df = _make_sample_df(n_rows=2000, seed=10)
    live_df = _make_sample_df(n_rows=1000, seed=20)

    metrics = compute_feature_drift(train_df, live_df)
    assert len(metrics) == 12
    assert [m["name"] for m in metrics] == FEATURE_COLUMNS
    for item in metrics:
        assert item["psi"] < 0.10
        assert item["status"] == "ok"


def test_high_drift_triggers_alert() -> None:
    train_df = _make_sample_df(n_rows=2000, seed=10)
    live_df = inject_drift(_make_sample_df(n_rows=1000, seed=20), drift_intensity=0.85)

    metrics = compute_feature_drift(train_df, live_df)
    alert_features = [m for m in metrics if m["status"] == "alert"]
    assert len(alert_features) >= 3
    assert all(m["psi"] >= 0.25 for m in alert_features)


def test_inject_drift_non_mutating_and_deterministic() -> None:
    original = _make_sample_df(n_rows=200, seed=55)
    snapshot = original.copy(deep=True)

    run_a = inject_drift(original, drift_intensity=0.6, seed=42)
    run_b = inject_drift(original, drift_intensity=0.6, seed=42)

    pd.testing.assert_frame_equal(original, snapshot)
    pd.testing.assert_frame_equal(run_a, run_b)


def test_evaluate_split_drift_requires_scores() -> None:
    df = _make_sample_df(n_rows=50, seed=1)
    with pytest.raises(ValueError):
        evaluate_split_drift(df, df, "val", ref_scores=None, target_scores=None)  # type: ignore[arg-type]


def test_drift_report_schema(tmp_path: Path) -> None:
    train_df = _make_sample_df(n_rows=500, seed=1)
    val_df = _make_sample_df(n_rows=200, seed=2)
    test_df = inject_drift(_make_sample_df(n_rows=200, seed=3), drift_intensity=0.9)

    out_json = tmp_path / "drift_report.json"
    report = generate_drift_report(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_scores=np.linspace(0.01, 0.2, len(train_df)),
        val_scores=np.linspace(0.01, 0.2, len(val_df)),
        test_scores=np.linspace(0.3, 0.95, len(test_df)),
        output_path=out_json,
    )

    assert out_json.exists()
    validator = Draft202012Validator(DRIFT_REPORT_SCHEMA, format_checker=FormatChecker())
    validator.validate(report)
    assert report["comparisons"][0]["dataset_drift"] is False
    assert report["comparisons"][1]["dataset_drift"] is True


def test_committed_drift_report_valid() -> None:
    committed_path = ROOT / "xai_drift/outputs/drift_report.json"
    assert committed_path.exists()
    payload = json.loads(committed_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(DRIFT_REPORT_SCHEMA, format_checker=FormatChecker())
    validator.validate(payload)
    assert payload["comparisons"][0]["n_rows"] == 980416
    assert payload["comparisons"][1]["n_rows"] == 918617
