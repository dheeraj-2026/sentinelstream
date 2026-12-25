from pathlib import Path

import numpy as np
import pandas as pd

from xai_drift.drift_monitor import (
    FEATURE_COLUMNS,
    compute_feature_drift,
    generate_drift_report,
    inject_drift,
)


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
    assert set(report.keys()) == {
        "schema_version",
        "generated_at",
        "reference",
        "thresholds",
        "comparisons",
    }
    assert report["schema_version"] == "1.0.0"
    assert report["reference"] == "train"
    assert len(report["comparisons"]) == 2
    assert report["comparisons"][0]["target"] == "val"
    assert report["comparisons"][0]["dataset_drift"] is False
    assert report["comparisons"][1]["target"] == "test"
    assert report["comparisons"][1]["dataset_drift"] is True
