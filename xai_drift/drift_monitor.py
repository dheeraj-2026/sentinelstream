from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS: list[str] = [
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

DISCRETE_FEATURES: set[str] = {
    "type_code",
    "hour_of_day",
    "is_merchant_dest",
}

PSI_WARN = 0.1
PSI_ALERT = 0.25
KS_PVALUE_THRESHOLD = 0.01
DATASET_DRIFT_MIN_ALERT_FEATURES = 3
EPSILON = 1e-6


def _psi_status(psi_value: float) -> str:
    if psi_value >= PSI_ALERT:
        return "alert"
    if psi_value >= PSI_WARN:
        return "warn"
    return "ok"


def compute_continuous_psi(
    reference: np.ndarray,
    target: np.ndarray,
    n_bins: int = 10,
    epsilon: float = EPSILON,
) -> float:
    """Compute PSI using 10 quantile bins from reference with +-inf outer edges."""
    ref = np.asarray(reference, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    tgt = tgt[np.isfinite(tgt)]

    if ref.size == 0 or tgt.size == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    inner_edges = np.unique(np.quantile(ref, quantiles))
    bin_edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    tgt_counts, _ = np.histogram(tgt, bins=bin_edges)

    ref_pct = np.clip(ref_counts / ref.size, epsilon, None)
    tgt_pct = np.clip(tgt_counts / tgt.size, epsilon, None)

    psi = float(np.sum((tgt_pct - ref_pct) * np.log(tgt_pct / ref_pct)))
    return max(0.0, psi)


def compute_discrete_psi(
    reference: np.ndarray,
    target: np.ndarray,
    epsilon: float = EPSILON,
) -> float:
    """Compute PSI using exact category frequencies for discrete features."""
    ref = np.asarray(reference)
    tgt = np.asarray(target)

    if ref.size == 0 or tgt.size == 0:
        return 0.0

    categories = np.union1d(np.unique(ref), np.unique(tgt))
    ref_pct = np.array(
        [max(np.mean(ref == cat), epsilon) for cat in categories],
        dtype=np.float64,
    )
    tgt_pct = np.array(
        [max(np.mean(tgt == cat), epsilon) for cat in categories],
        dtype=np.float64,
    )

    psi = float(np.sum((tgt_pct - ref_pct) * np.log(tgt_pct / ref_pct)))
    return max(0.0, psi)


def compute_feature_drift(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
) -> list[dict[str, Any]]:
    """Compute PSI and 2-sample KS-test metrics for all 12 schema features."""
    results: list[dict[str, Any]] = []

    for col in feature_columns:
        ref_vals = reference_df[col].to_numpy()
        tgt_vals = target_df[col].to_numpy()

        if col in DISCRETE_FEATURES:
            psi = compute_discrete_psi(ref_vals, tgt_vals)
        else:
            psi = compute_continuous_psi(ref_vals, tgt_vals)

        ks_res = ks_2samp(
            np.asarray(ref_vals, dtype=np.float64),
            np.asarray(tgt_vals, dtype=np.float64),
        )
        ks_stat = float(np.clip(ks_res.statistic, 0.0, 1.0))
        ks_pval = float(np.clip(ks_res.pvalue, 0.0, 1.0))

        results.append(
            {
                "name": col,
                "psi": round(psi, 6),
                "ks_stat": round(ks_stat, 6),
                "ks_pvalue": round(ks_pval, 6),
                "status": _psi_status(psi),
            }
        )

    return results


def evaluate_split_drift(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
    target_name: str,
    ref_scores: np.ndarray,
    target_scores: np.ndarray,
) -> dict[str, Any]:
    """Build one comparison entry ('val' or 'test') matching ARCHITECTURE.md 5c."""
    if ref_scores is None or target_scores is None:
        raise ValueError("ref_scores and target_scores must be provided for prediction_drift.")

    feature_metrics = compute_feature_drift(reference_df, target_df)
    alert_count = sum(1 for item in feature_metrics if item["status"] == "alert")

    ref_s = np.clip(np.asarray(ref_scores, dtype=np.float64), 0.0, 1.0)
    tgt_s = np.clip(np.asarray(target_scores, dtype=np.float64), 0.0, 1.0)
    pred_psi = compute_continuous_psi(ref_s, tgt_s)
    mean_ref = float(np.mean(ref_s))
    mean_tgt = float(np.mean(tgt_s))

    return {
        "target": target_name,
        "n_rows": int(len(target_df)),
        "features": feature_metrics,
        "prediction_drift": {
            "psi": round(pred_psi, 6),
            "mean_score_reference": round(mean_ref, 6),
            "mean_score_target": round(mean_tgt, 6),
        },
        "dataset_drift": bool(alert_count >= DATASET_DRIFT_MIN_ALERT_FEATURES),
    }


def generate_drift_report(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    output_path: str | Path = ROOT / "xai_drift/outputs/drift_report.json",
) -> dict[str, Any]:
    """Generate and save schema-valid xai_drift/outputs/drift_report.json."""
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "reference": "train",
        "thresholds": {
            "psi_warn": PSI_WARN,
            "psi_alert": PSI_ALERT,
            "ks_pvalue": KS_PVALUE_THRESHOLD,
            "dataset_drift_min_alert_features": DATASET_DRIFT_MIN_ALERT_FEATURES,
        },
        "comparisons": [
            evaluate_split_drift(
                train_df,
                val_df,
                target_name="val",
                ref_scores=train_scores,
                target_scores=val_scores,
            ),
            evaluate_split_drift(
                train_df,
                test_df,
                target_name="test",
                ref_scores=train_scores,
                target_scores=test_scores,
            ),
        ],
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def inject_drift(
    df: pd.DataFrame,
    drift_intensity: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Interactive drift-injection helper for the Streamlit 'Inject Drift' slider (0.0 to 1.0)."""
    intensity = float(np.clip(drift_intensity, 0.0, 1.0))
    drifted = df.copy()
    if intensity == 0.0:
        return drifted

    rng = np.random.default_rng(seed)

    drifted["amount"] = drifted["amount"] * (1.0 + 3.5 * intensity)
    drifted["orig_rolling_mean_amt"] = drifted["orig_rolling_mean_amt"] * (1.0 + 2.0 * intensity)
    drifted["dest_rolling_mean_amt"] = drifted["dest_rolling_mean_amt"] * (1.0 + 2.0 * intensity)
    drifted["amount_zscore_dest"] = drifted["amount_zscore_dest"] + (2.5 * intensity)

    burst_boost = int(round(6 * intensity))
    drifted["orig_tx_count"] = drifted["orig_tx_count"] + burst_boost
    drifted["dest_tx_count"] = drifted["dest_tx_count"] + burst_boost

    mask_has_prev = drifted["time_since_last_dest_tx"] >= 0
    drifted.loc[mask_has_prev, "time_since_last_dest_tx"] = np.maximum(
        0,
        np.round(drifted.loc[mask_has_prev, "time_since_last_dest_tx"] * (1.0 - 0.8 * intensity)).astype(np.int64),
    )

    shift_mask = rng.random(len(drifted)) < (0.6 * intensity)
    drifted.loc[shift_mask, "type_code"] = rng.choice([1, 4], size=int(np.sum(shift_mask)))

    return drifted
