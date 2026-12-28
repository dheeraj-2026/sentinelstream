"""Exploratory Data Analysis (EDA) and Data Audit script for SentinelStream."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data.prepare_dataset import FEATURE_COLUMNS  # noqa: E402

PAYSIM_OVERALL_FRAUD_RATE = 0.00129   # 0.129% documented PaySim class imbalance
PAYSIM_TRAIN_FRAUD_RATE = 0.00082     # 0.082% documented train fraud rate
PAYSIM_TEST_FRAUD_RATE = 0.00436      # 0.436% documented test fraud rate


def build_audit_summary(
    demo_stream_path: Path = _REPO_ROOT / "data" / "demo_stream.parquet",
    metadata_path: Path = _REPO_ROOT / "data" / "split_metadata.json",
) -> dict:
    """Compute EDA metrics and fraud-rate shift statistics for report/viva."""
    stream_df = pd.read_parquet(demo_stream_path)
    meta = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}

    shift_ratio = PAYSIM_TEST_FRAUD_RATE / PAYSIM_TRAIN_FRAUD_RATE
    demo_fraud_count = int((stream_df["isFraud"] == 1).sum())
    demo_n_rows = int(len(stream_df))

    summary = {
        "paysim_reference_rates": {
            "overall_fraud_rate": PAYSIM_OVERALL_FRAUD_RATE,
            "train_fraud_rate": PAYSIM_TRAIN_FRAUD_RATE,
            "test_fraud_rate": PAYSIM_TEST_FRAUD_RATE,
            "test_to_train_shift_ratio": round(shift_ratio, 3),
        },
        "demo_stream": {
            "n_rows": demo_n_rows,
            "n_steps": int(stream_df["step"].nunique()),
            "step_min": int(stream_df["step"].min()),
            "step_max": int(stream_df["step"].max()),
            "fraud_count": demo_fraud_count,
            "fraud_rate": float(demo_fraud_count / demo_n_rows) if demo_n_rows else 0.0,
            "missing_values_total": int(stream_df.isna().sum().sum()),
            "columns_match_expected_order": list(stream_df.columns)
            == ["step", *FEATURE_COLUMNS, "isFraud"],
            "amount_summary": {
                "mean": float(stream_df["amount"].mean()),
                "median": float(stream_df["amount"].median()),
                "p95": float(np.percentile(stream_df["amount"], 95)),
                "max": float(stream_df["amount"].max()),
            },
        },
        "split_metadata_present": bool(meta),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SentinelStream EDA and Data Audit.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "data" / "eda_audit_summary.json",
        help="Path to write JSON summary report.",
    )
    args = parser.parse_args()

    summary = build_audit_summary()
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ref = summary["paysim_reference_rates"]
    demo = summary["demo_stream"]
    print(f"PaySim overall fraud rate: {ref['overall_fraud_rate']*100:.3f}%")
    print(f"PaySim train vs test fraud rate: {ref['train_fraud_rate']*100:.3f}% vs {ref['test_fraud_rate']*100:.3f}% (~{ref['test_to_train_shift_ratio']:.2f}x)")
    print(f"demo_stream rows={demo['n_rows']}, frauds={demo['fraud_count']}, rate={demo['fraud_rate']*100:.4f}%")
    print(f"Wrote audit summary to {args.output}")


if __name__ == "__main__":
    main()
