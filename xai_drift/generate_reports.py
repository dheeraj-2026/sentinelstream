from __future__ import annotations

import pandas as pd

from xai_drift.drift_monitor import FEATURE_COLUMNS, ROOT, generate_drift_report
from xai_drift.shap_explainer import SentinelShapExplainer


def main() -> None:
    data_dir = ROOT / "data"
    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    test_df = pd.read_parquet(data_dir / "test.parquet")

    explainer = SentinelShapExplainer()

    train_scores = explainer.booster.predict(train_df[FEATURE_COLUMNS])
    val_scores = explainer.booster.predict(val_df[FEATURE_COLUMNS])
    test_scores = explainer.booster.predict(test_df[FEATURE_COLUMNS])

    generate_drift_report(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_scores=train_scores,
        val_scores=val_scores,
        test_scores=test_scores,
    )
    explainer.generate_global_shap_report(
        background_df=train_df,
        max_samples=500,
        seed=42,
    )
    print(
        f"Regenerated drift_report.json (val={len(val_df):,}, test={len(test_df):,}) "
        "and shap_global.json (seed=42)."
    )


if __name__ == "__main__":
    main()
