from __future__ import annotations

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from xai_drift.drift_monitor import FEATURE_COLUMNS, ROOT

DEFAULT_MODEL_PATH = ROOT / "ml/artifacts/lightgbm_model.txt"
DEFAULT_GLOBAL_OUTPUT_PATH = ROOT / "xai_drift/outputs/shap_global.json"


class SentinelShapExplainer:
    """Fast TreeSHAP explainer for Aditya's LightGBM fraud model."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"LightGBM model not found at: {self.model_path}")

        self.booster = lgb.Booster(model_file=str(self.model_path))
        assert self.booster.num_feature() == len(FEATURE_COLUMNS), (
            f"Expected {len(FEATURE_COLUMNS)} features, got {self.booster.num_feature()}"
        )
        self.explainer = shap.TreeExplainer(self.booster)

    def _compute_raw_shap(self, df: pd.DataFrame) -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
                category=UserWarning,
            )
            return self.explainer.shap_values(df)

    @staticmethod
    def _extract_positive_class_shap(raw_shap: Any) -> np.ndarray:
        """Normalize TreeExplainer output across SHAP versions to (n_rows, n_features)."""
        if isinstance(raw_shap, list):
            arr = np.asarray(raw_shap[-1], dtype=np.float64)
        else:
            arr = np.asarray(raw_shap, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, -1]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    @staticmethod
    def _extract_expected_value(expected_val: Any) -> float:
        if isinstance(expected_val, (list, np.ndarray)):
            return float(np.asarray(expected_val).ravel()[-1])
        return float(expected_val)

    def explain_transaction(
        self,
        transaction: pd.DataFrame | pd.Series | dict[str, Any],
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Explain one flagged transaction and return top-k feature contributions."""
        t0 = time.perf_counter()

        if isinstance(transaction, dict):
            row_df = pd.DataFrame([transaction])[FEATURE_COLUMNS]
        elif isinstance(transaction, pd.Series):
            row_df = transaction.to_frame().T[FEATURE_COLUMNS]
        else:
            row_df = transaction.iloc[[0]][FEATURE_COLUMNS].copy()

        for col in FEATURE_COLUMNS:
            row_df[col] = pd.to_numeric(row_df[col])

        fraud_prob = float(np.asarray(self.booster.predict(row_df)).ravel()[0])
        raw_shap = self._compute_raw_shap(row_df)
        shap_row = self._extract_positive_class_shap(raw_shap)[0]
        base_value = self._extract_expected_value(self.explainer.expected_value)

        contributions: list[dict[str, Any]] = []
        for idx, feat in enumerate(FEATURE_COLUMNS):
            val = float(row_df.iloc[0][feat])
            s_val = float(shap_row[idx])
            contributions.append(
                {
                    "name": feat,
                    "value": round(val, 6),
                    "shap_value": round(s_val, 6),
                    "abs_shap": round(abs(s_val), 6),
                    "direction": "increases_fraud_risk" if s_val >= 0 else "decreases_fraud_risk",
                }
            )

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "fraud_probability": round(fraud_prob, 6),
            "base_value": round(base_value, 6),
            "latency_ms": round(latency_ms, 3),
            "top_features": contributions[:top_k],
            "all_features": contributions,
        }

    def generate_global_shap_report(
        self,
        background_df: pd.DataFrame,
        max_samples: int = 500,
        seed: int = 42,
        output_path: str | Path = DEFAULT_GLOBAL_OUTPUT_PATH,
    ) -> dict[str, Any]:
        """Compute global mean(|SHAP|) feature rankings matching ARCHITECTURE.md 5b."""
        sample_df = background_df[FEATURE_COLUMNS].copy()
        if len(sample_df) > max_samples:
            sample_df = sample_df.sample(n=max_samples, random_state=seed)

        raw_shap = self._compute_raw_shap(sample_df)
        shap_matrix = self._extract_positive_class_shap(raw_shap)
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)

        order = np.argsort(-mean_abs)
        ranked_features: list[dict[str, Any]] = []
        for rank_idx, feat_idx in enumerate(order, start=1):
            ranked_features.append(
                {
                    "name": FEATURE_COLUMNS[int(feat_idx)],
                    "mean_abs_shap": round(float(mean_abs[int(feat_idx)]), 6),
                    "rank": rank_idx,
                }
            )

        report: dict[str, Any] = {
            "schema_version": "1.0.0",
            "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "model": "lightgbm",
            "background": "train",
            "n_explained": int(len(sample_df)),
            "features": ranked_features,
        }

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
