from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from tests.test_drift import _make_sample_df
from xai_drift.drift_monitor import FEATURE_COLUMNS, ROOT
from xai_drift.shap_explainer import SentinelShapExplainer

SHAP_GLOBAL_SCHEMA: dict = {
    "$schema": "https://json-schema.org",
    "type": "object",
    "required": [
        "schema_version",
        "generated_at",
        "model",
        "background",
        "n_explained",
        "features",
    ],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": "1.0.0"},
        "generated_at": {"type": "string", "format": "date-time"},
        "model": {"const": "lightgbm"},
        "background": {"const": "train"},
        "n_explained": {"type": "integer", "minimum": 1},
        "features": {
            "type": "array",
            "minItems": 12,
            "maxItems": 12,
            "items": {
                "type": "object",
                "required": ["name", "mean_abs_shap", "rank"],
                "additionalProperties": False,
                "properties": {
                    "name": {"enum": FEATURE_COLUMNS},
                    "mean_abs_shap": {"type": "number", "minimum": 0},
                    "rank": {"type": "integer", "minimum": 1, "maximum": 12},
                },
            },
        },
    },
}


def test_single_transaction_explanation_top6() -> None:
    explainer = SentinelShapExplainer()
    sample_df = _make_sample_df(n_rows=5, seed=99)

    result = explainer.explain_transaction(sample_df.iloc[0], top_k=6)

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert len(result["top_features"]) == 6
    assert len(result["all_features"]) == 12
    abs_vals = [item["abs_shap"] for item in result["top_features"]]
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_global_shap_report_schema(tmp_path: Path) -> None:
    explainer = SentinelShapExplainer()
    train_df = _make_sample_df(n_rows=100, seed=7)

    out_json = tmp_path / "shap_global.json"
    report = explainer.generate_global_shap_report(
        background_df=train_df,
        max_samples=50,
        seed=42,
        output_path=out_json,
    )

    assert out_json.exists()
    validator = Draft202012Validator(SHAP_GLOBAL_SCHEMA, format_checker=FormatChecker())
    validator.validate(report)
    assert [f["rank"] for f in report["features"]] == list(range(1, 13))


def test_committed_shap_global_valid() -> None:
    committed_path = ROOT / "xai_drift/outputs/shap_global.json"
    assert committed_path.exists()
    payload = json.loads(committed_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(SHAP_GLOBAL_SCHEMA, format_checker=FormatChecker())
    validator.validate(payload)
    assert payload["n_explained"] == 500
