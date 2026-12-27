from pathlib import Path

from tests.test_drift import _make_sample_df
from xai_drift.drift_monitor import FEATURE_COLUMNS
from xai_drift.shap_explainer import SentinelShapExplainer


def test_single_transaction_explanation_top6() -> None:
    explainer = SentinelShapExplainer("ml/artifacts/lightgbm_model.txt")
    sample_df = _make_sample_df(n_rows=5, seed=99)

    result = explainer.explain_transaction(sample_df.iloc[0], top_k=6)

    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert len(result["top_features"]) == 6
    assert len(result["all_features"]) == 12
    abs_vals = [item["abs_shap"] for item in result["top_features"]]
    assert abs_vals == sorted(abs_vals, reverse=True)


def test_global_shap_report_schema(tmp_path: Path) -> None:
    explainer = SentinelShapExplainer("ml/artifacts/lightgbm_model.txt")
    train_df = _make_sample_df(n_rows=100, seed=7)

    out_json = tmp_path / "shap_global.json"
    report = explainer.generate_global_shap_report(
        background_df=train_df,
        max_samples=50,
        output_path=out_json,
    )

    assert out_json.exists()
    assert set(report.keys()) == {
        "schema_version",
        "generated_at",
        "model",
        "background",
        "n_explained",
        "features",
    }
    assert report["schema_version"] == "1.0.0"
    assert report["model"] == "lightgbm"
    assert report["background"] == "train"
    assert report["n_explained"] == 50
    assert len(report["features"]) == 12
    assert [f["rank"] for f in report["features"]] == list(range(1, 13))
    assert {f["name"] for f in report["features"]} == set(FEATURE_COLUMNS)
