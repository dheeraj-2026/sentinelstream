import json
import joblib
import numpy as np
import pandas as pd
import pytest

from ml.train import FEATURES, prepare_features, ARTIFACT_DIR


def make_data(n=100):
    rng = np.random.default_rng(42)
    data = {
        feature: rng.normal(size=n)
        for feature in FEATURES
    }
    data["time_since_last_dest_tx"][:5] = -1
    data["isFraud"] = np.array([0, 1] * (n // 2))
    return pd.DataFrame(data)


def test_feature_preparation_shapes_and_feature_count():
    train = make_data(100)
    val = make_data(40)
    test = make_data(40)

    result = prepare_features(train, val, test)

    assert len(result) == 9

    X_train_scaled, X_val_scaled, X_test_scaled = result[:3]
    X_train_tree, X_val_tree, X_test_tree = result[3:6]
    y_train, y_val, y_test = result[6:9]

    for array in (
        X_train_scaled, X_val_scaled, X_test_scaled,
        X_train_tree, X_val_tree, X_test_tree,
    ):
        assert array.shape[1] == len(FEATURES)
        assert np.isfinite(array).all()

    assert len(y_train) == 100
    assert len(y_val) == 40
    assert len(y_test) == 40


def test_validation_and_test_data_do_not_change_training_transform():
    train = make_data(100)
    val = make_data(40)
    test = make_data(40)

    original = prepare_features(train.copy(), val.copy(), test.copy())[0]

    # Change only validation and test values dramatically.
    val[FEATURES] = val[FEATURES] * 1_000_000
    test[FEATURES] = test[FEATURES] * -1_000_000

    modified = prepare_features(train.copy(), val, test)[0]

    np.testing.assert_allclose(original, modified)


def test_model_comparison_json_schema():
    path = ARTIFACT_DIR / "model_comparison.json"
    assert path.is_file(), "model_comparison.json is missing"

    data = json.loads(path.read_text())

    assert data["schema_version"] == "1.0"
    assert data["evaluation_dataset"] == "validation"

    expected_models = {
        "logistic_regression",
        "isolation_forest",
        "random_forest",
        "lightgbm",
    }
    assert set(data["models"]) == expected_models

    required_fields = {
        "artifact",
        "parameters",
        "threshold",
        "training_seconds",
        "validation_metrics",
    }

    for model in data["models"].values():
        assert required_fields.issubset(model.keys())


def test_saved_models_load_and_have_correct_feature_count():
    model_files = {
        "logistic_regression": "logistic_regression.joblib",
        "isolation_forest": "isolation_forest.joblib",
        "random_forest": "random_forest.joblib",
        "lightgbm": "lightgbm.joblib",
    }

    for name, filename in model_files.items():
        path = ARTIFACT_DIR / filename
        assert path.is_file(), f"Missing model: {filename}"

        model = joblib.load(path)

        if name == "lightgbm":
            feature_count = model.booster_.num_feature()
        else:
            feature_count = model.n_features_in_

        assert feature_count == len(FEATURES), (
            f"{name} expects {feature_count} features, "
            f"but the pipeline defines {len(FEATURES)}"
        )


def test_lightgbm_text_model_export():
    import lightgbm as lgb

    path = ARTIFACT_DIR / "lightgbm_model.txt"
    assert path.is_file(), "lightgbm_model.txt is missing"

    model = lgb.Booster(model_file=str(path))
    assert model.num_feature() == len(FEATURES)
