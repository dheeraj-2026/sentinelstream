from pathlib import Path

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
    import re
    from pathlib import Path
    from jsonschema import Draft202012Validator, FormatChecker

    path = ARTIFACT_DIR / "model_comparison.json"
    assert path.is_file(), "model_comparison.json is missing"
    data = json.loads(path.read_text())

    architecture = Path("ARCHITECTURE.md").read_text()
    section_start = architecture.find("5a.")
    assert section_start >= 0, "Section 5a not found in ARCHITECTURE.md"

    section = architecture[section_start:]
    match = re.search(r"```json\s*(.*?)\s*```", section, re.S)
    assert match, "Could not find Section 5a JSON schema"

    schema = json.loads(match.group(1))
    errors = list(Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(data))
    assert not errors, "\n".join(
        f"{list(e.absolute_path)}: {e.message}" for e in errors
    )

    assert data["primary_model"] == "lightgbm"
    assert len(data["models"]) == 4
    assert all(model["test"] is not None for model in data["models"])

    lightgbm = next(m for m in data["models"] if m["name"] == "lightgbm")
    assert lightgbm["val"]["auprc"] > 0.5
    assert lightgbm["test"]["auprc"] > 0.5

    lightgbm = next(m for m in data["models"] if m["name"] == "lightgbm")
    search = lightgbm["tuning"]["search"]
    assert len(search) == 6
    assert all(
        {"scale_pos_weight", "val_auprc"} <= set(item)
        for item in search
    )
    assert len({item["scale_pos_weight"] for item in search}) == 6

    best = max(search, key=lambda x: x["val_auprc"])
    assert abs(
        best["scale_pos_weight"] -
        lightgbm["tuning"]["scale_pos_weight_selected"]
    ) < 1e-8


def test_saved_models_load_and_have_correct_feature_count():
    import lightgbm as lgb

    model_path = ARTIFACT_DIR / "lightgbm_model.txt"
    assert model_path.is_file(), "Tracked LightGBM model artifact is missing"

    booster = lgb.Booster(model_file=str(model_path))
    assert booster.num_feature() == len(FEATURES)

    sample = np.zeros((5, len(FEATURES)), dtype=np.float32)
    predictions = booster.predict(sample)
    assert len(predictions) == 5
    assert np.isfinite(predictions).all()

    # Joblib artifacts are ignored by Git; check them only when available.
    for name in ("logistic_regression", "isolation_forest",
                 "random_forest", "lightgbm"):
        path = ARTIFACT_DIR / f"{name}.joblib"
        if not path.exists():
            continue
        loaded = joblib.load(path)
        count = (loaded.booster_.num_feature()
                 if name == "lightgbm" else loaded.n_features_in_)
        assert count == len(FEATURES)
