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
    from jsonschema import Draft202012Validator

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
    errors = list(Draft202012Validator(schema).iter_errors(data))
    assert not errors, "\n".join(
        f"{list(e.absolute_path)}: {e.message}" for e in errors
    )

    assert data["primary_model"] == "lightgbm"
    assert len(data["models"]) == 4
    assert all(model["test"] is not None for model in data["models"])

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

    # The architecture artifact keeps its schema-limited search records.
    # The companion LightGBM info artifact retains all six full search records.
    info_path = ARTIFACT_DIR / "lightgbm_info.json"
    assert info_path.is_file(), "lightgbm_info.json is missing"
    info = json.loads(info_path.read_text())
    full_search = info["weight_search_results"]

    assert len(full_search) == 6
    assert {round(x["multiplier"], 5) for x in full_search} == {
        0.01, 0.05, 0.1, 0.25, 0.5, 1.0
    }
    assert all(
        {"multiplier", "scale_pos_weight", "val_auprc", "training_seconds"}
        <= set(item)
        for item in full_search
    )
    assert abs(
        info["selected_scale_pos_weight"]
        - lightgbm["tuning"]["scale_pos_weight_selected"]
    ) < 1e-8

    for comparison_point, full_point in zip(search, full_search):
        assert abs(
            comparison_point["scale_pos_weight"]
            - full_point["scale_pos_weight"]
        ) < 1e-8
        assert abs(
            comparison_point["val_auprc"] - full_point["val_auprc"]
        ) < 1e-8

def test_saved_models_load_and_have_correct_feature_count(tmp_path):
    import numpy as np
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, len(FEATURES)))
    y = np.array([0, 1] * 50)

    models = {
        "logistic_regression": LogisticRegression().fit(X, y),
        "isolation_forest": IsolationForest(random_state=42).fit(X),
        "random_forest": RandomForestClassifier(n_estimators=5, random_state=42).fit(X, y),
        "lightgbm": LGBMClassifier(n_estimators=5, verbosity=-1).fit(X, y),
    }

    for name, model in models.items():
        model_path = tmp_path / f"{name}.joblib"
        joblib.dump(model, model_path)
        loaded = joblib.load(model_path)

        feature_count = (
            loaded.booster_.num_feature()
            if name == "lightgbm"
            else loaded.n_features_in_
        )

        assert feature_count == len(FEATURES)
        assert len(loaded.predict(X[:5])) == 5


def test_lightgbm_text_model_export(tmp_path):
    import numpy as np
    import lightgbm as lgb
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(42)
    X = rng.normal(size=(100, len(FEATURES)))
    y = np.array([0, 1] * 50)

    model = LGBMClassifier(n_estimators=5, verbosity=-1).fit(X, y)
    model_path = tmp_path / "lightgbm_model.txt"
    model.booster_.save_model(str(model_path))

    loaded = lgb.Booster(model_file=str(model_path))
    assert loaded.num_feature() == len(FEATURES)
    assert len(loaded.predict(X[:5])) == 5
