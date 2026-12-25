from pathlib import Path
import json
import time
import warnings
import joblib

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"

TARGET = "isFraud"

FEATURES = [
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


def load_data():
    print("Loading datasets...")

    train = pd.read_parquet(DATA_DIR / "train.parquet")
    val = pd.read_parquet(DATA_DIR / "val.parquet")
    test = pd.read_parquet(DATA_DIR / "test.parquet")

    for name, df in [
        ("Train", train),
        ("Validation", val),
        ("Test", test),
    ]:
        print(
            f"{name}: {len(df):,} rows | "
            f"{int(df[TARGET].sum()):,} fraud cases"
        )

    return train, val, test


def prepare_features(train, val, test):
    """Prepare features without leaking validation/test information."""

    print("\nPreparing features...")

    X_train = train[FEATURES].copy()
    X_val = val[FEATURES].copy()
    X_test = test[FEATURES].copy()

    y_train = train[TARGET].to_numpy(dtype=np.int8)
    y_val = val[TARGET].to_numpy(dtype=np.int8)
    y_test = test[TARGET].to_numpy(dtype=np.int8)

    # Logistic Regression and Isolation Forest:
    # Treat -1 in time_since_last_dest_tx as missing.
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    sentinel = "time_since_last_dest_tx"

    for frame in (X_train_scaled, X_val_scaled, X_test_scaled):
        frame[sentinel] = frame[sentinel].replace(-1, np.nan)

    # Fit imputation using training data only.
    imputer = SimpleImputer(strategy="median")

    X_train_scaled = imputer.fit_transform(X_train_scaled)
    X_val_scaled = imputer.transform(X_val_scaled)
    X_test_scaled = imputer.transform(X_test_scaled)

    # Fit scaling using training data only.
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_scaled).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_scaled).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_scaled).astype(np.float32)

    # Random Forest and LightGBM use the original features.
    # Keep the -1 sentinel unchanged.
    X_train_tree = X_train.to_numpy(dtype=np.float32)
    X_val_tree = X_val.to_numpy(dtype=np.float32)
    X_test_tree = X_test.to_numpy(dtype=np.float32)

    print("Feature preparation complete.")

    return (
        X_train_scaled, X_val_scaled, X_test_scaled,
        X_train_tree, X_val_tree, X_test_tree,
        y_train, y_val, y_test,
    )


def find_best_threshold(y_true, scores):
    """Choose the threshold that maximizes F1 on validation data."""

    best_threshold = 0.5
    best_f1 = -1.0

    for threshold in np.linspace(0.01, 0.99, 99):
        predictions = (scores >= threshold).astype(np.int8)
        score = f1_score(y_true, predictions, zero_division=0)

        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)

    return best_threshold


def calculate_metrics(y_true, scores, threshold):
    """Calculate binary classification metrics."""

    predictions = (scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "auprc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }

def train_logistic_regression(X_train, y_train, X_val, y_val):
    print("\nTraining Logistic Regression...")

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=300,
        solver="lbfgs",
        random_state=42,
    )

    start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start

    val_scores = model.predict_proba(X_val)[:, 1]
    threshold = find_best_threshold(y_val, val_scores)

    val_metrics = calculate_metrics(y_val, val_scores, threshold)

    print(f"Training time: {train_seconds:.2f} seconds")
    print(f"Validation AUPRC: {val_metrics['auprc']:.4f}")
    print(f"Validation F1: {val_metrics['f1']:.4f}")
    print(f"Selected threshold: {threshold:.2f}")

    return {
        "model": model,
        "threshold": threshold,
        "train_seconds": train_seconds,
        "val_metrics": val_metrics,
    }

def train_isolation_forest(X_train, X_val, y_val):
    print("\nTraining Isolation Forest...")


    # This function receives training features separately;
    # labels are intentionally not used for fitting.
    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        n_jobs=-1,
        random_state=42,
    )

    start = time.time()
    model.fit(X_train)
    train_seconds = time.time() - start

    # Isolation Forest gives lower scores to anomalies.
    val_scores = -model.score_samples(X_val)

    threshold = find_best_threshold(y_val, val_scores)
    val_metrics = calculate_metrics(y_val, val_scores, threshold)

    print(f"Training time: {train_seconds:.2f} seconds")
    print(f"Validation AUPRC: {val_metrics['auprc']:.4f}")
    print(f"Validation F1: {val_metrics['f1']:.4f}")
    print(f"Selected threshold: {threshold:.4f}")

    return {
        "model": model,
        "threshold": threshold,
        "train_seconds": train_seconds,
        "val_metrics": val_metrics,
    }

def train_random_forest(X_train, y_train, X_val, y_val):
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )

    start = time.time()
    model.fit(X_train, y_train)
    train_seconds = time.time() - start

    val_scores = model.predict_proba(X_val)[:, 1]
    threshold = find_best_threshold(y_val, val_scores)

    val_metrics = calculate_metrics(y_val, val_scores, threshold)

    print(f"Training time: {train_seconds:.2f} seconds")
    print(f"Validation AUPRC: {val_metrics['auprc']:.4f}")
    print(f"Validation F1: {val_metrics['f1']:.4f}")
    print(f"Selected threshold: {threshold:.2f}")

    return {
        "model": model,
        "threshold": threshold,
        "train_seconds": train_seconds,
        "val_metrics": val_metrics,
    }

def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = load_data()

    print("\nDataset loading successful.")
    print("Features:", len(FEATURES))

    prepared = prepare_features(train, val, test)

    (
        X_train_scaled, X_val_scaled, X_test_scaled,
        X_train_tree, X_val_tree, X_test_tree,
        y_train, y_val, y_test
    ) = prepared

    print("\nStarting model training...")

    print("\nAll datasets and features prepared.")
    lr_result = train_logistic_regression(
        X_train_scaled, y_train,
        X_val_scaled, y_val
    )
    if_result = train_isolation_forest(
        X_train_scaled, X_val_scaled, y_val
    )
    rf_result = train_random_forest(
        X_train_tree, y_train,
        X_val_tree, y_val
    )
    lgbm_result = train_lightgbm(
        X_train_tree, y_train,
        X_val_tree, y_val
    )
    print("\nSaving trained models...")

    # Save all four trained models
    joblib.dump(lr_result["model"], ARTIFACT_DIR / "logistic_regression.joblib")
    joblib.dump(if_result["model"], ARTIFACT_DIR / "isolation_forest.joblib")
    joblib.dump(rf_result["model"], ARTIFACT_DIR / "random_forest.joblib")
    joblib.dump(lgbm_result[0], ARTIFACT_DIR / "lightgbm.joblib")
    lgbm_result[0].booster_.save_model(
        str(ARTIFACT_DIR / "lightgbm_model.txt")
    )

    # Select LightGBM threshold using validation data
    lgbm_val_scores = lgbm_result[0].predict_proba(X_val_tree)[:, 1]
    lgbm_threshold = find_best_threshold(y_val, lgbm_val_scores)
    lgbm_val_metrics = calculate_metrics(
        y_val, lgbm_val_scores, lgbm_threshold
    )

    # Save the Section 5a model comparison artifact.
    from datetime import datetime, timezone

    metadata_path = DATA_DIR / "split_metadata.json"
    metadata = json.loads(metadata_path.read_text())

    dataset = metadata["dataset"]
    split = metadata["split"]

    def model_entry(name, role, supervised, result, artifact_path):
        return {
            "name": name,
            "role": role,
            "supervised": supervised,
            "params": result["model"].get_params(),
            "train_seconds": float(result["train_seconds"]),
            "threshold": float(result["threshold"]),
            "artifact_path": artifact_path,
            "val": result["val_metrics"],
            "test": None,
        }

    model_comparison = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": {
            "name": dataset["name"],
            "n_rows": int(dataset["n_rows"]),
            "fraud_rate": float(dataset["fraud_rate"]),
        },
        "split": {
            name: {
                "n_rows": int(values["n_rows"]),
                "n_fraud": int(values["n_fraud"]),
                "step_min": int(values["step_min"]),
                "step_max": int(values["step_max"]),
            }
            for name, values in split.items()
        },
        "feature_columns": FEATURES,
        "primary_model": "lightgbm",
        "models": {
            "logistic_regression": model_entry(
                "logistic_regression", "baseline", True,
                lr_result, "logistic_regression.joblib"
            ),
            "isolation_forest": model_entry(
                "isolation_forest", "baseline", False,
                if_result, "isolation_forest.joblib"
            ),
            "random_forest": model_entry(
                "random_forest", "baseline", True,
                rf_result, "random_forest.joblib"
            ),
            "lightgbm": {
                "name": "lightgbm",
                "role": "primary",
                "supervised": True,
                "params": lgbm_result[0].get_params(),
                "train_seconds": float(lgbm_result[3]),
                "threshold": float(lgbm_threshold),
                "artifact_path": "lightgbm_model.txt",
                "val": lgbm_val_metrics,
                "test": None,
                "tuning": {
                    "scale_pos_weight_selected": float(lgbm_result[1]),
                    "search": lgbm_result[4],
                },
            },
        },
    }

    # Section 5a: convert model mapping to the required four-entry array.
    _model_entries = model_comparison["models"]
    _lgbm_entry = _model_entries["lightgbm"]
    _lgbm_entry["tuning"] = {
        "scale_pos_weight_selected": float(lgbm_result[1]),
        "search": [
            {
                "multiplier": float(item["multiplier"]),
                "scale_pos_weight": float(item["scale_pos_weight"]),
                "val_auprc": float(item["val_auprc"]),
                "training_seconds": float(item["training_seconds"]),
            }
            for item in lgbm_result[4]
        ],
    }
    model_comparison["models"] = list(_model_entries.values())

    with open(ARTIFACT_DIR / "model_comparison.json", "w") as f:
        json.dump(model_comparison, f, indent=4, default=str)

    thresholds = {
        "logistic_regression": lr_result["threshold"],
        "isolation_forest": if_result["threshold"],
        "random_forest": rf_result["threshold"],
        "lightgbm": lgbm_threshold,
    }
    with open(ARTIFACT_DIR / "thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=4)

    lgbm_info = {
        "scale_pos_weight": lgbm_result[1],
        "validation_auprc": lgbm_result[2],
        "selected_scale_pos_weight": lgbm_result[1],
        "weight_search_results": lgbm_result[4],
    }
    with open(ARTIFACT_DIR / "lightgbm_info.json", "w") as f:
        json.dump(lgbm_info, f, indent=4)

    print("All four models saved successfully!")

def train_lightgbm(X_train, y_train, X_val, y_val):
    """Tune LightGBM positive-class weight using validation AUPRC."""

    from lightgbm import LGBMClassifier
    from sklearn.metrics import average_precision_score

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())

    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training data must contain both classes.")

    base_weight = n_neg / n_pos
    multipliers = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0]

    best_model = None
    best_weight = None
    best_score = -1.0
    best_training_seconds = 0.0
    search_results = []

    for multiplier in multipliers:
        scale_pos_weight = base_weight * multiplier

        print(
            f"Training LightGBM: multiplier={multiplier}, "
            f"scale_pos_weight={scale_pos_weight:.4f}"
        )

        model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            n_jobs=-1,
            verbosity=-1,
        )

        start_time = time.time()
        model.fit(X_train, y_train)
        training_seconds = time.time() - start_time

        val_scores = model.predict_proba(X_val)[:, 1]
        val_auprc = float(average_precision_score(y_val, val_scores))

        search_results.append({
            "multiplier": multiplier,
            "scale_pos_weight": float(scale_pos_weight),
            "val_auprc": val_auprc,
            "training_seconds": float(training_seconds),
        })

        print(f"Validation AUPRC: {val_auprc:.5f}")

        if val_auprc > best_score:
            best_model = model
            best_weight = float(scale_pos_weight)
            best_score = val_auprc
            best_training_seconds = training_seconds

    print(f"Selected scale_pos_weight: {best_weight:.4f}")
    print(f"Best validation AUPRC: {best_score:.5f}")

    return (
        best_model,
        best_weight,
        float(best_score),
        float(best_training_seconds),
        search_results,
    )

if __name__ == "__main__":
    main()
