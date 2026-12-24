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

    # Save standardized model comparison
    model_comparison = {
        "schema_version": "1.0",
        "evaluation_dataset": "validation",
        "models": {
            "logistic_regression": {
                "artifact": "logistic_regression.joblib",
                "parameters": lr_result["model"].get_params(),
                "threshold": lr_result["threshold"],
                "training_seconds": lr_result["train_seconds"],
                "validation_metrics": lr_result["val_metrics"],
            },
            "isolation_forest": {
                "artifact": "isolation_forest.joblib",
                "parameters": if_result["model"].get_params(),
                "threshold": if_result["threshold"],
                "training_seconds": if_result["train_seconds"],
                "validation_metrics": if_result["val_metrics"],
            },
            "random_forest": {
                "artifact": "random_forest.joblib",
                "parameters": rf_result["model"].get_params(),
                "threshold": rf_result["threshold"],
                "training_seconds": rf_result["train_seconds"],
                "validation_metrics": rf_result["val_metrics"],
            },
            "lightgbm": {
                "artifact": "lightgbm_model.txt",
                "parameters": lgbm_result[0].get_params(),
                "scale_pos_weight": lgbm_result[1],
                "threshold": lgbm_threshold,
                "validation_metrics": lgbm_val_metrics,
                "training_seconds": lgbm_result[3],
                "weight_search_results": lgbm_result[4],
            },
        },
    }

    with open(ARTIFACT_DIR / "model_comparison.json", "w") as f:
        json.dump(model_comparison, f, indent=4)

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
    """Train LightGBM using the calculated positive-class weight."""

    from lightgbm import LGBMClassifier
    from sklearn.metrics import average_precision_score

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())

    if n_pos == 0 or n_neg == 0:
        raise ValueError("Training data must contain both classes.")

    scale_pos_weight = n_neg / n_pos

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    probabilities = model.predict_proba(X_val)[:, 1]
    validation_auprc = average_precision_score(y_val, probabilities)

    search_results = [{
        "scale_pos_weight": scale_pos_weight,
        "validation_auprc": float(validation_auprc),
        "training_seconds": training_seconds,
    }]

    print(f"Calculated scale_pos_weight: {scale_pos_weight:.4f}")
    print(f"Validation AUPRC: {validation_auprc:.5f}")

    return (
        model,
        scale_pos_weight,
        float(validation_auprc),
        training_seconds,
        search_results,
    )


if __name__ == "__main__":
    main()
