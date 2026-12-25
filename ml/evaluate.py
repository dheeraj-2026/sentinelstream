import json
import joblib
import numpy as np

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from ml.train import load_data, prepare_features, ARTIFACT_DIR


def evaluate(name, model, X_test, y_test, threshold, anomaly=False):
    if anomaly:
        scores = -model.score_samples(X_test)
    else:
        scores = model.predict_proba(X_test)[:, 1]

    predictions = (scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "model": name,
        "threshold": float(threshold),
        "test_auprc": float(average_precision_score(y_test, scores)),
        "test_roc_auc": float(roc_auc_score(y_test, scores)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def main():
    print("Loading datasets...")
    train, val, test = load_data()

    prepared = prepare_features(train, val, test)

    X_test_scaled = prepared[2]
    X_test_tree = prepared[5]
    y_test = prepared[8]

    comparison_path = ARTIFACT_DIR / "model_comparison.json"
    comparison = json.loads(comparison_path.read_text())
    thresholds = {
        entry["name"]: entry["threshold"]
        for entry in comparison["models"]
    }

    models = {
        "Logistic Regression": (
            "logistic_regression.joblib", X_test_scaled, False,
            "logistic_regression"
        ),
        "Isolation Forest": (
            "isolation_forest.joblib", X_test_scaled, True,
            "isolation_forest"
        ),
        "Random Forest": (
            "random_forest.joblib", X_test_tree, False,
            "random_forest"
        ),
        "LightGBM": (
            "lightgbm.joblib", X_test_tree, False,
            "lightgbm"
        ),
    }

    results = []

    print("\nEvaluating models on untouched test data...\n")

    for name, (filename, X, anomaly, threshold_key) in models.items():
        model = joblib.load(ARTIFACT_DIR / filename)

        result = evaluate(
            name,
            model,
            X,
            y_test,
            thresholds[threshold_key],
            anomaly,
        )

        results.append(result)

        print(f"--- {name} ---")
        print(f"Test AUPRC:  {result['test_auprc']:.4f}")
        print(f"Test ROC-AUC: {result['test_roc_auc']:.4f}")
        print(f"Precision:   {result['precision']:.4f}")
        print(f"Recall:      {result['recall']:.4f}")
        print(f"F1:          {result['f1']:.4f}")
        print(f"Confusion matrix: {result['confusion_matrix']}\n")

    # Add untouched test-set results to the standard model comparison.
    comparison_path = ARTIFACT_DIR / "model_comparison.json"
    comparison = json.loads(comparison_path.read_text())

    model_keys = {
        "Logistic Regression": "logistic_regression",
        "Isolation Forest": "isolation_forest",
        "Random Forest": "random_forest",
        "LightGBM": "lightgbm",
    }

    for result in results:
        model_key = model_keys[result["model"]]

        next(m for m in comparison["models"] if m["name"] == model_key)["test"] = {
            "auprc": float(result["test_auprc"]),
            "roc_auc": float(result["test_roc_auc"]),
            "precision": float(result["precision"]),
            "recall": float(result["recall"]),
            "f1": float(result["f1"]),
            "confusion_matrix": result["confusion_matrix"],
        }

    comparison_path.write_text(json.dumps(comparison, indent=4, default=str))
    print(f"Evaluation complete. Updated {comparison_path}")


if __name__ == "__main__":
    main()
