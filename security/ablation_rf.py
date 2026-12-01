
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from security.iot_inference import load_features_and_labels


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "training_pool.csv"
TEST_PATH = ROOT / "data" / "independent_test.csv"

RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)


def load_dataset_without_number(path):

    X, y = load_features_and_labels(path)

    if "Number" not in X.columns:
        raise ValueError("Number feature not found!")

    X = X.drop(columns=["Number"])

    feature_names = list(X.columns)

    X = X.to_numpy(dtype=np.float32)
    y = (y == 1).astype(np.int32)

    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return X, y, feature_names


def main():

    print("=" * 60)
    print("SENTINELFL - RANDOM FOREST ABLATION")
    print("Feature removed: Number")
    print("=" * 60, flush=True)

    print("\nLoading datasets...", flush=True)

    print("Loading training dataset...", flush=True)
    X_train, y_train, feature_names_train = (
        load_dataset_without_number(TRAIN_PATH)
    )

    print(f"Training loaded: {X_train.shape}", flush=True)

    print("Loading independent test dataset...", flush=True)
    X_test, y_test, feature_names_test = (
        load_dataset_without_number(TEST_PATH)
    )

    print(f"Test loaded: {X_test.shape}", flush=True)

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Features remaining: {X_train.shape[1]}")

    if feature_names_train != feature_names_test:
        raise ValueError("Train/test feature mismatch!")

    if "Number" in feature_names_train:
        raise ValueError("Number was not removed!")

    print("\nFeature removal verified: Number is absent.")

    print("\nTraining Random Forest without Number...", flush=True)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    print(f"\nTraining completed in {training_time:.2f} seconds.")
    print("Evaluating on independent test dataset...", flush=True)

    predictions = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    specificity = tn / (tn + fp) if tn + fp else 0
    fpr = fp / (fp + tn) if fp + tn else 0
    fnr = fn / (fn + tp) if fn + tp else 0

    results = {
        "model": "Centralized Random Forest - Number Removed",
        "removed_feature": "Number",
        "feature_count": int(X_train.shape[1]),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "specificity": float(specificity),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "training_time_seconds": float(training_time),
        "confusion_matrix": [
            [int(tn), int(fp)],
            [int(fn), int(tp)]
        ]
    }

    print("\n" + "=" * 60)
    print("ABLATION RESULTS - NUMBER REMOVED")
    print("=" * 60)

    for key, value in results.items():
        print(f"{key}: {value}")

    model_path = MODELS_DIR / "sentinelfl_rf_without_number.joblib"
    results_path = RESULTS_DIR / "rf_without_number_results.json"
    predictions_path = RESULTS_DIR / "rf_without_number_predictions.csv"

    joblib.dump(model, model_path)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    pd.DataFrame({
        "Actual": y_test,
        "Predicted": predictions
    }).to_csv(predictions_path, index=False)

    print("\nFiles saved:")
    print(model_path)
    print(results_path)
    print(predictions_path)

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
