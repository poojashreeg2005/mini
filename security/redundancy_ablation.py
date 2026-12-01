
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from security.iot_inference import load_features_and_labels


ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "training_pool.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


EXPERIMENTS = {
    "Baseline_All_36_Features": [],

    "A_Remove_IPv": [
        "IPv"
    ],

    "B_Remove_Flag_Counts": [
        "syn_count",
        "fin_count",
        "rst_count"
    ],

    "C_Remove_Std_Variance": [
        "Std",
        "Variance"
    ],

    "D_Remove_Max_Std_Variance": [
        "Max",
        "Std",
        "Variance"
    ],

    "E_Combined_Redundancy_Removal": [
        "IPv",
        "syn_count",
        "fin_count",
        "rst_count",
        "Max",
        "Std",
        "Variance"
    ]
}


def evaluate_configuration(name, removed_features, X_train, X_val, y_train, y_val):

    remaining_features = [
        feature for feature in X_train.columns
        if feature not in removed_features
    ]

    X_train_subset = X_train[remaining_features].to_numpy(dtype=np.float32)
    X_val_subset = X_val[remaining_features].to_numpy(dtype=np.float32)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train_subset, y_train)
    training_time = time.time() - start

    predictions = model.predict(X_val_subset)
    probabilities = model.predict_proba(X_val_subset)[:, 1]

    result = {
        "experiment": name,
        "removed_features": removed_features,
        "remaining_feature_count": len(remaining_features),
        "accuracy": float(accuracy_score(y_val, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, predictions)),
        "precision": float(precision_score(y_val, predictions, zero_division=0)),
        "recall": float(recall_score(y_val, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_val, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, probabilities)),
        "training_time_seconds": float(training_time)
    }

    return result


def main():

    print("=" * 70)
    print("SENTINELFL - CONTROLLED FEATURE REDUNDANCY ABLATION")
    print("=" * 70)

    print("\nLoading training dataset...", flush=True)

    X, y = load_features_and_labels(TRAIN_PATH)

    # Number was previously investigated and removed from this experiment
    if "Number" in X.columns:
        X = X.drop(columns=["Number"])

    y = (y == 1).astype(int)

    X = X.replace([np.inf, -np.inf], np.nan)

    valid_rows = X.notna().all(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].reset_index(drop=True)

    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    results = []

    print("\nRunning redundancy ablation experiments...", flush=True)

    for name, removed_features in EXPERIMENTS.items():

        print("\n" + "-" * 70)
        print(f"Experiment: {name}")
        print(f"Removed features: {removed_features if removed_features else 'None'}")

        # Check requested features actually exist
        missing = [
            feature for feature in removed_features
            if feature not in X_train.columns
        ]

        if missing:
            raise ValueError(
                f"Experiment {name} contains unknown features: {missing}"
            )

        result = evaluate_configuration(
            name,
            removed_features,
            X_train,
            X_val,
            y_train,
            y_val
        )

        results.append(result)

        print(f"Accuracy:          {result['accuracy']:.6f}")
        print(f"Balanced accuracy: {result['balanced_accuracy']:.6f}")
        print(f"Precision:         {result['precision']:.6f}")
        print(f"Recall:            {result['recall']:.6f}")
        print(f"F1:               {result['f1_score']:.6f}")
        print(f"ROC-AUC:           {result['roc_auc']:.6f}")
        print(f"Training time:      {result['training_time_seconds']:.2f}s")

    results_df = pd.DataFrame(results)

    baseline = results_df.iloc[0]

    results_df["accuracy_change_vs_baseline"] = (
        results_df["accuracy"] - baseline["accuracy"]
    )

    results_df["f1_change_vs_baseline"] = (
        results_df["f1_score"] - baseline["f1_score"]
    )

    results_df["auc_change_vs_baseline"] = (
        results_df["roc_auc"] - baseline["roc_auc"]
    )

    csv_path = RESULTS_DIR / "redundancy_ablation_results.csv"
    json_path = RESULTS_DIR / "redundancy_ablation_results.json"

    results_df.to_csv(csv_path, index=False)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 70)
    print("REDUNDANCY ABLATION SUMMARY")
    print("=" * 70)

    print(
        results_df[
            [
                "experiment",
                "remaining_feature_count",
                "accuracy",
                "balanced_accuracy",
                "f1_score",
                "roc_auc",
                "accuracy_change_vs_baseline",
                "f1_change_vs_baseline"
            ]
        ].to_string(index=False)
    )

    print("\nSaved:")
    print(csv_path)
    print(json_path)

    print("\nRedundancy ablation completed.")


if __name__ == "__main__":
    main()
