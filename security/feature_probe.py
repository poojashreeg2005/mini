
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "training_pool.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def main():

    print("=" * 65)
    print("SENTINELFL - INDIVIDUAL FEATURE PREDICTIVE POWER")
    print("=" * 65)

    print("\nLoading training dataset...", flush=True)

    X, y = __import__(
        "security.iot_inference",
        fromlist=["load_features_and_labels"]
    ).load_features_and_labels(TRAIN_PATH)

    # Remove the previously investigated suspicious feature
    if "Number" in X.columns:
        X = X.drop(columns=["Number"])

    y = (y == 1).astype(int)

    print(f"Dataset shape: {X.shape}")
    print(f"Features under investigation: {X.shape[1]}")
    print(f"Samples: {len(y)}")

    # Split once, consistently for every feature
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    print("\nStarting feature investigation...", flush=True)

    results = []

    total_features = len(X.columns)
    start_all = time.time()

    for i, feature in enumerate(X.columns, start=1):

        print(
            f"\n[{i}/{total_features}] Testing feature: {feature}",
            flush=True
        )

        # Use only one feature
        train_feature = X_train[[feature]].to_numpy(dtype=np.float32)
        val_feature = X_val[[feature]].to_numpy(dtype=np.float32)

        # Train an independent model using this feature alone
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=-1
        )

        model.fit(train_feature, y_train)

        predictions = model.predict(val_feature)
        probabilities = model.predict_proba(val_feature)[:, 1]

        accuracy = accuracy_score(y_val, predictions)
        balanced_acc = balanced_accuracy_score(y_val, predictions)
        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )
        auc = roc_auc_score(y_val, probabilities)

        # Mutual information computed using training partition only
        mi = mutual_info_classif(
            train_feature,
            y_train,
            random_state=RANDOM_STATE
        )[0]

        feature_result = {
            "feature": feature,
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(auc),
            "mutual_information": float(mi)
        }

        results.append(feature_result)

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Balanced Acc: {balanced_acc:.4f} | "
            f"AUC: {auc:.4f} | "
            f"MI: {mi:.4f}"
        )

    elapsed = time.time() - start_all

    # Sort by ROC-AUC, highest predictive power first
    results.sort(
        key=lambda item: item["roc_auc"],
        reverse=True
    )

    results_df = pd.DataFrame(results)

    csv_path = RESULTS_DIR / "individual_feature_probe.csv"
    json_path = RESULTS_DIR / "individual_feature_probe.json"

    results_df.to_csv(csv_path, index=False)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("FEATURE RANKING - STRONGEST FIRST")
    print("=" * 65)

    print(
        results_df[
            [
                "feature",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "mutual_information"
            ]
        ].to_string(index=False)
    )

    print(f"\nTotal experiment time: {elapsed:.2f} seconds")

    print("\nSaved files:")
    print(csv_path)
    print(json_path)

    print("\nFeature investigation completed.")


if __name__ == "__main__":
    main()
