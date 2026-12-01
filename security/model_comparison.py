
from pathlib import Path
import json
import time

import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from security.baseline import load_data, TRAIN_FILE, TEST_FILE, RANDOM_SEED


# ==========================================================
# SENTINELFL - CENTRALIZED VS FEDERATED COMPARISON
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

FEDERATED_RESULTS_FILE = PROJECT_DIR / "results" / "federated_results.json"
COMPARISON_DIR = PROJECT_DIR / "results"
COMPARISON_FILE = COMPARISON_DIR / "model_comparison.json"


def evaluate_predictions(y_true, y_pred):

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 4),
        "precision": round(float(precision_score(
            y_true, y_pred, zero_division=0
        )) * 100, 4),
        "recall": round(float(recall_score(
            y_true, y_pred, zero_division=0
        )) * 100, 4),
        "f1_score": round(float(f1_score(
            y_true, y_pred, zero_division=0
        )) * 100, 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist()
    }


def main():

    print("\n======================================")
    print(" SENTINELFL MODEL COMPARISON")
    print("======================================")

    # --------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------

    X_train, y_train = load_data(TRAIN_FILE)
    X_test, y_test = load_data(TEST_FILE)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training/test feature columns do not match.")

    print(f"Training samples: {len(X_train)}")
    print(f"Independent test samples: {len(X_test)}")

    # --------------------------------------------------
    # CENTRALIZED RANDOM FOREST
    # --------------------------------------------------

    print("\nTraining Centralized Random Forest...")

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced"
    )

    rf_start = time.perf_counter()

    rf_model.fit(X_train, y_train)

    rf_training_time = time.perf_counter() - rf_start

    rf_predictions = rf_model.predict(X_test)

    rf_metrics = evaluate_predictions(
        y_test,
        rf_predictions
    )

    rf_metrics["training_time_seconds"] = round(
        rf_training_time, 3
    )

    # --------------------------------------------------
    # LOAD FEDERATED RESULTS
    # --------------------------------------------------

    if not FEDERATED_RESULTS_FILE.exists():

        raise FileNotFoundError(
            "Federated results not found. "
            "Run security.federated_engine first."
        )

    with open(FEDERATED_RESULTS_FILE, "r") as file:
        federated_data = json.load(file)

    fed_metrics = federated_data["final_metrics"]

    federated_metrics = {
        "accuracy": fed_metrics["accuracy"],
        "precision": fed_metrics["precision"],
        "recall": fed_metrics["recall"],
        "f1_score": fed_metrics["f1_score"],
        "training_time_seconds": federated_data[
            "total_training_time_seconds"
        ],
        "rounds": federated_data["rounds"],
        "clients": federated_data["client_count"],
        "confusion_matrix": None
    }

    # --------------------------------------------------
    # COMPARISON
    # --------------------------------------------------

    comparison = {
        "experiment": "Centralized vs Federated Learning",
        "test_dataset": TEST_FILE.name,
        "test_samples": len(X_test),
        "centralized_random_forest": rf_metrics,
        "federated_neural_network": federated_metrics,
        "accuracy_difference_federated_minus_centralized": round(
            federated_metrics["accuracy"] - rf_metrics["accuracy"],
            4
        ),
        "f1_difference_federated_minus_centralized": round(
            federated_metrics["f1_score"] - rf_metrics["f1_score"],
            4
        )
    }

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print("\n======================================")
    print(" CENTRALIZED RANDOM FOREST")
    print("======================================")

    for key, value in rf_metrics.items():
        print(f"{key}: {value}")

    print("\n======================================")
    print(" FEDERATED NEURAL NETWORK (FedAvg)")
    print("======================================")

    for key, value in federated_metrics.items():
        print(f"{key}: {value}")

    print("\n======================================")
    print(" PERFORMANCE DIFFERENCES")
    print("======================================")

    print(
        "Accuracy difference (Fed - Centralized):",
        comparison[
            "accuracy_difference_federated_minus_centralized"
        ],
        "%"
    )

    print(
        "F1 difference (Fed - Centralized):",
        comparison[
            "f1_difference_federated_minus_centralized"
        ],
        "%"
    )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    with open(COMPARISON_FILE, "w") as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    print("\nComparison saved to:")
    print(COMPARISON_FILE)


if __name__ == "__main__":
    main()
