import pandas as pd
import numpy as np
import json

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "training_pool.csv"
TEST_PATH = BASE_DIR / "data" / "independent_test.csv"

FEATURE = "Number"
LABEL = "Label"

# Fixed threshold selected using training data only
THRESHOLD = 10.5


def evaluate(dataset, name):

    dataset = dataset.copy()

    dataset[FEATURE] = pd.to_numeric(
        dataset[FEATURE], errors="coerce"
    )

    dataset[LABEL] = pd.to_numeric(
        dataset[LABEL], errors="coerce"
    )

    dataset[FEATURE] = dataset[FEATURE].replace(
        [np.inf, -np.inf], np.nan
    )

    dataset = dataset.dropna(
        subset=[FEATURE, LABEL]
    )

    y_true = dataset[LABEL].astype(int)

    # Fixed rule; no tuning on this dataset
    y_pred = (
        dataset[FEATURE] > THRESHOLD
    ).astype(int)

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    result = {
        "dataset": name,
        "samples": int(len(dataset)),
        "threshold": THRESHOLD,
        "rule": "Number > 10.5 predicts Attack",
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "confusion_matrix": cm.tolist(),
        "number_distribution_by_label": {
            str(label): {
                str(value): int(count)
                for value, count in group[FEATURE]
                .value_counts().items()
            }
            for label, group in dataset.groupby(LABEL)
        }
    }

    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


def main():

    print("=" * 60)
    print(" SENTINELFL - NUMBER FEATURE TEST VALIDATION")
    print("=" * 60)

    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test = pd.read_csv(TEST_PATH, low_memory=False)

    # The threshold is evaluated on training and independent test.
    train_result = evaluate(train, "Training Dataset")
    test_result = evaluate(test, "Independent Test Dataset")

    report = {
        "threshold_source": "Training dataset only",
        "threshold": THRESHOLD,
        "training_results": train_result,
        "independent_test_results": test_result
    }

    output_path = (
        BASE_DIR / "results" / "number_test_validation.json"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(output_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nSaved report:", output_path)
    print("\nValidation completed.")


if __name__ == "__main__":
    main()