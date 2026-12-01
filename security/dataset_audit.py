import pandas as pd
import numpy as np
import json
import time
from pathlib import Path


# ==========================================================
# SENTINELFL DATASET INTEGRITY AUDIT
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "training_pool.csv"
TEST_PATH = BASE_DIR / "data" / "independent_test.csv"

OUTPUT_PATH = BASE_DIR / "results" / "dataset_audit.json"


# Common target/label column names
LABEL_CANDIDATES = [
    "label",
    "labels",
    "target",
    "class",
    "attack",
    "attack_label",
    "attack_type",
    "class_label",
    "y"
]


def section(title):
    print("\n" + "=" * 65)
    print(f" {title}")
    print("=" * 65)


def load_dataset(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path, low_memory=False)

    print(f"\n{name}")
    print(f"File: {path.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    return df


def detect_label_column(df):
    """
    Automatically detects the target/label column.
    """

    lookup = {col.lower().strip(): col for col in df.columns}

    for candidate in LABEL_CANDIDATES:
        if candidate in lookup:
            return lookup[candidate]

    return None


def normalize_columns(train, test):
    """
    Checks whether both datasets have compatible columns.
    """

    train_cols = set(train.columns)
    test_cols = set(test.columns)

    train_only = train_cols - test_cols
    test_only = test_cols - train_cols

    print("\nColumn compatibility check")

    print("Columns only in training:", len(train_only))
    print("Columns only in test:", len(test_only))

    if train_only:
        print("Training-only columns:", sorted(train_only))

    if test_only:
        print("Test-only columns:", sorted(test_only))

    return train_only, test_only


def count_duplicate_rows(df):
    """
    Counts exact duplicate rows.
    """

    duplicate_count = int(df.duplicated().sum())

    unique_rows = int(len(df.drop_duplicates()))

    return {
        "total_rows": int(len(df)),
        "duplicate_rows": duplicate_count,
        "unique_rows": unique_rows
    }


def count_feature_duplicates(df, label_column):
    """
    Counts duplicate feature rows while excluding the label.

    This detects rows with identical input features even if
    their labels differ.
    """

    if label_column not in df.columns:
        return None

    features = df.drop(columns=[label_column])

    duplicate_features = int(features.duplicated().sum())

    unique_feature_rows = int(len(features.drop_duplicates()))

    conflicting_features = (
        df.groupby(list(features.columns), dropna=False)[label_column]
        .nunique(dropna=False)
    )

    conflicting_count = int((conflicting_features > 1).sum())

    return {
        "feature_duplicate_rows": duplicate_features,
        "unique_feature_rows": unique_feature_rows,
        "feature_groups_with_conflicting_labels": conflicting_count
    }


def check_train_test_overlap(train, test, label_column):
    """
    Checks exact overlap of feature rows between train and test.

    Labels are excluded so that the audit detects whether
    the same input observation appears in both sets.
    """

    common_columns = [
        col for col in train.columns
        if col in test.columns and col != label_column
    ]

    if not common_columns:
        return {
            "common_feature_columns": 0,
            "overlap_rows": None,
            "overlap_percentage_of_test": None,
            "status": "Unable to compare feature overlap"
        }

    train_features = train[common_columns].drop_duplicates()
    test_features = test[common_columns].drop_duplicates()

    # Create comparable row keys
    train_keys = pd.util.hash_pandas_object(
        train_features, index=False
    )

    test_keys = pd.util.hash_pandas_object(
        test_features, index=False
    )

    train_hashes = set(train_keys)
    test_hashes = set(test_keys)

    overlap_hashes = train_hashes.intersection(test_hashes)

    overlap_count = len(overlap_hashes)

    percentage = (
        (overlap_count / len(test_features)) * 100
        if len(test_features) > 0
        else 0
    )

    return {
        "common_feature_columns": len(common_columns),
        "unique_training_feature_rows": int(len(train_features)),
        "unique_test_feature_rows": int(len(test_features)),
        "overlapping_feature_rows": int(overlap_count),
        "overlap_percentage_of_test": round(float(percentage), 6)
    }


def label_distribution(df, label_column):
    """
    Reports target class distribution.
    """

    if label_column is None or label_column not in df.columns:
        return None

    distribution = df[label_column].value_counts(dropna=False)

    result = {}

    for label, count in distribution.items():
        result[str(label)] = {
            "count": int(count),
            "percentage": round(
                (count / len(df)) * 100, 4
            ) if len(df) else 0
        }

    return result


def missing_value_report(df):
    missing = df.isna().sum()

    columns_with_missing = missing[missing > 0]

    return {
        "total_missing_values": int(missing.sum()),
        "columns_with_missing_values": {
            str(col): int(count)
            for col, count in columns_with_missing.items()
        }
    }


def run_audit():

    start_time = time.time()

    section("SENTINELFL DATASET INTEGRITY AUDIT")

    # ------------------------------------------------------
    # 1. LOAD DATASETS
    # ------------------------------------------------------

    train = load_dataset(TRAIN_PATH, "TRAINING DATASET")
    test = load_dataset(TEST_PATH, "INDEPENDENT TEST DATASET")

    # ------------------------------------------------------
    # 2. LABEL DETECTION
    # ------------------------------------------------------

    train_label = detect_label_column(train)
    test_label = detect_label_column(test)

    print("\nDetected label columns:")
    print("Training label:", train_label)
    print("Test label:", test_label)

    if train_label is None or test_label is None:
        raise ValueError(
            "Could not automatically detect the label column. "
            "Check the dataset column names and update "
            "LABEL_CANDIDATES."
        )

    if train_label != test_label:
        raise ValueError(
            "Training and test label columns do not match."
        )

    label_column = train_label

    # ------------------------------------------------------
    # 3. COLUMN COMPATIBILITY
    # ------------------------------------------------------

    section("COLUMN COMPATIBILITY")

    train_only, test_only = normalize_columns(train, test)

    # ------------------------------------------------------
    # 4. DUPLICATE ROW AUDIT
    # ------------------------------------------------------

    section("EXACT DUPLICATE ROW AUDIT")

    train_duplicates = count_duplicate_rows(train)
    test_duplicates = count_duplicate_rows(test)

    print("\nTraining dataset:")
    print(train_duplicates)

    print("\nIndependent test dataset:")
    print(test_duplicates)

    # ------------------------------------------------------
    # 5. FEATURE DUPLICATE AUDIT
    # ------------------------------------------------------

    section("FEATURE DUPLICATE AUDIT")

    train_feature_duplicates = count_feature_duplicates(
        train, label_column
    )

    test_feature_duplicates = count_feature_duplicates(
        test, label_column
    )

    print("\nTraining feature duplicates:")
    print(train_feature_duplicates)

    print("\nTest feature duplicates:")
    print(test_feature_duplicates)

    # ------------------------------------------------------
    # 6. TRAIN / TEST OVERLAP AUDIT
    # ------------------------------------------------------

    section("TRAIN / TEST FEATURE OVERLAP")

    overlap = check_train_test_overlap(
        train, test, label_column
    )

    print(json.dumps(overlap, indent=4))

    # ------------------------------------------------------
    # 7. CLASS DISTRIBUTION
    # ------------------------------------------------------

    section("CLASS DISTRIBUTION")

    train_distribution = label_distribution(
        train, label_column
    )

    test_distribution = label_distribution(
        test, label_column
    )

    print("\nTraining:")
    print(json.dumps(train_distribution, indent=4))

    print("\nTest:")
    print(json.dumps(test_distribution, indent=4))

    # ------------------------------------------------------
    # 8. MISSING VALUE AUDIT
    # ------------------------------------------------------

    section("MISSING VALUE AUDIT")

    train_missing = missing_value_report(train)
    test_missing = missing_value_report(test)

    print("\nTraining:")
    print(json.dumps(train_missing, indent=4))

    print("\nTest:")
    print(json.dumps(test_missing, indent=4))

    # ------------------------------------------------------
    # 9. SAVE AUDIT RESULTS
    # ------------------------------------------------------

    section("SAVING AUDIT RESULTS")

    audit_results = {
        "training_dataset": {
            "rows": int(len(train)),
            "columns": int(len(train.columns)),
            "label_column": label_column,
            "duplicate_report": train_duplicates,
            "feature_duplicate_report": train_feature_duplicates,
            "class_distribution": train_distribution,
            "missing_values": train_missing
        },

        "independent_test_dataset": {
            "rows": int(len(test)),
            "columns": int(len(test.columns)),
            "label_column": label_column,
            "duplicate_report": test_duplicates,
            "feature_duplicate_report": test_feature_duplicates,
            "class_distribution": test_distribution,
            "missing_values": test_missing
        },

        "column_compatibility": {
            "training_only_columns": sorted(
                list(train_only)
            ),
            "test_only_columns": sorted(
                list(test_only)
            )
        },

        "train_test_overlap": overlap,

        "audit_execution_time_seconds": round(
            time.time() - start_time, 4
        )
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w") as f:
        json.dump(
            audit_results,
            f,
            indent=4
        )

    print(f"\nAudit saved to: {OUTPUT_PATH}")

    section("AUDIT COMPLETED")


if __name__ == "__main__":
    run_audit()