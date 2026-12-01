import json
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.feature_selection import mutual_info_classif


# ==========================================================
# SENTINELFL FEATURE LEAKAGE INVESTIGATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "training_pool.csv"
TEST_PATH = BASE_DIR / "data" / "independent_test.csv"

RESULTS_DIR = BASE_DIR / "results"

LABEL_COLUMN = "Label"

CORRELATION_WARNING_THRESHOLD = 0.95


def section(title):
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def main():

    start_time = time.time()

    section("SENTINELFL FEATURE LEAKAGE INVESTIGATION")

    # ------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------

    train = pd.read_csv(TRAIN_PATH, low_memory=False)
    test = pd.read_csv(TEST_PATH, low_memory=False)

    print(f"Training samples: {len(train):,}")
    print(f"Test samples: {len(test):,}")

    if LABEL_COLUMN not in train.columns:
        raise ValueError(f"Label column {LABEL_COLUMN} not found")

    if LABEL_COLUMN not in test.columns:
        raise ValueError(f"Label column {LABEL_COLUMN} not found in test")

    # ------------------------------------------------------
    # 2. PREPARE NUMERIC FEATURES
    # ------------------------------------------------------

    X_train = train.drop(columns=[LABEL_COLUMN])
    y_train = train[LABEL_COLUMN]

    X_test = test.drop(columns=[LABEL_COLUMN])
    y_test = test[LABEL_COLUMN]

    # Convert numeric columns only
    X_train = X_train.select_dtypes(include=np.number)
    X_test = X_test.select_dtypes(include=np.number)

    # Keep common numeric columns
    common_features = [
        col for col in X_train.columns
        if col in X_test.columns
    ]

    X_train = X_train[common_features].copy()
    X_test = X_test[common_features].copy()

    print(f"\nNumeric features analyzed: {len(common_features)}")

    # ------------------------------------------------------
    # 3. MISSING / INFINITE VALUE INVESTIGATION
    # ------------------------------------------------------

    section("MISSING AND INFINITE VALUE CHECK")

    missing_report = {}

    for col in common_features:

        missing_train = int(X_train[col].isna().sum())
        missing_test = int(X_test[col].isna().sum())

        infinite_train = int(
            np.isinf(X_train[col]).sum()
        )

        infinite_test = int(
            np.isinf(X_test[col]).sum()
        )

        if any([
            missing_train,
            missing_test,
            infinite_train,
            infinite_test
        ]):

            missing_report[col] = {
                "missing_train": missing_train,
                "missing_test": missing_test,
                "infinite_train": infinite_train,
                "infinite_test": infinite_test
            }

    print(json.dumps(missing_report, indent=4))

    # ------------------------------------------------------
    # 4. CONSTANT AND LOW-VARIANCE FEATURES
    # ------------------------------------------------------

    section("CONSTANT / LOW-VARIANCE FEATURES")

    feature_variance = X_train.var()

    constant_features = [
        col for col in common_features
        if X_train[col].nunique(dropna=True) <= 1
    ]

    low_variance_features = [
        col for col in common_features
        if feature_variance[col] < 1e-8
        and col not in constant_features
    ]

    print("\nConstant features:")
    print(constant_features)

    print("\nNear-zero variance features:")
    print(low_variance_features)

    # ------------------------------------------------------
    # 5. FEATURE-TARGET CORRELATION
    # ------------------------------------------------------

    section("FEATURE-TARGET CORRELATION")

    correlations = []

    numeric_y = pd.to_numeric(y_train, errors="coerce")

    for col in common_features:

        numeric_feature = pd.to_numeric(
            X_train[col],
            errors="coerce"
        )

        valid = (
            numeric_feature.notna()
            & numeric_y.notna()
        )

        if valid.sum() < 2:
            continue

        corr = numeric_feature[valid].corr(
            numeric_y[valid]
        )

        if pd.isna(corr):
            continue

        correlations.append({
            "feature": col,
            "correlation_with_label": float(corr),
            "absolute_correlation": float(abs(corr))
        })

    correlations = sorted(
        correlations,
        key=lambda x: x["absolute_correlation"],
        reverse=True
    )

    print("\nTop 15 features correlated with target:")

    for item in correlations[:15]:

        print(
            f"{item['feature']:35s} "
            f"corr={item['correlation_with_label']:.6f}"
        )

    suspicious_correlations = [
        item for item in correlations
        if item["absolute_correlation"]
        >= CORRELATION_WARNING_THRESHOLD
    ]

    print("\nHigh correlation warnings:")

    if suspicious_correlations:

        for item in suspicious_correlations:

            print(
                f"WARNING: {item['feature']} "
                f"(correlation: "
                f"{item['correlation_with_label']:.6f})"
            )

    else:

        print("No features exceeded the warning threshold.")

    # ------------------------------------------------------
    # 6. MUTUAL INFORMATION
    # ------------------------------------------------------

    section("MUTUAL INFORMATION ANALYSIS")

    # Fill NaN temporarily for this diagnostic only.
    # Does not modify source datasets.
    X_mi = X_train.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_mi = X_mi.fillna(
        X_mi.median()
    )

    mi_values = mutual_info_classif(
        X_mi,
        numeric_y.astype(int),
        random_state=42
    )

    mutual_information = []

    for col, value in zip(
        common_features,
        mi_values
    ):

        mutual_information.append({
            "feature": col,
            "mutual_information": float(value)
        })

    mutual_information.sort(
        key=lambda x: x["mutual_information"],
        reverse=True
    )

    print("\nTop 15 features by mutual information:")

    for item in mutual_information[:15]:

        print(
            f"{item['feature']:35s} "
            f"MI={item['mutual_information']:.6f}"
        )

    # ------------------------------------------------------
    # 7. FEATURE SEPARATION CHECK
    # ------------------------------------------------------

    section("CLASS SEPARATION CHECK")

    separation_results = []

    for col in common_features:

        benign = X_train.loc[
            numeric_y == 0, col
        ].dropna()

        attack = X_train.loc[
            numeric_y == 1, col
        ].dropna()

        if len(benign) == 0 or len(attack) == 0:
            continue

        benign_min = float(benign.min())
        benign_max = float(benign.max())

        attack_min = float(attack.min())
        attack_max = float(attack.max())

        perfectly_separated = (
            benign_max < attack_min
            or attack_max < benign_min
        )

        separation_results.append({
            "feature": col,
            "benign_min": benign_min,
            "benign_max": benign_max,
            "attack_min": attack_min,
            "attack_max": attack_max,
            "perfect_class_range_separation": bool(
                perfectly_separated
            )
        })

    perfectly_separated_features = [
        item for item in separation_results
        if item["perfect_class_range_separation"]
    ]

    print("\nFeatures with completely non-overlapping class ranges:")

    if perfectly_separated_features:

        for item in perfectly_separated_features:

            print(
                f"WARNING: {item['feature']} | "
                f"Normal range: "
                f"{item['benign_min']} to {item['benign_max']} | "
                f"Attack range: "
                f"{item['attack_min']} to {item['attack_max']}"
            )

    else:

        print("No features with completely separated class ranges.")

    # ------------------------------------------------------
    # 8. SAVE REPORT
    # ------------------------------------------------------

    section("SAVE FEATURE INVESTIGATION REPORT")

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "dataset": {
            "training_samples": int(len(train)),
            "test_samples": int(len(test)),
            "feature_count": int(len(common_features))
        },

        "missing_and_infinite_values": missing_report,

        "constant_features": constant_features,

        "low_variance_features": low_variance_features,

        "feature_target_correlations": correlations,

        "high_correlation_warnings": suspicious_correlations,

        "mutual_information": mutual_information,

        "class_separation": separation_results,

        "perfectly_separated_features": (
            perfectly_separated_features
        ),

        "execution_time_seconds": round(
            time.time() - start_time,
            4
        )
    }

    report_path = RESULTS_DIR / "feature_leakage_audit.json"

    with open(report_path, "w") as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Save ranked feature report for easier inspection
    correlation_df = pd.DataFrame(correlations)

    correlation_path = (
        RESULTS_DIR / "feature_correlation_report.csv"
    )

    correlation_df.to_csv(
        correlation_path,
        index=False
    )

    section("INVESTIGATION COMPLETED")

    print(f"JSON report: {report_path}")
    print(f"Correlation CSV: {correlation_path}")


if __name__ == "__main__":
    main()