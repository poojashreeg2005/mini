import json
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score


BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "training_pool.csv"
RESULTS_DIR = BASE_DIR / "results"

FEATURE = "Number"
LABEL = "Label"


def main():

    print("=" * 65)
    print(" SENTINELFL - NUMBER FEATURE INVESTIGATION")
    print("=" * 65)

    df = pd.read_csv(TRAIN_PATH, low_memory=False)

    # Convert to numeric and handle invalid values for this analysis only
    df[FEATURE] = pd.to_numeric(df[FEATURE], errors="coerce")
    df[LABEL] = pd.to_numeric(df[LABEL], errors="coerce")

    df[FEATURE] = df[FEATURE].replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(subset=[FEATURE, LABEL])

    # --------------------------------------------------
    # 1. BASIC FEATURE INFORMATION
    # --------------------------------------------------

    print("\n1. BASIC INFORMATION")

    print("Samples:", len(df))
    print("Unique Number values:", df[FEATURE].nunique())
    print("Minimum:", df[FEATURE].min())
    print("Maximum:", df[FEATURE].max())

    print("\nOverall statistics:")
    print(df[FEATURE].describe().to_string())

    # --------------------------------------------------
    # 2. STATISTICS PER CLASS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("2. NUMBER FEATURE DISTRIBUTION BY CLASS")
    print("=" * 65)

    class_stats = df.groupby(LABEL)[FEATURE].agg(
        [
            "count",
            "mean",
            "std",
            "min",
            "median",
            "max"
        ]
    )

    print(class_stats.to_string())

    # Percentiles per class
    percentile_values = [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]

    percentile_report = {}

    for class_value in sorted(df[LABEL].unique()):

        class_data = df.loc[
            df[LABEL] == class_value, FEATURE
        ]

        percentile_report[str(class_value)] = {
            str(p): float(
                np.percentile(class_data, p)
            )
            for p in percentile_values
        }

    print("\nPercentile comparison:")
    print(json.dumps(percentile_report, indent=4))

    # --------------------------------------------------
    # 3. RANGE OVERLAP
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("3. CLASS RANGE OVERLAP")
    print("=" * 65)

    normal = df.loc[df[LABEL] == 0, FEATURE]
    attack = df.loc[df[LABEL] == 1, FEATURE]

    normal_min = float(normal.min())
    normal_max = float(normal.max())

    attack_min = float(attack.min())
    attack_max = float(attack.max())

    overlap_start = max(normal_min, attack_min)
    overlap_end = min(normal_max, attack_max)

    overlap_exists = overlap_start <= overlap_end

    print(f"Normal range: {normal_min} to {normal_max}")
    print(f"Attack range: {attack_min} to {attack_max}")

    print("Ranges overlap:", overlap_exists)

    if overlap_exists:

        print(
            "Overlap interval:",
            overlap_start,
            "to",
            overlap_end
        )

    # --------------------------------------------------
    # 4. SIMPLE THRESHOLD TEST
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("4. SIMPLE THRESHOLD PREDICTION TEST")
    print("=" * 65)

    x = df[FEATURE].to_numpy()
    y = df[LABEL].astype(int).to_numpy()

    unique_values = np.unique(x)

    if len(unique_values) <= 1000:

        thresholds = (
            unique_values[:-1] + unique_values[1:]
        ) / 2

    else:

        thresholds = np.unique(
            np.quantile(
                x,
                np.linspace(0.01, 0.99, 500)
            )
        )

    best_result = None

    for threshold in thresholds:

        # Rule A: larger Number means attack
        pred_a = (x > threshold).astype(int)

        # Rule B: smaller Number means attack
        pred_b = (x <= threshold).astype(int)

        for direction, prediction in [
            ("Number > threshold => Attack", pred_a),
            ("Number <= threshold => Attack", pred_b)
        ]:

            accuracy = accuracy_score(y, prediction)

            balanced_accuracy = balanced_accuracy_score(
                y, prediction
            )

            result = {
                "threshold": float(threshold),
                "rule": direction,
                "accuracy": float(accuracy),
                "balanced_accuracy": float(
                    balanced_accuracy
                )
            }

            if (
                best_result is None
                or result["balanced_accuracy"]
                > best_result["balanced_accuracy"]
            ):

                best_result = result

    print("\nBest single-threshold result:")

    print(json.dumps(best_result, indent=4))

    # --------------------------------------------------
    # 5. CLEAN CORRELATION
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("5. CLEANED CORRELATION")
    print("=" * 65)

    correlation = df[FEATURE].corr(df[LABEL])

    print(
        f"Correlation after removing invalid values: "
        f"{correlation:.8f}"
    )

    # --------------------------------------------------
    # 6. SAMPLE VALUES BY CLASS
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("6. SAMPLE RECORDS")
    print("=" * 65)

    print("\nNormal samples:")
    print(
        df.loc[df[LABEL] == 0, [FEATURE, LABEL]]
        .head(10)
        .to_string(index=False)
    )

    print("\nAttack samples:")
    print(
        df.loc[df[LABEL] == 1, [FEATURE, LABEL]]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------------------
    # 7. SAVE RESULTS
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "feature": FEATURE,
        "samples_analyzed": int(len(df)),
        "unique_values": int(df[FEATURE].nunique()),
        "normal_statistics": {
            "min": normal_min,
            "max": normal_max,
            "mean": float(normal.mean()),
            "median": float(normal.median())
        },
        "attack_statistics": {
            "min": attack_min,
            "max": attack_max,
            "mean": float(attack.mean()),
            "median": float(attack.median())
        },
        "percentiles": percentile_report,
        "ranges_overlap": bool(overlap_exists),
        "overlap_interval": (
            [float(overlap_start), float(overlap_end)]
            if overlap_exists else None
        ),
        "best_threshold_test": best_result,
        "cleaned_correlation_with_label": float(
            correlation
        )
    }

    report_path = RESULTS_DIR / "number_feature_investigation.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=4)

    # Save class-wise values for further analysis
    df[[FEATURE, LABEL]].to_csv(
        RESULTS_DIR / "number_feature_values.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print(" INVESTIGATION COMPLETE")
    print("=" * 65)

    print("JSON report:", report_path)
    print(
        "Feature values CSV:",
        RESULTS_DIR / "number_feature_values.csv"
    )


if __name__ == "__main__":
    main()