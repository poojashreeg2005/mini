
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from security.iot_inference import load_features_and_labels


ROOT = Path(__file__).resolve().parent.parent

TRAIN_PATH = ROOT / "data" / "training_pool.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42


def main():

    print("=" * 65)
    print("SENTINELFL - FEATURE RELATIONSHIP & REDUNDANCY AUDIT")
    print("=" * 65)

    print("\nLoading training dataset...")

    X, y = load_features_and_labels(TRAIN_PATH)

    if "Number" in X.columns:
        X = X.drop(columns=["Number"])

    y = (y == 1).astype(int)

    print(f"Samples: {len(X)}")
    print(f"Features: {X.shape[1]}")

    # Use the same 80/20 stratified split as the feature probe
    train_indices, validation_indices = train_test_split(
        np.arange(len(X)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Correlation audit uses only the training partition
    X_audit = X.iloc[train_indices].copy()
    y_audit = y.iloc[train_indices].copy()

    print(f"Audit samples: {len(X_audit)}")

    # Ensure numeric features
    X_audit = X_audit.apply(pd.to_numeric, errors="coerce")

    # Remove non-finite values from correlations
    X_audit = X_audit.replace([np.inf, -np.inf], np.nan)

    # Feature-feature correlations
    pearson_matrix = X_audit.corr(method="pearson")
    spearman_matrix = X_audit.corr(method="spearman")

    # Feature-label correlations
    label_correlations = []

    for feature in X_audit.columns:

        valid = X_audit[feature].notna() & y_audit.notna()

        if valid.sum() < 2:
            pearson_label = np.nan
            spearman_label = np.nan
        else:
            pearson_label = X_audit.loc[valid, feature].corr(
                y_audit.loc[valid],
                method="pearson"
            )

            spearman_label = X_audit.loc[valid, feature].corr(
                y_audit.loc[valid],
                method="spearman"
            )

        label_correlations.append({
            "feature": feature,
            "pearson_with_label": pearson_label,
            "spearman_with_label": spearman_label,
            "absolute_pearson": abs(pearson_label)
                if pd.notna(pearson_label) else np.nan,
            "absolute_spearman": abs(spearman_label)
                if pd.notna(spearman_label) else np.nan
        })

    label_df = pd.DataFrame(label_correlations)

    label_df = label_df.sort_values(
        "absolute_pearson",
        ascending=False
    )

    # Extract unique feature pairs
    pair_results = []

    features = list(X_audit.columns)

    for i in range(len(features)):

        for j in range(i + 1, len(features)):

            feature_a = features[i]
            feature_b = features[j]

            pearson_value = pearson_matrix.loc[feature_a, feature_b]
            spearman_value = spearman_matrix.loc[feature_a, feature_b]

            pair_results.append({
                "feature_1": feature_a,
                "feature_2": feature_b,
                "pearson_correlation": pearson_value,
                "absolute_pearson": abs(pearson_value),
                "spearman_correlation": spearman_value,
                "absolute_spearman": abs(spearman_value)
            })

    pair_df = pd.DataFrame(pair_results)

    pair_df = pair_df.sort_values(
        "absolute_pearson",
        ascending=False
    )

    # High-correlation pairs
    high_95 = pair_df[
        pair_df["absolute_pearson"] >= 0.95
    ]

    high_90 = pair_df[
        pair_df["absolute_pearson"] >= 0.90
    ]

    # Save results
    pearson_path = RESULTS_DIR / "feature_pearson_matrix.csv"
    spearman_path = RESULTS_DIR / "feature_spearman_matrix.csv"
    label_path = RESULTS_DIR / "feature_label_correlations.csv"
    pair_path = RESULTS_DIR / "feature_pair_correlations.csv"
    high_path = RESULTS_DIR / "high_correlation_pairs.csv"
    summary_path = RESULTS_DIR / "feature_relationship_audit.json"

    pearson_matrix.to_csv(pearson_path)
    spearman_matrix.to_csv(spearman_path)
    label_df.to_csv(label_path, index=False)
    pair_df.to_csv(pair_path, index=False)
    high_95.to_csv(high_path, index=False)

    summary = {
        "samples_audited": int(len(X_audit)),
        "features_audited": int(len(features)),
        "pairs_total": int(len(pair_df)),
        "pairs_above_0_95": int(len(high_95)),
        "pairs_above_0_90": int(len(high_90)),
        "high_correlation_threshold": 0.95,
        "label_correlations": label_df.to_dict(orient="records"),
        "top_feature_pairs": pair_df.head(30).to_dict(orient="records")
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4, default=str)

    print("\n" + "=" * 65)
    print("TOP FEATURES CORRELATED WITH LABEL")
    print("=" * 65)

    print(
        label_df[
            ["feature", "pearson_with_label", "spearman_with_label"]
        ].head(15).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("TOP FEATURE-FEATURE CORRELATIONS")
    print("=" * 65)

    print(
        pair_df[
            [
                "feature_1",
                "feature_2",
                "pearson_correlation",
                "spearman_correlation"
            ]
        ].head(25).to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("HIGH CORRELATION SUMMARY")
    print("=" * 65)

    print(f"Pairs with |Pearson| >= 0.95: {len(high_95)}")
    print(f"Pairs with |Pearson| >= 0.90: {len(high_90)}")

    print("\nStrongly correlated pairs (>= 0.95):")

    if high_95.empty:
        print("No feature pairs exceeded 0.95.")
    else:
        print(
            high_95[
                [
                    "feature_1",
                    "feature_2",
                    "pearson_correlation",
                    "spearman_correlation"
                ]
            ].to_string(index=False)
        )

    print("\nSaved files:")
    print(pearson_path)
    print(spearman_path)
    print(label_path)
    print(pair_path)
    print(high_path)
    print(summary_path)

    print("\nFeature relationship audit completed.")


if __name__ == "__main__":
    main()
