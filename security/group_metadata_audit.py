
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "training_pool.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

POTENTIAL_GROUP_KEYWORDS = [
    "device",
    "source",
    "destination",
    "src",
    "dst",
    "ip",
    "address",
    "flow",
    "capture",
    "session",
    "timestamp",
    "time",
    "attack",
    "category",
    "host",
    "sensor",
    "id"
]


def main():

    print("=" * 70)
    print("SENTINELFL - GROUP & METADATA AUDIT")
    print("=" * 70)

    print("\nLoading raw training dataset...")

    df = pd.read_csv(TRAIN_PATH)

    print(f"\nRows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    print("\n" + "=" * 70)
    print("COLUMN INFORMATION")
    print("=" * 70)

    column_info = []

    for column in df.columns:

        unique_count = int(df[column].nunique(dropna=True))
        missing_count = int(df[column].isna().sum())

        info = {
            "column": column,
            "dtype": str(df[column].dtype),
            "unique_values": unique_count,
            "missing_values": missing_count
        }

        column_info.append(info)

        print(
            f"{column:30} "
            f"dtype={str(df[column].dtype):12} "
            f"unique={unique_count:8} "
            f"missing={missing_count}"
        )

    print("\n" + "=" * 70)
    print("POTENTIAL GROUP / IDENTIFIER COLUMNS")
    print("=" * 70)

    candidate_columns = []

    for column in df.columns:

        column_lower = column.lower()

        if any(keyword in column_lower
               for keyword in POTENTIAL_GROUP_KEYWORDS):

            candidate_columns.append(column)

            print(
                f"\nCandidate: {column}"
                f"\nUnique values: {df[column].nunique(dropna=True)}"
                f"\nData type: {df[column].dtype}"
            )

            print("Sample values:")

            print(
                df[column]
                .dropna()
                .head(10)
                .tolist()
            )

    print("\n" + "=" * 70)
    print("LOW-CARDINALITY COLUMNS")
    print("=" * 70)

    for column in df.columns:

        unique_count = df[column].nunique(dropna=True)

        if unique_count <= 20:

            print(f"\nColumn: {column}")
            print(f"Unique values: {unique_count}")

            print(
                df[column]
                .value_counts(dropna=False)
                .head(20)
                .to_string()
            )

    report = {
        "dataset": str(TRAIN_PATH),
        "rows": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": column_info,
        "candidate_group_columns": candidate_columns
    }

    output_path = RESULTS_DIR / "group_metadata_audit.json"

    with open(output_path, "w") as f:
        json.dump(report, f, indent=4)

    print("\n" + "=" * 70)
    print("AUDIT COMPLETED")
    print("=" * 70)

    print(f"\nSaved report: {output_path}")


if __name__ == "__main__":
    main()
