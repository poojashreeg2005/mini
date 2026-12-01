
from pathlib import Path
import json

# ==========================================================
# SENTINELFL - FINAL MODEL COMPARISON
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = PROJECT_DIR / "results"

RF_FILE = RESULT_DIR / "model_comparison.json"
NN_FILE = RESULT_DIR / "centralized_nn_results.json"
FL_FILE = RESULT_DIR / "federated_results.json"

OUTPUT_FILE = RESULT_DIR / "final_comparison.json"


# ==========================================================
# HELPERS
# ==========================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing result file: {path}")

    with open(path, "r") as file:
        return json.load(file)


def find_metrics(data):

    if not isinstance(data, dict):
        return None

    # Direct metrics
    if "accuracy" in data and "f1_score" in data:
        return data

    # Common nested metrics locations
    for key in [
        "final_metrics",
        "metrics",
        "centralized_rf",
        "centralized",
        "federated_nn",
        "federated"
    ]:

        value = data.get(key)

        if isinstance(value, dict):

            found = find_metrics(value)

            if found is not None:
                return found

    # Search other nested dictionaries
    for value in data.values():

        if isinstance(value, dict):

            found = find_metrics(value)

            if found is not None:
                return found

    return None


def extract_metrics(data, model_name):

    metrics = find_metrics(data)

    if metrics is None:
        raise ValueError(
            f"Could not locate metrics for {model_name}"
        )

    return {
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1_score": metrics.get("f1_score"),
        "specificity": metrics.get("specificity"),
        "false_positive_rate": metrics.get("false_positive_rate"),
        "false_negative_rate": metrics.get("false_negative_rate"),
        "training_time_seconds": (
            data.get("training_time_seconds")
            or data.get("training_time")
            or data.get("total_training_time_seconds")
        )
    }


# ==========================================================
# MAIN COMPARISON
# ==========================================================

def main():

    print("\n======================================")
    print(" SENTINELFL FINAL MODEL COMPARISON")
    print("======================================")

    rf_data = load_json(RF_FILE)
    nn_data = load_json(NN_FILE)
    fl_data = load_json(FL_FILE)

    rf_metrics = extract_metrics(
        rf_data,
        "Centralized Random Forest"
    )

    nn_metrics = extract_metrics(
        nn_data,
        "Centralized Neural Network"
    )

    fl_metrics = extract_metrics(
        fl_data,
        "Federated Neural Network"
    )

    models = {
        "Centralized Random Forest": rf_metrics,
        "Centralized Neural Network": nn_metrics,
        "Federated Neural Network": fl_metrics
    }

    print("\nMODEL METRICS\n")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate",
        "false_negative_rate"
    ]

    for model_name, metrics in models.items():

        print(f"\n{model_name}")

        for metric in metric_names:

            value = metrics.get(metric)

            if value is not None:
                print(f"{metric}: {value}%")

        print(
            f"Training time: "
            f"{metrics.get('training_time_seconds')} seconds"
        )

    # Compare centralized NN vs federated NN
    differences = {}

    for metric in metric_names:

        centralized_value = nn_metrics.get(metric)
        federated_value = fl_metrics.get(metric)

        if (
            centralized_value is not None
            and federated_value is not None
        ):

            differences[metric] = round(
                federated_value - centralized_value,
                6
            )

    print("\nFEDERATED NN MINUS CENTRALIZED NN")
    print("(Negative means federated NN is lower)\n")

    for metric, difference in differences.items():

        print(f"{metric}: {difference}")

    comparison = {
        "status": "success",
        "models": models,
        "federated_minus_centralized_nn": differences,
        "interpretation": {
            "comparison": "Federated Neural Network vs Centralized Neural Network",
            "note": (
                "Both neural networks use the same architecture. "
                "Federated training uses simulated non-IID clients."
            )
        }
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:

        json.dump(
            comparison,
            file,
            indent=4
        )

    print("\n======================================")
    print(" COMPARISON COMPLETED")
    print("======================================")

    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
