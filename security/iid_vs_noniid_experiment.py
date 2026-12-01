
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from security import federated_engine as fl


# ==========================================================
# SENTINELFL - IID vs NON-IID FEDERATED LEARNING
# Controlled comparison using the same validation split
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = ROOT / "data" / "training_pool.csv"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

JSON_FILE = RESULTS_DIR / "iid_vs_noniid_results.json"
CSV_FILE = RESULTS_DIR / "iid_vs_noniid_round_results.csv"

SEED = 42

CLIENT_COUNT = 5
ROUNDS = 5
LOCAL_EPOCHS = 2


# ==========================================================
# IID CLIENT PARTITIONING
# ==========================================================

def create_iid_partitions(X, y, seed=SEED):

    rng = np.random.default_rng(seed)

    client_indices = [[] for _ in range(CLIENT_COUNT)]

    # Distribute each class approximately equally among clients
    for class_label in [0, 1]:

        class_indices = np.where(y == class_label)[0]

        rng.shuffle(class_indices)

        splits = np.array_split(class_indices, CLIENT_COUNT)

        for client_id, split in enumerate(splits):

            client_indices[client_id].extend(
                split.tolist()
            )

    partitions = []

    for indices in client_indices:

        rng.shuffle(indices)

        partitions.append({
            "X": X[indices],
            "y": y[indices],
            "samples": len(indices)
        })

    return partitions


# ==========================================================
# CLIENT DISTRIBUTION SUMMARY
# ==========================================================

def print_client_distribution(name, partitions):

    print(f"\n{name} CLIENT DISTRIBUTION")
    print("-" * 65)

    for i, partition in enumerate(partitions):

        y_client = partition["y"]

        benign = int(np.sum(y_client == 0))
        attacks = int(np.sum(y_client == 1))

        benign_pct = (
            benign / len(y_client) * 100
            if len(y_client) > 0 else 0
        )

        attack_pct = (
            attacks / len(y_client) * 100
            if len(y_client) > 0 else 0
        )

        print(
            f"Client {i + 1} | "
            f"Samples: {len(y_client):6} | "
            f"Benign: {benign:6} ({benign_pct:5.1f}%) | "
            f"Attack: {attacks:6} ({attack_pct:5.1f}%)"
        )


# ==========================================================
# RUN ONE FEDERATED EXPERIMENT
# ==========================================================

def run_experiment(
    experiment_name,
    partitions,
    X_val,
    y_val
):

    print("\n" + "=" * 70)
    print(f"RUNNING: {experiment_name}")
    print("=" * 70)

    global_model = fl.initialize_model(
        input_size=X_val.shape[1],
        seed=SEED
    )

    history = []

    experiment_start = time.time()

    for round_number in range(1, ROUNDS + 1):

        print(
            f"\nRound {round_number}/{ROUNDS}"
        )

        local_models = []
        client_sizes = []

        round_start = time.time()

        # Local training on each client
        for client_id, partition in enumerate(partitions):

            client_seed = (
                SEED
                + round_number * CLIENT_COUNT
                + client_id
            )

            local_model = fl.train_local_model(
                global_model=global_model,
                X=partition["X"],
                y=partition["y"],
                epochs=LOCAL_EPOCHS,
                learning_rate=fl.LEARNING_RATE,
                batch_size=fl.BATCH_SIZE,
                seed=client_seed
            )

            local_models.append(local_model)

            client_sizes.append(
                partition["samples"]
            )

        # Federated aggregation
        global_model = fl.aggregate_models(
            local_models,
            client_sizes
        )

        # Evaluate only on validation data
        metrics = fl.evaluate_model(
            global_model,
            X_val,
            y_val
        )

        round_time = time.time() - round_start

        round_result = {
            "experiment": experiment_name,
            "round": round_number,
            **metrics,
            "round_time_seconds": round(round_time)
        }

        history.append(round_result)

        print(
            f"Accuracy: {metrics['accuracy']:.4f}% | "
            f"F1: {metrics['f1_score']:.4f}% | "
            f"FPR: {metrics['false_positive_rate']:.4f}% | "
            f"FNR: {metrics['false_negative_rate']:.4f}% | "
            f"Loss: {metrics['loss']:.6f} | "
            f"Time: {round_time:.2f}s"
        )

    total_time = time.time() - experiment_start

    final_metrics = history[-1]

    summary = {
        "experiment": experiment_name,
        "client_count": CLIENT_COUNT,
        "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS,
        "validation_samples": len(y_val),
        "final_metrics": final_metrics,
        "total_training_time_seconds": round(
            total_time, 4
        ),
        "history": history
    }

    print("\nExperiment completed.")
    print(
        f"Final accuracy: {final_metrics['accuracy']:.4f}%"
    )
    print(
        f"Final F1: {final_metrics['f1_score']:.4f}%"
    )
    print(
        f"Total time: {total_time:.2f}s"
    )

    return summary


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("SENTINELFL - IID vs NON-IID EXPERIMENT")
    print("=" * 70)

    # ------------------------------------------------------
    # Load data
    # ------------------------------------------------------

    print("\nLoading training dataset...")

    X, y = fl.load_dataset(TRAIN_FILE)

    print(f"Total samples: {len(X)}")
    print(f"Total features: {X.shape[1]}")

    # ------------------------------------------------------
    # Create one common stratified validation split
    # ------------------------------------------------------

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    print("\nData split:")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")

    # ------------------------------------------------------
    # Normalize using training partition only
    # ------------------------------------------------------

    X_train, X_val, mean, std = fl.normalize_data(
        X_train,
        X_val
    )

    # ------------------------------------------------------
    # Create IID and Non-IID partitions from the SAME
    # training data
    # ------------------------------------------------------

    print("\nCreating IID partitions...")

    iid_partitions = create_iid_partitions(
        X_train,
        y_train,
        seed=SEED
    )

    print("\nCreating Non-IID partitions...")

    noniid_partitions = fl.create_client_partitions(
        X_train,
        y_train,
        seed=SEED
    )

    # ------------------------------------------------------
    # Display client distributions
    # ------------------------------------------------------

    print_client_distribution(
        "IID",
        iid_partitions
    )

    print_client_distribution(
        "Non-IID",
        noniid_partitions
    )

    # ------------------------------------------------------
    # Run IID experiment
    # ------------------------------------------------------

    iid_results = run_experiment(
        experiment_name="IID_FedAvg",
        partitions=iid_partitions,
        X_val=X_val,
        y_val=y_val
    )

    # ------------------------------------------------------
    # Run Non-IID experiment
    # ------------------------------------------------------

    noniid_results = run_experiment(
        experiment_name="NonIID_FedAvg",
        partitions=noniid_partitions,
        X_val=X_val,
        y_val=y_val
    )

    # ------------------------------------------------------
    # Final comparison
    # ------------------------------------------------------

    iid_final = iid_results["final_metrics"]
    noniid_final = noniid_results["final_metrics"]

    comparison = {
        "accuracy_difference": round(
            iid_final["accuracy"]
            - noniid_final["accuracy"],
            4
        ),

        "f1_difference": round(
            iid_final["f1_score"]
            - noniid_final["f1_score"],
            4
        ),

        "loss_difference": round(
            iid_final["loss"]
            - noniid_final["loss"],
            6
        )
    }

    results = {
        "experiment": "IID_vs_NonIID_Federated_Learning",
        "seed": SEED,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "feature_count": X_train.shape[1],
        "client_count": CLIENT_COUNT,
        "rounds": ROUNDS,
        "local_epochs": LOCAL_EPOCHS,

        "iid": iid_results,
        "noniid": noniid_results,

        "comparison": comparison
    }

    # ------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------

    with open(JSON_FILE, "w") as f:

        json.dump(
            results,
            f,
            indent=4
        )

    # ------------------------------------------------------
    # Save round-wise CSV
    # ------------------------------------------------------

    combined_history = (
        iid_results["history"]
        + noniid_results["history"]
    )

    history_df = pd.DataFrame(
        combined_history
    )

    history_df.to_csv(
        CSV_FILE,
        index=False
    )

    # ------------------------------------------------------
    # Display summary
    # ------------------------------------------------------

    print("\n" + "=" * 70)
    print("IID vs NON-IID FINAL COMPARISON")
    print("=" * 70)

    print(
        f"{'Metric':<25}"
        f"{'IID':>15}"
        f"{'Non-IID':>15}"
    )

    print("-" * 55)

    metrics_to_compare = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "loss"
    ]

    for metric in metrics_to_compare:

        iid_value = iid_final[metric]
        noniid_value = noniid_final[metric]

        print(
            f"{metric:<25}"
            f"{iid_value:>15}"
            f"{noniid_value:>15}"
        )

    print("\nIID - Non-IID Differences:")
    print(comparison)

    print("\nSaved results:")
    print(JSON_FILE)
    print(CSV_FILE)

    print("\nIID vs Non-IID experiment completed.")


if __name__ == "__main__":
    main()
