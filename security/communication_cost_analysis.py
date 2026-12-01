from pathlib import Path
import json
import math
import time
import statistics

import numpy as np
import pandas as pd

from security import federated_engine as fl


# ==========================================================
# SENTINELFL - COMMUNICATION & COMPUTATIONAL COST ANALYSIS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = PROJECT_DIR / "results"

JSON_OUTPUT = RESULT_DIR / "communication_efficiency_results.json"
CSV_OUTPUT = RESULT_DIR / "client_computational_cost.csv"

ROUNDS = 5
LOCAL_EPOCHS = 2
TIMING_REPEATS = 3

RANDOM_SEED = 42


# ==========================================================
# MAIN ANALYSIS
# ==========================================================

def main():

    print("\n============================================")
    print(" SENTINELFL - EFFICIENCY ANALYSIS")
    print("============================================")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------

    print("\nLoading training dataset...")

    X, y = fl.load_dataset(fl.TRAIN_FILE)

    print(f"Training samples: {len(X)}")
    print(f"Feature count: {X.shape[1]}")

    # Normalize using training data
    X, _, mean, std = fl.normalize_data(X, X)

    # ------------------------------------------------------
    # 2. Create simulated client partitions
    # ------------------------------------------------------

    partitions = fl.create_client_partitions(
        X,
        y,
        seed=RANDOM_SEED
    )

    print("\nClient distributions:")

    client_details = []

    for client_id, partition in enumerate(partitions):

        samples = partition["samples"]

        benign = int(np.sum(partition["y"] == 0))
        attacks = int(np.sum(partition["y"] == 1))

        batches_per_epoch = math.ceil(
            samples / fl.BATCH_SIZE
        )

        local_updates_per_round = (
            batches_per_epoch * LOCAL_EPOCHS
        )

        total_updates = (
            local_updates_per_round * ROUNDS
        )

        client_details.append({
            "client": fl.CLIENTS[client_id],
            "samples": samples,
            "benign_samples": benign,
            "attack_samples": attacks,
            "batches_per_epoch": batches_per_epoch,
            "local_updates_per_round": local_updates_per_round,
            "total_updates_5_rounds": total_updates
        })

        print(
            f"{fl.CLIENTS[client_id]} | "
            f"Samples: {samples} | "
            f"Benign: {benign} | "
            f"Attacks: {attacks} | "
            f"Updates/round: {local_updates_per_round}"
        )

    # ------------------------------------------------------
    # 3. Initialize model and calculate parameter count
    # ------------------------------------------------------

    model = fl.initialize_model(
        input_size=X.shape[1],
        seed=RANDOM_SEED
    )

    parameter_count = sum(
        array.size
        for array in model.values()
    )

    parameter_bytes = sum(
        array.nbytes
        for array in model.values()
    )

    parameter_kib = parameter_bytes / 1024

    parameter_mib = parameter_bytes / (1024 ** 2)

    print("\nModel complexity:")

    print(f"Parameter count: {parameter_count}")
    print(f"Model payload: {parameter_bytes} bytes")
    print(f"Model payload: {parameter_kib:.4f} KiB")
    print(f"Model payload: {parameter_mib:.6f} MiB")

    # ------------------------------------------------------
    # 4. Communication cost
    # ------------------------------------------------------

    client_count = len(partitions)

    uploads_per_round = client_count
    downloads_per_round = client_count

    upload_per_round = (
        parameter_bytes * uploads_per_round
    )

    download_per_round = (
        parameter_bytes * downloads_per_round
    )

    total_upload = (
        upload_per_round * ROUNDS
    )

    total_download = (
        download_per_round * ROUNDS
    )

    total_communication = (
        total_upload + total_download
    )

    print("\nCommunication cost:")

    print(
        f"Upload per round: "
        f"{upload_per_round:,} bytes"
    )

    print(
        f"Download per round: "
        f"{download_per_round:,} bytes"
    )

    print(
        f"Total upload: "
        f"{total_upload:,} bytes"
    )

    print(
        f"Total download: "
        f"{total_download:,} bytes"
    )

    print(
        f"Total communication: "
        f"{total_communication:,} bytes"
    )

    print(
        f"Total communication: "
        f"{total_communication / 1024:.4f} KiB"
    )

    # ------------------------------------------------------
    # 5. Computational benchmark
    # ------------------------------------------------------

    print("\nBenchmarking local client training...")
    print(f"Timing repetitions: {TIMING_REPEATS}")

    benchmark_results = []

    total_client_updates = 0

    for client_id, partition in enumerate(partitions):

        client_name = fl.CLIENTS[client_id]

        X_client = partition["X"]
        y_client = partition["y"]

        samples = partition["samples"]

        batches_per_epoch = math.ceil(
            samples / fl.BATCH_SIZE
        )

        updates_per_round = (
            batches_per_epoch * LOCAL_EPOCHS
        )

        updates_all_rounds = (
            updates_per_round * ROUNDS
        )

        total_client_updates += updates_all_rounds

        times = []

        for repetition in range(TIMING_REPEATS):

            benchmark_model = fl.initialize_model(
                input_size=X.shape[1],
                seed=RANDOM_SEED
            )

            start = time.perf_counter()

            fl.train_local_model(
                global_model=benchmark_model,
                X=X_client,
                y=y_client,
                epochs=LOCAL_EPOCHS,
                seed=(
                    RANDOM_SEED
                    + client_id
                    + repetition
                )
            )

            elapsed = time.perf_counter() - start

            times.append(elapsed)

        median_time = statistics.median(times)

        average_time = statistics.mean(times)

        benchmark_results.append({
            "client": client_name,
            "samples": samples,
            "batches_per_epoch": batches_per_epoch,
            "local_updates_per_round": updates_per_round,
            "total_updates_5_rounds": updates_all_rounds,
            "timing_repetitions": TIMING_REPEATS,
            "times_seconds": times,
            "median_local_training_time_seconds": round(
                median_time, 6
            ),
            "average_local_training_time_seconds": round(
                average_time, 6
            ),
            "estimated_5_round_training_time_seconds": round(
                median_time * ROUNDS, 6
            )
        })

        print(
            f"{client_name} | "
            f"Median local time: {median_time:.4f}s | "
            f"Updates/round: {updates_per_round}"
        )

    # ------------------------------------------------------
    # 6. Estimated sequential training workload
    # ------------------------------------------------------

    estimated_round_time = sum(
        item["median_local_training_time_seconds"]
        for item in benchmark_results
    )

    estimated_total_training_time = (
        estimated_round_time * ROUNDS
    )

    print("\nEstimated computational workload:")

    print(
        f"Total local updates per round: "
        f"{sum(item['local_updates_per_round'] for item in benchmark_results):,}"
    )

    print(
        f"Total local updates over all rounds: "
        f"{total_client_updates:,}"
    )

    print(
        f"Estimated sequential round time: "
        f"{estimated_round_time:.4f}s"
    )

    print(
        f"Estimated 5-round training time: "
        f"{estimated_total_training_time:.4f}s"
    )

    # ------------------------------------------------------
    # 7. Save client benchmark CSV
    # ------------------------------------------------------

    benchmark_df = pd.DataFrame(benchmark_results)

    benchmark_df.to_csv(
        CSV_OUTPUT,
        index=False
    )

    # ------------------------------------------------------
    # 8. Save JSON report
    # ------------------------------------------------------

    results = {
        "project": "SentinelFL",
        "analysis": "Communication and computational cost",
        "model": "NumPy Neural Network",
        "algorithm": "Federated Averaging (FedAvg)",

        "configuration": {
            "features": int(X.shape[1]),
            "hidden_size": fl.HIDDEN_SIZE,
            "clients": client_count,
            "rounds": ROUNDS,
            "local_epochs": LOCAL_EPOCHS,
            "batch_size": fl.BATCH_SIZE,
            "parameter_dtype": str(
                next(iter(model.values())).dtype
            )
        },

        "model_complexity": {
            "trainable_parameters": int(parameter_count),
            "model_payload_bytes": int(parameter_bytes),
            "model_payload_kib": round(parameter_kib, 6),
            "model_payload_mib": round(parameter_mib, 8)
        },

        "communication_cost": {
            "upload_per_round_bytes": int(upload_per_round),
            "download_per_round_bytes": int(download_per_round),
            "total_upload_bytes": int(total_upload),
            "total_download_bytes": int(total_download),
            "total_communication_bytes": int(total_communication),
            "total_communication_kib": round(
                total_communication / 1024, 6
            ),
            "rounds": ROUNDS,
            "clients": client_count,
            "note": (
                "Estimated model parameter transfer only. "
                "Network protocol overhead and real network "
                "transmission are not measured."
            )
        },

        "computation": {
            "total_local_updates": int(total_client_updates),
            "estimated_sequential_round_time_seconds": round(
                estimated_round_time, 6
            ),
            "estimated_5_round_training_time_seconds": round(
                estimated_total_training_time, 6
            ),
            "timing_repetitions": TIMING_REPEATS,
            "note": (
                "Training times are local benchmarks. "
                "Estimated total time assumes the same client "
                "training cost repeats each round."
            )
        },

        "clients": client_details,
        "client_timing_benchmarks": benchmark_results
    }

    with open(JSON_OUTPUT, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ------------------------------------------------------
    # 9. Final summary
    # ------------------------------------------------------

    print("\n============================================")
    print(" EFFICIENCY ANALYSIS COMPLETED")
    print("============================================")

    print(f"Parameters: {parameter_count:,}")
    print(f"Model payload: {parameter_bytes:,} bytes")

    print(
        f"Total upload: "
        f"{total_upload:,} bytes"
    )

    print(
        f"Total download: "
        f"{total_download:,} bytes"
    )

    print(
        f"Total communication: "
        f"{total_communication:,} bytes "
        f"({total_communication / 1024:.2f} KiB)"
    )

    print(
        f"Estimated 5-round training time: "
        f"{estimated_total_training_time:.4f}s"
    )

    print(f"\nJSON saved: {JSON_OUTPUT}")
    print(f"CSV saved: {CSV_OUTPUT}")


# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":
    main()