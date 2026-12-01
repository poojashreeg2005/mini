
"""
SentinelFL - Federated Defense Integration Test

Uses the actual federated engine to:
1. Load the real dataset
2. Create the real client partitions
3. Train local client models
4. Extract model updates
5. Evaluate updates using ClientDefense
6. Filter rejected updates
7. Aggregate accepted clients only
8. Evaluate the defended global model

This test does not overwrite the original model or results.
"""

from pathlib import Path
import sys

import numpy as np

# Ensure project root is importable when running this file directly.
PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from security import federated_engine as fe
from security.client_defense import ClientDefense


# ==========================================================
# MODEL UPDATE UTILITIES
# ==========================================================

PARAMETER_KEYS = ["W1", "b1", "W2", "b2"]


def model_to_vector(model):
    """Flatten model parameters into a single numeric vector."""

    return np.concatenate([
        np.asarray(model[key], dtype=np.float64).ravel()
        for key in PARAMETER_KEYS
    ])


def calculate_model_update(global_model, local_model):
    """Calculate local_model - global_model."""

    return np.concatenate([
        (
            np.asarray(local_model[key], dtype=np.float64)
            - np.asarray(global_model[key], dtype=np.float64)
        ).ravel()
        for key in PARAMETER_KEYS
    ])


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ==========================================================
# INTEGRATION TEST
# ==========================================================

def run_integration_test(rounds=1, local_epochs=2):

    print_section("SENTINELFL DEFENSE INTEGRATION TEST")

    defense = ClientDefense(
        max_update_norm=50.0,
        max_deviation=30.0,
        min_trust=30.0,
        quarantine_threshold=2,
    )

    # ------------------------------------------------------
    # LOAD REAL DATA
    # ------------------------------------------------------

    print_section("1. LOADING DATA")

    X_train, y_train = fe.load_dataset(fe.TRAIN_FILE)
    X_test, y_test = fe.load_dataset(fe.TEST_FILE)

    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))
    print("Features:", X_train.shape[1])

    # ------------------------------------------------------
    # NORMALIZATION
    # ------------------------------------------------------

    print_section("2. NORMALIZATION")

    X_train, X_test, mean, std = fe.normalize_data(
        X_train,
        X_test
    )

    # ------------------------------------------------------
    # CLIENT PARTITIONS
    # ------------------------------------------------------

    print_section("3. CLIENT PARTITIONS")

    partitions = fe.create_client_partitions(
        X_train,
        y_train,
        seed=fe.RANDOM_SEED
    )

    client_ids = [
        f"client_{i + 1}"
        for i in range(len(partitions))
    ]

    for client_id, partition in zip(client_ids, partitions):
        print(
            f"{client_id}: "
            f"{partition['samples']} samples"
        )

    # ------------------------------------------------------
    # INITIAL GLOBAL MODEL
    # ------------------------------------------------------

    global_model = fe.initialize_model(
        input_size=X_train.shape[1],
        seed=fe.RANDOM_SEED
    )

    initial_metrics = fe.evaluate_model(
        global_model,
        X_test,
        y_test
    )

    print("Initial test accuracy:", initial_metrics["accuracy"])

    # ------------------------------------------------------
    # FEDERATED ROUNDS
    # ------------------------------------------------------

    for round_number in range(1, rounds + 1):

        print_section(
            f"4. FEDERATED ROUND {round_number}/{rounds}"
        )

        local_models = {}
        client_sizes = {}
        client_updates = {}

        # ----------------------------------------------
        # Local training
        # ----------------------------------------------

        for client_index, (client_id, partition) in enumerate(
            zip(client_ids, partitions)
        ):

            print(f"\nTraining {client_id}...")

            local_seed = (
                fe.RANDOM_SEED
                + round_number * fe.CLIENT_COUNT
                + client_index
            )

            local_model = fe.train_local_model(
                global_model=global_model,
                X=partition["X"],
                y=partition["y"],
                epochs=local_epochs,
                seed=local_seed
            )

            local_models[client_id] = local_model
            client_sizes[client_id] = partition["samples"]

            # Extract actual neural-network parameter update.
            update_vector = calculate_model_update(
                global_model,
                local_model
            )

            client_updates[client_id] = update_vector

            local_metrics = fe.evaluate_model(
                local_model,
                partition["X"],
                partition["y"]
            )

            print(
                f"Local accuracy: {local_metrics['accuracy']}% | "
                f"Update vector length: {len(update_vector)}"
            )

        # --------------------------------------------------
        # BUILD ROBUST REFERENCE UPDATE
        # --------------------------------------------------

        print_section("5. REFERENCE UPDATE")

        update_matrix = np.stack(
            list(client_updates.values()),
            axis=0
        )

        # Coordinate-wise median is less affected by extreme
        # updates than the ordinary mean.
        reference_update = np.median(
            update_matrix,
            axis=0
        )

        print("Reference update generated.")
        print("Vector size:", len(reference_update))

        # --------------------------------------------------
        # CLIENT DEFENSE EVALUATION
        # --------------------------------------------------

        print_section("6. CLIENT UPDATE DEFENSE")

        validation_results = {}

        for client_id, update in client_updates.items():

            result = defense.evaluate_update(
                client_id=client_id,
                update=update.tolist(),
                reference_update=reference_update.tolist()
            )

            validation_results[client_id] = result

            print(
                f"{client_id} | "
                f"Accepted: {result['accepted']} | "
                f"Status: {result['status']} | "
                f"Trust: {result['trust_score']} | "
                f"Norm: {result['update_norm']} | "
                f"Deviation: {result['deviation']} | "
                f"Reasons: {result['reasons']}"
            )

        # --------------------------------------------------
        # AGGREGATION FILTER
        # --------------------------------------------------

        print_section("7. AGGREGATION FILTER")

        aggregation_result = defense.filter_aggregation_updates(
    client_updates
)

        # --------------------------------------------------
        # SELECT ACCEPTED CLIENT MODELS
        # --------------------------------------------------

        accepted_client_ids = list(
            aggregation_result["accepted"].keys()
        )

        excluded_client_ids = list(
            aggregation_result["excluded"].keys()
        )

        print("Accepted clients:", accepted_client_ids)
        print("Excluded clients:", excluded_client_ids)
        print("Exclusion reasons:", aggregation_result["excluded"])

        # Ensure rejected clients cannot enter aggregation.
        for client_id, result in validation_results.items():
            if not result["accepted"]:
                assert client_id not in accepted_client_ids, (
                    f"Rejected client {client_id} entered aggregation!"
                )

        if not accepted_client_ids:
            raise RuntimeError(
                "Defense rejected every client. "
                "Thresholds require calibration before aggregation."
            )

        # --------------------------------------------------
        # SECURE FEDERATED AGGREGATION
        # --------------------------------------------------

        print_section("8. DEFENDED FEDERATED AGGREGATION")

        accepted_models = [
            local_models[client_id]
            for client_id in accepted_client_ids
        ]

        accepted_sizes = [
            client_sizes[client_id]
            for client_id in accepted_client_ids
        ]

        global_model = fe.aggregate_models(
            accepted_models,
            accepted_sizes
        )

        # --------------------------------------------------
        # GLOBAL MODEL EVALUATION
        # --------------------------------------------------

        print_section("9. GLOBAL MODEL EVALUATION")

        global_metrics = fe.evaluate_model(
            global_model,
            X_test,
            y_test
        )

        print("Accuracy:", global_metrics["accuracy"])
        print("Precision:", global_metrics["precision"])
        print("Recall:", global_metrics["recall"])
        print("F1 score:", global_metrics["f1_score"])
        print("Specificity:", global_metrics["specificity"])
        print("False positive rate:", global_metrics["false_positive_rate"])
        print("False negative rate:", global_metrics["false_negative_rate"])

        print(
            f"\nRound {round_number} completed using "
            f"{len(accepted_client_ids)} of "
            f"{len(client_ids)} clients."
        )

    # ======================================================
    # FINAL REPORT
    # ======================================================

    print_section("10. FINAL DEFENSE STATISTICS")

    print(defense.get_statistics())

    print_section("CLIENT STATES")

    for client in defense.get_clients():
        print(client)

    print_section("DEFENSE LOG")

    for log in defense.get_logs():
        print(log)

    print_section("INTEGRATION TEST COMPLETE")

    print("Initial model accuracy:", initial_metrics["accuracy"])
    print("Final defended model accuracy:", global_metrics["accuracy"])
    print("Final defended model F1:", global_metrics["f1_score"])

    print(
        "\nThis test uses actual local training and model updates. "
        "No malicious client attack was injected in this test."
    )

    return global_metrics


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_integration_test(
        rounds=1,
        local_epochs=2
    )
