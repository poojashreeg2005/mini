
"""
SentinelFL - Model Poisoning and Defense Evaluation

Tests:
1. Normal FedAvg baseline
2. Simulated poisoned-client FedAvg
3. Defense validation
4. Trust reduction
5. Client quarantine
6. Rejected client exclusion from aggregation
7. Defended global model evaluation

This is a controlled model-update poisoning simulation.
"""

from pathlib import Path
import sys
import copy

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from security import federated_engine as fe
from security.client_defense import ClientDefense


PARAMETER_KEYS = ["W1", "b1", "W2", "b2"]


# ==========================================================
# MODEL UTILITIES
# ==========================================================

def calculate_update(global_model, local_model):
    """Return flattened local_model - global_model."""

    return np.concatenate([
        (
            np.asarray(local_model[key], dtype=np.float64)
            - np.asarray(global_model[key], dtype=np.float64)
        ).ravel()
        for key in PARAMETER_KEYS
    ])


def vector_to_model(global_model, update_vector):
    """Reconstruct model parameters from a flattened update."""

    model = copy.deepcopy(global_model)

    offset = 0

    for key in PARAMETER_KEYS:

        shape = np.asarray(global_model[key]).shape
        size = np.asarray(global_model[key]).size

        segment = update_vector[offset:offset + size]

        model[key] = (
            np.asarray(global_model[key], dtype=np.float64)
            + segment.reshape(shape)
        )

        offset += size

    if offset != len(update_vector):
        raise ValueError("Update vector size does not match model.")

    return model


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show_metrics(name, metrics):
    print(f"\n{name}")
    print("-" * 45)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        if key in metrics:
            print(f"{key}: {metrics[key]}")


# ==========================================================
# MAIN EXPERIMENT
# ==========================================================

def run_poisoning_experiment():

    section("SENTINELFL MODEL POISONING EXPERIMENT")

    # ------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------

    section("1. LOAD DATA")

    X_train, y_train = fe.load_dataset(fe.TRAIN_FILE)
    X_test, y_test = fe.load_dataset(fe.TEST_FILE)

    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))
    print("Features:", X_train.shape[1])

    # ------------------------------------------------------
    # 2. NORMALIZE
    # ------------------------------------------------------

    section("2. NORMALIZATION")

    X_train, X_test, mean, std = fe.normalize_data(
        X_train,
        X_test
    )

    # ------------------------------------------------------
    # 3. CLIENT PARTITIONING
    # ------------------------------------------------------

    section("3. CLIENT PARTITIONS")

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
            client_id,
            "samples:",
            partition["samples"]
        )

    # ------------------------------------------------------
    # 4. INITIAL MODEL
    # ------------------------------------------------------

    section("4. INITIAL GLOBAL MODEL")

    global_model = fe.initialize_model(
        input_size=X_train.shape[1],
        seed=fe.RANDOM_SEED
    )

    initial_metrics = fe.evaluate_model(
        global_model,
        X_test,
        y_test
    )

    show_metrics("Initial Model", initial_metrics)

    # ------------------------------------------------------
    # 5. TRAIN CLIENTS
    # ------------------------------------------------------

    section("5. LOCAL CLIENT TRAINING")

    local_models = {}
    client_sizes = {}
    client_updates = {}

    for index, (client_id, partition) in enumerate(
        zip(client_ids, partitions)
    ):

        print(f"\nTraining {client_id}...")

        local_model = fe.train_local_model(
            global_model=global_model,
            X=partition["X"],
            y=partition["y"],
            epochs=2,
            seed=(
                fe.RANDOM_SEED
                + fe.CLIENT_COUNT
                + index
            )
        )

        local_models[client_id] = local_model
        client_sizes[client_id] = partition["samples"]

        update = calculate_update(
            global_model,
            local_model
        )

        client_updates[client_id] = update

        print("Update vector size:", len(update))
        print("Update norm:", round(float(np.linalg.norm(update)), 6))

    # ------------------------------------------------------
    # 6. NORMAL FEDERATED BASELINE
    # ------------------------------------------------------

    section("6. NORMAL FEDERATED BASELINE")

    baseline_models = [
        local_models[cid]
        for cid in client_ids
    ]

    baseline_sizes = [
        client_sizes[cid]
        for cid in client_ids
    ]

    baseline_global = fe.aggregate_models(
        baseline_models,
        baseline_sizes
    )

    baseline_metrics = fe.evaluate_model(
        baseline_global,
        X_test,
        y_test
    )

    show_metrics(
        "Normal FedAvg - All Clients",
        baseline_metrics
    )

    # ------------------------------------------------------
    # 7. CREATE MALICIOUS CLIENT
    # ------------------------------------------------------

    section("7. SIMULATE MODEL POISONING")

    malicious_client = client_ids[-1]

    print("Malicious client:", malicious_client)

    # Scaling the update creates an extreme model update.
    # This is a simulated poisoning attack, not an actual
    # compromised device or real attacker.

    poison_multiplier = 100.0

    original_update = client_updates[malicious_client]

    poisoned_update = original_update * poison_multiplier

    print("Poison multiplier:", poison_multiplier)
    print(
        "Original update norm:",
        round(float(np.linalg.norm(original_update)), 6)
    )
    print(
        "Poisoned update norm:",
        round(float(np.linalg.norm(poisoned_update)), 6)
    )

    # Create the actual malicious model by applying the
    # poisoned update to the global model.

    malicious_model = vector_to_model(
        global_model,
        poisoned_update
    )

    # ------------------------------------------------------
    # 8. ATTACKED BASELINE
    # ------------------------------------------------------

    section("8. FEDAVG WITHOUT DEFENSE - POISONED CLIENT")

    attacked_models = []

    for client_id in client_ids:

        if client_id == malicious_client:
            attacked_models.append(malicious_model)
        else:
            attacked_models.append(local_models[client_id])

    attacked_global = fe.aggregate_models(
        attacked_models,
        baseline_sizes
    )

    attacked_metrics = fe.evaluate_model(
        attacked_global,
        X_test,
        y_test
    )

    show_metrics(
        "Attacked FedAvg - Malicious Client Included",
        attacked_metrics
    )

    # ------------------------------------------------------
    # 9. DEFENSE INITIALIZATION
    # ------------------------------------------------------

    section("9. INITIALIZE CLIENT DEFENSE")

    defense = ClientDefense(
        max_update_norm=50.0,
        max_deviation=30.0,
        min_trust=30.0,
        quarantine_threshold=2
    )

    # ------------------------------------------------------
    # 10. EVALUATE NORMAL CLIENTS
    # ------------------------------------------------------

    section("10. VALIDATE NORMAL CLIENT UPDATES")

    normal_updates = [
        client_updates[cid]
        for cid in client_ids
        if cid != malicious_client
    ]

    reference_update = np.median(
        np.stack(normal_updates, axis=0),
        axis=0
    )

    for client_id in client_ids:

        if client_id == malicious_client:
            continue

        result = defense.evaluate_update(
            client_id,
            client_updates[client_id].tolist(),
            reference_update.tolist()
        )

        print(
            f"{client_id} | "
            f"Accepted: {result['accepted']} | "
            f"Trust: {result['trust_score']} | "
            f"Reasons: {result['reasons']}"
        )

    # ------------------------------------------------------
    # 11. FIRST MALICIOUS UPDATE
    # ------------------------------------------------------

    section("11. FIRST MALICIOUS UPDATE")

    first_result = defense.evaluate_update(
        malicious_client,
        poisoned_update.tolist(),
        reference_update.tolist()
    )

    print(first_result)

    # ------------------------------------------------------
    # 12. REPEATED ATTACK / QUARANTINE
    # ------------------------------------------------------

    section("12. REPEATED ATTACK")

    second_result = defense.evaluate_update(
        malicious_client,
        poisoned_update.tolist(),
        reference_update.tolist()
    )

    print(second_result)

    # ------------------------------------------------------
    # 13. AGGREGATION FILTER
    # ------------------------------------------------------

    section("13. FILTER CLIENTS BEFORE AGGREGATION")

    # Normal clients submit their normal updates.
    # The malicious client submits its poisoned update.

    updates_for_filter = {
        cid: (
            poisoned_update.tolist()
            if cid == malicious_client
            else client_updates[cid].tolist()
        )
        for cid in client_ids
    }

    filter_result = defense.filter_aggregation_updates(
        updates_for_filter
    )

    accepted = filter_result["accepted"]
    excluded = filter_result["excluded"]

    print("Accepted clients:", list(accepted.keys()))
    print("Excluded clients:", excluded)

    # ------------------------------------------------------
    # 14. VERIFY SECURITY
    # ------------------------------------------------------

    section("14. SECURITY ASSERTIONS")

    assert first_result["accepted"] is False, (
        "The malicious update was not rejected."
    )

    assert second_result["accepted"] is False, (
        "The repeated malicious update was not rejected."
    )

    assert second_result["status"] == "quarantined", (
        "Malicious client was not quarantined."
    )

    assert malicious_client not in accepted, (
        "Malicious client entered aggregation."
    )

    assert malicious_client in excluded, (
        "Malicious client was not listed as excluded."
    )

    for cid in client_ids:

        if cid != malicious_client:

            assert cid in accepted, (
                f"Legitimate client {cid} was incorrectly excluded."
            )

    print("Malicious update rejected: PASS")
    print("Malicious client quarantined: PASS")
    print("Malicious client excluded: PASS")
    print("Legitimate clients retained: PASS")

    # ------------------------------------------------------
    # 15. DEFENDED AGGREGATION
    # ------------------------------------------------------

    section("15. DEFENDED FEDERATED AGGREGATION")

    accepted_models = [
        local_models[cid]
        for cid in accepted.keys()
    ]

    accepted_sizes = [
        client_sizes[cid]
        for cid in accepted.keys()
    ]

    defended_global = fe.aggregate_models(
        accepted_models,
        accepted_sizes
    )

    defended_metrics = fe.evaluate_model(
        defended_global,
        X_test,
        y_test
    )

    show_metrics(
        "Defended FedAvg - Malicious Client Excluded",
        defended_metrics
    )

    # ------------------------------------------------------
    # 16. COMPARISON
    # ------------------------------------------------------

    section("16. FINAL COMPARISON")

    print(
        f"{'Model':<40}"
        f"{'Accuracy':>12}"
        f"{'F1':>12}"
    )

    print("-" * 64)

    print(
        f"{'Normal FedAvg':<40}"
        f"{baseline_metrics['accuracy']:>12.4f}"
        f"{baseline_metrics['f1_score']:>12.4f}"
    )

    print(
        f"{'Poisoned FedAvg':<40}"
        f"{attacked_metrics['accuracy']:>12.4f}"
        f"{attacked_metrics['f1_score']:>12.4f}"
    )

    print(
        f"{'Defended FedAvg':<40}"
        f"{defended_metrics['accuracy']:>12.4f}"
        f"{defended_metrics['f1_score']:>12.4f}"
    )

    # ------------------------------------------------------
    # 17. DEFENSE STATISTICS
    # ------------------------------------------------------

    section("17. DEFENSE STATISTICS")

    print(defense.get_statistics())

    # ------------------------------------------------------
    # 18. CLIENT STATES
    # ------------------------------------------------------

    section("18. CLIENT STATES")

    for client in defense.get_clients():
        print(client)

    # ------------------------------------------------------
    # 19. DEFENSE LOGS
    # ------------------------------------------------------

    section("19. DEFENSE LOGS")

    for log in defense.get_logs():
        print(log)

    # ------------------------------------------------------
    # 20. COMPLETE
    # ------------------------------------------------------

    section("POISONING EXPERIMENT COMPLETED")

    print("Normal FedAvg accuracy:", baseline_metrics["accuracy"])
    print("Poisoned FedAvg accuracy:", attacked_metrics["accuracy"])
    print("Defended FedAvg accuracy:", defended_metrics["accuracy"])

    print("\nAll security assertions passed.")

    return {
        "baseline": baseline_metrics,
        "attacked": attacked_metrics,
        "defended": defended_metrics,
        "accepted_clients": list(accepted.keys()),
        "excluded_clients": excluded,
        "defense_statistics": defense.get_statistics()
    }


# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    run_poisoning_experiment()
