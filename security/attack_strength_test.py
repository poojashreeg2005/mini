
"""
SentinelFL - Attack Strength Calibration

Evaluates how much model-update poisoning ClientDefense can detect.

Attack multipliers:
2x, 5x, 10x, 25x, 50x, 100x

Each multiplier is evaluated using a fresh defense instance.
"""

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from security import federated_engine as fe
from security.client_defense import ClientDefense


PARAMETER_KEYS = ["W1", "b1", "W2", "b2"]

ATTACK_MULTIPLIERS = [2, 5, 10, 25, 50, 100]


def section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def calculate_update(global_model, local_model):
    return np.concatenate([
        (
            np.asarray(local_model[key], dtype=np.float64)
            - np.asarray(global_model[key], dtype=np.float64)
        ).ravel()
        for key in PARAMETER_KEYS
    ])


def run_calibration():

    section("SENTINELFL ATTACK STRENGTH CALIBRATION")

    # ======================================================
    # 1. LOAD DATA
    # ======================================================

    section("1. LOAD DATA")

    X_train, y_train = fe.load_dataset(fe.TRAIN_FILE)
    X_test, y_test = fe.load_dataset(fe.TEST_FILE)

    print("Training samples:", len(X_train))
    print("Test samples:", len(X_test))
    print("Features:", X_train.shape[1])

    # ======================================================
    # 2. NORMALIZATION
    # ======================================================

    section("2. NORMALIZATION")

    X_train, X_test, mean, std = fe.normalize_data(
        X_train,
        X_test
    )

    # ======================================================
    # 3. PARTITION DATA
    # ======================================================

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
            "| samples:",
            partition["samples"]
        )

    if len(client_ids) < 2:
        raise RuntimeError(
            "Calibration requires at least two clients."
        )

    malicious_client = client_ids[-1]

    # ======================================================
    # 4. TRAIN LOCAL MODELS ONCE
    # ======================================================

    section("4. TRAIN LOCAL CLIENT MODELS")

    global_model = fe.initialize_model(
        input_size=X_train.shape[1],
        seed=fe.RANDOM_SEED
    )

    client_updates = {}

    for index, (client_id, partition) in enumerate(
        zip(client_ids, partitions)
    ):

        print(f"Training {client_id}...")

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

        client_updates[client_id] = calculate_update(
            global_model,
            local_model
        )

        print(
            "Original update norm:",
            round(
                float(np.linalg.norm(client_updates[client_id])),
                6
            )
        )

    # ======================================================
    # 5. CREATE REFERENCE FROM NORMAL CLIENTS
    # ======================================================

    section("5. REFERENCE UPDATE")

    normal_clients = [
        cid for cid in client_ids
        if cid != malicious_client
    ]

    normal_update_matrix = np.stack([
        client_updates[cid]
        for cid in normal_clients
    ])

    reference_update = np.median(
        normal_update_matrix,
        axis=0
    )

    print("Malicious client:", malicious_client)
    print("Normal reference created.")
    print("Update dimension:", len(reference_update))

    # ======================================================
    # 6. CALIBRATION LOOP
    # ======================================================

    section("6. ATTACK STRENGTH TESTS")

    results = []

    for multiplier in ATTACK_MULTIPLIERS:

        print("\n" + "-" * 75)
        print(f"ATTACK MULTIPLIER: {multiplier}x")
        print("-" * 75)

        # Fresh defense for each independent experiment.
        defense = ClientDefense(
            max_update_norm=50.0,
            max_deviation=30.0,
            min_trust=30.0,
            quarantine_threshold=2
        )

        # Register normal clients using legitimate updates.
        for client_id in normal_clients:

            normal_result = defense.evaluate_update(
                client_id=client_id,
                update=client_updates[client_id].tolist(),
                reference_update=reference_update.tolist()
            )

            print(
                f"{client_id} | "
                f"Accepted: {normal_result['accepted']} | "
                f"Trust: {normal_result['trust_score']}"
            )

        # Scale the malicious client's model update.
        original_update = client_updates[malicious_client]

        poisoned_update = original_update * multiplier

        poisoned_norm = float(
            np.linalg.norm(poisoned_update)
        )

        print("Poisoned update norm:", round(poisoned_norm, 6))

        # First malicious submission.
        first_result = defense.evaluate_update(
            client_id=malicious_client,
            update=poisoned_update.tolist(),
            reference_update=reference_update.tolist()
        )

        print("\nFirst submission:")
        print(first_result)

        # Repeat the exact malicious submission.
        second_result = defense.evaluate_update(
            client_id=malicious_client,
            update=poisoned_update.tolist(),
            reference_update=reference_update.tolist()
        )

        print("\nSecond submission:")
        print(second_result)

        # Check aggregation eligibility.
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

        detected = not first_result["accepted"]

        quarantined = (
            second_result["status"] == "quarantined"
        )

        aggregation_blocked = (
            malicious_client not in accepted
        )

        result = {
            "multiplier": multiplier,
            "original_norm": float(
                np.linalg.norm(original_update)
            ),
            "poisoned_norm": poisoned_norm,
            "detected_first_attempt": detected,
            "quarantined_after_second": quarantined,
            "excluded_from_aggregation": aggregation_blocked,
            "first_trust": first_result["trust_score"],
            "final_trust": second_result["trust_score"],
            "first_reasons": first_result["reasons"],
            "accepted_clients": list(accepted.keys()),
            "excluded_clients": excluded,
        }

        results.append(result)

        print("\nCALIBRATION RESULT")
        print("Detected on first attempt:", detected)
        print("Quarantined:", quarantined)
        print("Aggregation blocked:", aggregation_blocked)
        print("Final trust:", second_result["trust_score"])

    # ======================================================
    # 7. SUMMARY
    # ======================================================

    section("7. CALIBRATION SUMMARY")

    print(
        f"{'Multiplier':<12}"
        f"{'Norm':<14}"
        f"{'Detected':<14}"
        f"{'Quarantine':<16}"
        f"{'Blocked':<12}"
    )

    print("-" * 68)

    for result in results:

        print(
            f"{result['multiplier']}x"
            f"{'':<10}"
            f"{result['poisoned_norm']:<14.4f}"
            f"{str(result['detected_first_attempt']):<14}"
            f"{str(result['quarantined_after_second']):<16}"
            f"{str(result['excluded_from_aggregation']):<12}"
        )

    section("8. CALIBRATION COMPLETE")

    print(
        "This experiment measures detection against scaled model updates. "
        "It does not evaluate all possible poisoning attacks."
    )

    return results


if __name__ == "__main__":
    run_calibration()
