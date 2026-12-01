
"""
SentinelFL - Adaptive Threshold Calibration Experiment

Experimental adaptive thresholds based on:
- Median update norm
- Median absolute deviation (MAD)
- Distance from a coordinate-wise median reference update

Does not modify the existing defense engine.
"""

from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from security import federated_engine as fe


PARAMETER_KEYS = ["W1", "b1", "W2", "b2"]

ATTACK_MULTIPLIERS = [1, 2, 5, 10, 25, 50, 100]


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


def robust_threshold(values, multiplier=3.0):
    """
    Median + multiplier * scaled MAD.

    MAD is multiplied by 1.4826 to estimate standard deviation
    when the underlying distribution is approximately normal.
    """

    values = np.asarray(values, dtype=float)

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))

    threshold = median + multiplier * 1.4826 * mad

    return median, mad, threshold


def run_test():

    section("SENTINELFL ADAPTIVE THRESHOLD TEST")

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
    # 2. NORMALIZATION
    # ------------------------------------------------------

    section("2. NORMALIZATION")

    X_train, X_test, mean, std = fe.normalize_data(
        X_train,
        X_test
    )

    # ------------------------------------------------------
    # 3. CLIENT PARTITIONS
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
            "| samples:",
            partition["samples"]
        )

    if len(client_ids) < 3:
        raise RuntimeError(
            "This experiment needs at least three clients."
        )

    # ------------------------------------------------------
    # 4. TRAIN CLIENTS
    # ------------------------------------------------------

    section("4. TRAIN LOCAL MODELS")

    global_model = fe.initialize_model(
        input_size=X_train.shape[1],
        seed=fe.RANDOM_SEED
    )

    client_updates = {}

    for index, (client_id, partition) in enumerate(
        zip(client_ids, partitions)
    ):

        print("Training", client_id)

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

        update = calculate_update(
            global_model,
            local_model
        )

        client_updates[client_id] = update

        print(
            "Update norm:",
            round(float(np.linalg.norm(update)), 6)
        )

    # ------------------------------------------------------
    # 5. NORMAL CLIENT CALIBRATION
    # ------------------------------------------------------

    section("5. CALIBRATE FROM NORMAL CLIENTS")

    # In this controlled experiment, the last client is the
    # simulated attacker. This identity is known to the test,
    # NOT to the defense in a real deployment.

    malicious_client = client_ids[-1]

    calibration_clients = client_ids[:-1]

    calibration_updates = np.stack([
        client_updates[cid]
        for cid in calibration_clients
    ])

    reference_update = np.median(
        calibration_updates,
        axis=0
    )

    calibration_norms = [
        float(np.linalg.norm(client_updates[cid]))
        for cid in calibration_clients
    ]

    calibration_deviations = [
        float(
            np.linalg.norm(
                client_updates[cid] - reference_update
            )
        )
        for cid in calibration_clients
    ]

    norm_median, norm_mad, norm_threshold = robust_threshold(
        calibration_norms
    )

    dev_median, dev_mad, dev_threshold = robust_threshold(
        calibration_deviations
    )

    print("\nCalibration clients:", calibration_clients)

    print("\nUpdate norm calibration:")
    print("Median:", norm_median)
    print("MAD:", norm_mad)
    print("Adaptive threshold:", norm_threshold)

    print("\nDeviation calibration:")
    print("Median:", dev_median)
    print("MAD:", dev_mad)
    print("Adaptive threshold:", dev_threshold)

    # ------------------------------------------------------
    # 6. VERIFY NORMAL CLIENTS
    # ------------------------------------------------------

    section("6. NORMAL CLIENT FALSE POSITIVE CHECK")

    normal_results = []

    for client_id in calibration_clients:

        update = client_updates[client_id]

        norm = float(np.linalg.norm(update))

        deviation = float(
            np.linalg.norm(update - reference_update)
        )

        flagged = (
            norm > norm_threshold
            or deviation > dev_threshold
        )

        normal_results.append(flagged)

        print(
            f"{client_id} | "
            f"Norm: {norm:.6f} | "
            f"Deviation: {deviation:.6f} | "
            f"Flagged: {flagged}"
        )

    normal_false_positives = sum(normal_results)

    print(
        "\nNormal clients flagged:",
        normal_false_positives,
        "/",
        len(calibration_clients)
    )

    # ------------------------------------------------------
    # 7. ATTACK STRENGTH EVALUATION
    # ------------------------------------------------------

    section("7. ATTACK STRENGTH EVALUATION")

    base_update = client_updates[malicious_client]

    results = []

    for multiplier in ATTACK_MULTIPLIERS:

        attacked_update = base_update * multiplier

        norm = float(np.linalg.norm(attacked_update))

        deviation = float(
            np.linalg.norm(
                attacked_update - reference_update
            )
        )

        norm_flag = norm > norm_threshold

        deviation_flag = deviation > dev_threshold

        detected = norm_flag or deviation_flag

        result = {
            "multiplier": multiplier,
            "norm": norm,
            "deviation": deviation,
            "norm_flag": norm_flag,
            "deviation_flag": deviation_flag,
            "detected": detected,
        }

        results.append(result)

        print(
            f"\nAttack: {multiplier}x | "
            f"Norm: {norm:.6f} | "
            f"Deviation: {deviation:.6f}"
        )

        print("Norm flag:", norm_flag)
        print("Deviation flag:", deviation_flag)
        print("Detected:", detected)

    # ------------------------------------------------------
    # 8. SUMMARY
    # ------------------------------------------------------

    section("8. ADAPTIVE DEFENSE SUMMARY")

    print(
        f"{'Attack':<12}"
        f"{'Norm':<15}"
        f"{'Deviation':<15}"
        f"{'Detected':<12}"
    )

    print("-" * 54)

    for result in results:

        print(
            f"{result['multiplier']}x"
            f"{'':<8}"
            f"{result['norm']:<15.4f}"
            f"{result['deviation']:<15.4f}"
            f"{str(result['detected']):<12}"
        )

    section("9. FINAL OBSERVATIONS")

    print("Norm threshold:", norm_threshold)
    print("Deviation threshold:", dev_threshold)

    print(
        "Normal client false positives:",
        normal_false_positives,
        "/",
        len(calibration_clients)
    )

    print(
        "\nThis is a preliminary adaptive-threshold experiment. "
        "Thresholds are estimated from a small number of clients "
        "and must be validated across multiple rounds and attack types."
    )

    return results


if __name__ == "__main__":
    run_test()
