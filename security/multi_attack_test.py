# ============================================================
# SENTINELFL - MULTI ATTACK EVALUATION
# ============================================================
# Attacks:
#   1. Sign-flipping
#   2. Gaussian noise injection
#   3. Update scaling (10x)
#   4. Stealth scaling (1.05x - 1.25x)
#
# Evaluates:
#   - Adaptive norm threshold
#   - Adaptive deviation threshold
#   - Detection rate
#   - Calibration false positives
#   - Held-out clean client false positives
#
# IMPORTANT:
# This is a standalone experiment.
# It does NOT modify the main Flask application,
# federated engine, or existing defense implementation.
# ============================================================

import os
import sys
import copy
import numpy as np


# ------------------------------------------------------------
# FIX PYTHON PROJECT IMPORT PATH
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ------------------------------------------------------------
# IMPORT FEDERATED ENGINE
# ------------------------------------------------------------

from security import federated_engine as fe


# ============================================================
# CONFIGURATION
# ============================================================

LOCAL_EPOCHS = 2

CALIBRATION_CLIENT_COUNT = 4

MAD_FACTOR = 3.0
MAD_NORMALIZER = 1.4826

ATTACK_SCALE = 10.0
NOISE_MULTIPLIER = 5.0

STEALTH_MULTIPLIERS = [
    1.05,
    1.10,
    1.15,
    1.20,
    1.25
]

PARAMETER_KEYS = [
    "W1",
    "b1",
    "W2",
    "b2"
]


# ============================================================
# UPDATE UTILITIES
# ============================================================

def flatten_update(update):
    """Convert a model update into a single vector."""

    return np.concatenate([
        np.asarray(update[key], dtype=float).ravel()
        for key in PARAMETER_KEYS
    ])


def update_norm(update):
    """Calculate Euclidean norm of a model update."""

    return float(
        np.linalg.norm(
            flatten_update(update)
        )
    )


def calculate_median_reference(updates):
    """Calculate coordinate-wise median reference update."""

    vectors = [
        flatten_update(update)
        for update in updates
    ]

    stacked_vectors = np.stack(
        vectors,
        axis=0
    )

    return np.median(
        stacked_vectors,
        axis=0
    )


def calculate_deviation(update, reference):
    """Calculate distance between update and reference."""

    vector = flatten_update(update)

    return float(
        np.linalg.norm(
            vector - reference
        )
    )


# ============================================================
# ADAPTIVE THRESHOLD CALCULATION
# ============================================================

def calculate_mad_threshold(values):
    """
    Calculate robust adaptive threshold using:

    Median + 3 * 1.4826 * MAD
    """

    values = np.asarray(
        values,
        dtype=float
    )

    median_value = float(
        np.median(values)
    )

    mad_value = float(
        np.median(
            np.abs(
                values - median_value
            )
        )
    )

    threshold = (
        median_value
        + MAD_FACTOR
        * MAD_NORMALIZER
        * mad_value
    )

    return (
        median_value,
        mad_value,
        float(threshold)
    )


# ============================================================
# ATTACK GENERATORS
# ============================================================

def make_scaled_attack(update, multiplier):
    """Scale every parameter in the client update."""

    return {
        key: (
            np.asarray(
                update[key],
                dtype=float
            )
            * multiplier
        )
        for key in PARAMETER_KEYS
    }


def make_sign_flip_attack(update):
    """Reverse the direction of every update parameter."""

    return {
        key: (
            -np.asarray(
                update[key],
                dtype=float
            )
        )
        for key in PARAMETER_KEYS
    }


def make_noise_attack(
    update,
    multiplier,
    seed=999
):
    """
    Add Gaussian noise whose L2 magnitude is
    multiplier times the original update norm.
    """

    rng = np.random.default_rng(seed)

    original_vector = flatten_update(
        update
    )

    original_norm = float(
        np.linalg.norm(
            original_vector
        )
    )

    noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=original_vector.shape
    )

    noise_norm = float(
        np.linalg.norm(noise)
    )

    if noise_norm == 0:
        return copy.deepcopy(update)

    # Normalize the noise vector.
    noise = noise / noise_norm

    # Scale noise relative to original update.
    noise = (
        noise
        * original_norm
        * multiplier
    )

    attacked_vector = (
        original_vector
        + noise
    )

    # Reconstruct the update dictionary.
    attacked_update = {}

    position = 0

    for key in PARAMETER_KEYS:

        original_array = np.asarray(
            update[key],
            dtype=float
        )

        parameter_size = (
            original_array.size
        )

        attacked_update[key] = (
            attacked_vector[
                position:
                position + parameter_size
            ].reshape(
                original_array.shape
            )
        )

        position += parameter_size

    return attacked_update


# ============================================================
# ADAPTIVE DETECTION
# ============================================================

def detect_update(
    update,
    norm_threshold,
    deviation_threshold,
    reference
):
    """Detect abnormal updates using norm and deviation."""

    norm_value = update_norm(
        update
    )

    deviation_value = calculate_deviation(
        update,
        reference
    )

    norm_flag = (
        norm_value > norm_threshold
    )

    deviation_flag = (
        deviation_value > deviation_threshold
    )

    detected = (
        norm_flag
        or deviation_flag
    )

    return {
        "norm": norm_value,
        "deviation": deviation_value,
        "norm_flag": norm_flag,
        "deviation_flag": deviation_flag,
        "detected": detected
    }


# ============================================================
# PRINT RESULT
# ============================================================

def print_detection_result(
    client_name,
    result
):
    print(
        client_name,
        "| Norm:",
        round(result["norm"], 6),
        "| Deviation:",
        round(result["deviation"], 6),
        "| Norm flag:",
        result["norm_flag"],
        "| Deviation flag:",
        result["deviation_flag"],
        "| Detected:",
        result["detected"]
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def run_multi_attack_test():

    print("=" * 75)
    print("SENTINELFL MULTI-ATTACK EVALUATION")
    print("=" * 75)


    # ========================================================
    # 1. LOAD DATA
    # ========================================================

    print("\n1. LOAD DATA")

    X_train, y_train = fe.load_dataset(
        fe.TRAIN_FILE
    )

    X_test, y_test = fe.load_dataset(
        fe.TEST_FILE
    )

    print(
        "Training samples:",
        len(X_train)
    )

    print(
        "Test samples:",
        len(X_test)
    )

    print(
        "Features:",
        X_train.shape[1]
    )


    # ========================================================
    # 2. NORMALIZATION
    # ========================================================

    print("\n2. NORMALIZATION")

    X_train, X_test, mean, std = (
        fe.normalize_data(
            X_train,
            X_test
        )
    )


   # ========================================================
    # 3. CREATE CLIENT PARTITIONS
    # ========================================================

    print("\n3. CLIENT PARTITIONS")

    raw_partitions = fe.create_client_partitions(
        X_train,
        y_train,
        seed=fe.RANDOM_SEED
    )

    client_partitions = {}

    for i, partition in enumerate(raw_partitions):

        client_id = f"client_{i + 1}"

        client_X = partition["X"]
        client_y = partition["y"]

        client_partitions[client_id] = (
            client_X,
            client_y
        )

        print(
            client_id,
            "| Samples:",
            partition["samples"],
            "| Features:",
            client_X.shape
        )

    client_ids = list(client_partitions.keys())

    print("\nTotal clients:", len(client_ids))
    print("Client IDs:", client_ids)

    if len(client_ids) <= CALIBRATION_CLIENT_COUNT:

        raise ValueError(
            "Not enough clients. At least one client must "
            "remain outside the calibration set."
        )
    # ========================================================
    # 4. INITIALIZE GLOBAL MODEL
    # ========================================================

    print("\n4. INITIALIZE GLOBAL MODEL")

    global_model = fe.initialize_model(
        input_size=X_train.shape[1],
        seed=fe.RANDOM_SEED
    )


    # ========================================================
    # 5. TRAIN LOCAL CLIENT MODELS
    # ========================================================

    print("\n5. TRAIN LOCAL MODELS")

    local_models = {}

    local_updates = {}

    client_sizes = {}

    for index, client_id in enumerate(
        client_ids
    ):

        client_X, client_y = (
            client_partitions[client_id]
        )

        print(
            "\nTraining",
            client_id
        )

        local_model = fe.train_local_model(
            global_model,
            client_X,
            client_y,
            epochs=LOCAL_EPOCHS,
            seed=(
                fe.RANDOM_SEED
                + fe.CLIENT_COUNT
                + index
            )
        )

        local_models[client_id] = (
            local_model
        )

        client_sizes[client_id] = (
            len(client_X)
        )

        # Local update = local model - global model.

        local_updates[client_id] = {
            key: (
                np.asarray(
                    local_model[key],
                    dtype=float
                )
                -
                np.asarray(
                    global_model[key],
                    dtype=float
                )
            )
            for key in PARAMETER_KEYS
        }

        print(
            "Update norm:",
            round(
                update_norm(
                    local_updates[client_id]
                ),
                6
            )
        )


    # ========================================================
    # 6. CALIBRATION
    # ========================================================

    print("\n6. ADAPTIVE CALIBRATION")

    if len(client_ids) <= CALIBRATION_CLIENT_COUNT:

        raise ValueError(
            "Not enough clients. At least one client "
            "must remain outside the calibration set "
            "for clean validation."
        )

    calibration_ids = client_ids[
        :CALIBRATION_CLIENT_COUNT
    ]

    validation_ids = client_ids[
        CALIBRATION_CLIENT_COUNT:
    ]

    print(
        "Calibration clients:",
        calibration_ids
    )

    print(
        "Held-out validation clients:",
        validation_ids
    )

    calibration_updates = [
        local_updates[client_id]
        for client_id in calibration_ids
    ]

    # Reference based only on calibration clients.

    reference = calculate_median_reference(
        calibration_updates
    )

    # Calibration update norms.

    calibration_norms = [
        update_norm(update)
        for update in calibration_updates
    ]

    # Calibration update deviations.

    calibration_deviations = [
        calculate_deviation(
            update,
            reference
        )
        for update in calibration_updates
    ]

    (
        norm_median,
        norm_mad,
        norm_threshold
    ) = calculate_mad_threshold(
        calibration_norms
    )

    (
        dev_median,
        dev_mad,
        dev_threshold
    ) = calculate_mad_threshold(
        calibration_deviations
    )


    # --------------------------------------------------------
    # PRINT CALIBRATION
    # --------------------------------------------------------

    print("\nUpdate norm calibration")

    print(
        "Median:",
        norm_median
    )

    print(
        "MAD:",
        norm_mad
    )

    print(
        "Adaptive threshold:",
        norm_threshold
    )

    print("\nDeviation calibration")

    print(
        "Median:",
        dev_median
    )

    print(
        "MAD:",
        dev_mad
    )

    print(
        "Adaptive threshold:",
        dev_threshold
    )


    # ========================================================
    # 7. CALIBRATION CLIENT CHECK
    # ========================================================

    print("\n7. CALIBRATION CLIENT CHECK")

    calibration_false_positives = 0

    for client_id in calibration_ids:

        result = detect_update(
            local_updates[client_id],
            norm_threshold,
            dev_threshold,
            reference
        )

        print_detection_result(
            client_id,
            result
        )

        if result["detected"]:

            calibration_false_positives += 1

    print(
        "\nCalibration false positives:",
        calibration_false_positives,
        "/",
        len(calibration_ids)
    )


    # ========================================================
    # 8. HELD-OUT CLEAN CLIENT VALIDATION
    # ========================================================

    print(
        "\n8. HELD-OUT CLEAN CLIENT VALIDATION"
    )

    validation_false_positives = 0

    for client_id in validation_ids:

        result = detect_update(
            local_updates[client_id],
            norm_threshold,
            dev_threshold,
            reference
        )

        print_detection_result(
            client_id,
            result
        )

        if result["detected"]:

            validation_false_positives += 1

    print(
        "\nHeld-out clean false positives:",
        validation_false_positives,
        "/",
        len(validation_ids)
    )


    # ========================================================
    # 9. GENERATE ATTACKS
    # ========================================================

    print(
        "\n9. GENERATE MALICIOUS UPDATES"
    )

    # Last client is the attack source.

    attacker_id = client_ids[-1]

    attacker_update = local_updates[
        attacker_id
    ]

    print(
        "Attack source:",
        attacker_id
    )

    attacks = {}


    # --------------------------------------------------------
    # Attack 1: Sign flipping
    # --------------------------------------------------------

    attacks["Sign-flipping"] = (
        make_sign_flip_attack(
            attacker_update
        )
    )


    # --------------------------------------------------------
    # Attack 2: Gaussian noise injection
    # --------------------------------------------------------

    attacks["Noise-injection"] = (
        make_noise_attack(
            attacker_update,
            multiplier=NOISE_MULTIPLIER,
            seed=999
        )
    )


    # --------------------------------------------------------
    # Attack 3: 10x scaling
    # --------------------------------------------------------

    attacks["Scaling-10x"] = (
        make_scaled_attack(
            attacker_update,
            ATTACK_SCALE
        )
    )


    # --------------------------------------------------------
    # Attack 4: Stealth scaling
    # --------------------------------------------------------

    for multiplier in STEALTH_MULTIPLIERS:

        attack_name = (
            f"Stealth-{multiplier:.2f}x"
        )

        attacks[attack_name] = (
            make_scaled_attack(
                attacker_update,
                multiplier
            )
        )


    # ========================================================
    # 10. EVALUATE ATTACKS
    # ========================================================

    print("\n10. ATTACK EVALUATION")

    results = []

    for attack_name, attack_update in (
        attacks.items()
    ):

        result = detect_update(
            attack_update,
            norm_threshold,
            dev_threshold,
            reference
        )

        attack_result = {
            "attack": attack_name,
            **result
        }

        results.append(
            attack_result
        )

        print(
            "\nAttack:",
            attack_name
        )

        print(
            "Update norm:",
            round(
                result["norm"],
                6
            )
        )

        print(
            "Deviation:",
            round(
                result["deviation"],
                6
            )
        )

        print(
            "Norm flag:",
            result["norm_flag"]
        )

        print(
            "Deviation flag:",
            result["deviation_flag"]
        )

        print(
            "Detected:",
            result["detected"]
        )


    # ========================================================
    # 11. SUMMARY TABLE
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "11. MULTI-ATTACK SUMMARY"
    )

    print("=" * 75)

    print(
        f"{'Attack':<22}"
        f"{'Norm':<15}"
        f"{'Deviation':<15}"
        f"{'Detected':<12}"
    )

    print("-" * 65)

    for result in results:

        print(
            f"{result['attack']:<22}"
            f"{result['norm']:<15.6f}"
            f"{result['deviation']:<15.6f}"
            f"{str(result['detected']):<12}"
        )


    # ========================================================
    # 12. DETECTION STATISTICS
    # ========================================================

    print("\n12. DETECTION STATISTICS")

    detected_count = sum(
        result["detected"]
        for result in results
    )

    total_attacks = len(
        results
    )

    detection_rate = (
        detected_count
        / total_attacks
        * 100
        if total_attacks > 0
        else 0.0
    )

    print(
        "Attacks detected:",
        detected_count,
        "/",
        total_attacks
    )

    print(
        "Attack detection rate:",
        round(
            detection_rate,
            2
        ),
        "%"
    )

    print(
        "Calibration false positives:",
        calibration_false_positives,
        "/",
        len(calibration_ids)
    )

    print(
        "Held-out clean false positives:",
        validation_false_positives,
        "/",
        len(validation_ids)
    )


    # ========================================================
    # 13. FINAL RESULTS
    # ========================================================

    print("\n13. FINAL RESULTS")

    print("-" * 65)

    print(
        "Adaptive norm threshold:",
        norm_threshold
    )

    print(
        "Adaptive deviation threshold:",
        dev_threshold
    )

    print(
        "Calibration clients:",
        len(calibration_ids)
    )

    print(
        "Held-out clean clients:",
        len(validation_ids)
    )

    print(
        "Attack types tested:",
        total_attacks
    )

    print(
        "Attack detection rate:",
        round(
            detection_rate,
            2
        ),
        "%"
    )

    print(
        "Held-out clean false positives:",
        validation_false_positives,
        "/",
        len(validation_ids)
    )

    print("\nExperiment completed.")

    print(
        "This experiment evaluates update anomaly detection only."
    )

    print(
        "It does not perform federated aggregation, "
        "quarantine, or modify the existing defense."
    )

    print(
        "A detected update is not automatically proof "
        "of a malicious client."
    )

    return results


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_multi_attack_test()