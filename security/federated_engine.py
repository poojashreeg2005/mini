from pathlib import Path
import copy
import json
import time
from security.client_defense import ClientDefense
import numpy as np
import pandas as pd

from security.iot_inference import load_features_and_labels


# ==========================================================
# SENTINELFL - FEDERATED LEARNING ENGINE
# NumPy Neural Network + Federated Averaging (FedAvg)
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_DIR / "data" / "training_pool.csv"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"

RESULT_DIR = PROJECT_DIR / "results"
RESULT_FILE = RESULT_DIR / "federated_results.json"

MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "sentinelfl_federated_nn.npz"

PREDICTION_FILE = RESULT_DIR / "federated_test_predictions.csv"

RANDOM_SEED = 42

CLIENT_COUNT = 5
HIDDEN_SIZE = 32
LEARNING_RATE = 0.01
BATCH_SIZE = 128

THRESHOLD = 0.5


# ==========================================================
# CLIENT CONFIGURATION
# ==========================================================

CLIENTS = [
    "Smart Home",
    "Smart Campus",
    "Industrial IoT",
    "Healthcare IoT",
    "Smart City"
]

BENIGN_WEIGHTS = np.array([0.45, 0.25, 0.15, 0.10, 0.05])
ATTACK_WEIGHTS = np.array([0.05, 0.10, 0.15, 0.25, 0.45])


# ==========================================================
# DATA PREPARATION
# ==========================================================

def load_dataset(path):

    X, y = load_features_and_labels(path)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)

    # Binary classification: BENIGN=0, DDoS=1
    y = (y == 1).astype(np.float32)

    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return X, y


def normalize_data(X_train, X_test):

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_train = np.clip(X_train, -10, 10)
    X_test = np.clip(X_test, -10, 10)

    return X_train, X_test, mean, std


# ==========================================================
# NON-IID CLIENT PARTITIONING
# ==========================================================

def create_client_partitions(X, y, seed=RANDOM_SEED):

    rng = np.random.default_rng(seed)

    client_indices = [[] for _ in range(CLIENT_COUNT)]

    for class_label, weights in [
        (0, BENIGN_WEIGHTS),
        (1, ATTACK_WEIGHTS)
    ]:

        class_indices = np.where(y == class_label)[0]

        rng.shuffle(class_indices)

        allocations = rng.multinomial(
            len(class_indices),
            weights / weights.sum()
        )

        start = 0

        for client_id, count in enumerate(allocations):

            end = start + count

            client_indices[client_id].extend(
                class_indices[start:end].tolist()
            )

            start = end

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
# NEURAL NETWORK
# ==========================================================

def initialize_model(
    input_size,
    hidden_size=HIDDEN_SIZE,
    seed=RANDOM_SEED
):

    rng = np.random.default_rng(seed)

    W1 = rng.normal(
        0,
        np.sqrt(2.0 / (input_size + hidden_size)),
        (input_size, hidden_size)
    ).astype(np.float32)

    b1 = np.zeros(hidden_size, dtype=np.float32)

    W2 = rng.normal(
        0,
        np.sqrt(2.0 / (hidden_size + 1)),
        (hidden_size, 1)
    ).astype(np.float32)

    b2 = np.zeros(1, dtype=np.float32)

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2
    }


def sigmoid(x):

    x = np.clip(x, -40, 40)

    return 1.0 / (1.0 + np.exp(-x))


def forward(model, X):

    z1 = X @ model["W1"] + model["b1"]

    a1 = np.maximum(z1, 0)

    z2 = a1 @ model["W2"] + model["b2"]

    output = sigmoid(z2)

    return z1, a1, output


def calculate_loss(y, probabilities):

    y = y.reshape(-1, 1)

    probabilities = np.clip(
        probabilities,
        1e-7,
        1 - 1e-7
    )

    loss = -np.mean(
        y * np.log(probabilities)
        + (1 - y) * np.log(1 - probabilities)
    )

    return float(loss)
# ==========================================================
# LOCAL CLIENT TRAINING
# ==========================================================

def train_local_model(
    global_model,
    X,
    y,
    epochs=2,
    learning_rate=LEARNING_RATE,
    batch_size=BATCH_SIZE,
    seed=RANDOM_SEED
):

    model = copy.deepcopy(global_model)

    y = y.reshape(-1, 1)

    sample_count = len(X)

    if sample_count == 0:
        return model

    rng = np.random.default_rng(seed)

    for epoch in range(epochs):

        indices = rng.permutation(sample_count)

        X_epoch = X[indices]
        y_epoch = y[indices]

        for start in range(0, sample_count, batch_size):

            end = start + batch_size

            xb = X_epoch[start:end]
            yb = y_epoch[start:end]

            # Forward pass
            z1, a1, probabilities = forward(model, xb)

            # Binary cross-entropy gradient
            dz2 = probabilities - yb

            batch_count = len(xb)

            dW2 = (a1.T @ dz2) / batch_count
            db2 = np.mean(dz2, axis=0)

            da1 = dz2 @ model["W2"].T

            dz1 = da1 * (z1 > 0)

            dW1 = (xb.T @ dz1) / batch_count
            db1 = np.mean(dz1, axis=0)

            # SGD updates
            model["W1"] -= learning_rate * dW1
            model["b1"] -= learning_rate * db1

            model["W2"] -= learning_rate * dW2
            model["b2"] -= learning_rate * db2

    return model


# ==========================================================
# FEDERATED AVERAGING (FedAvg)
# ==========================================================

def aggregate_models(local_models, client_sizes):

    total_samples = sum(client_sizes)

    if total_samples == 0:
        raise ValueError("No client samples available for aggregation.")

    global_model = {}

    for key in local_models[0]:

        weighted_sum = np.zeros_like(local_models[0][key])

        for model, size in zip(local_models, client_sizes):

            weight = size / total_samples

            weighted_sum += model[key] * weight

        global_model[key] = weighted_sum

    return global_model


# ==========================================================
# ADAPTIVE SECURITY UTILITIES
# ==========================================================

PARAMETER_KEYS = ["W1", "b1", "W2", "b2"]
MAD_NORMALIZER = 1.4826
ADAPTIVE_MAD_FACTOR = 3.0
DEFAULT_CLIP_NORM = 2.0


def calculate_model_update(global_model, local_model):
    """Return local-minus-global parameter updates as float64 arrays."""

    return {
        key: (
            local_model[key] - global_model[key]
        ).astype(np.float64)
        for key in PARAMETER_KEYS
    }


def flatten_update(update):
    """Flatten a model update dictionary in a stable parameter order."""

    return np.concatenate([
        update[key].reshape(-1)
        for key in PARAMETER_KEYS
    ])


def vector_to_update(vector, template_model):
    """Reconstruct update tensors from a flattened vector."""

    result = {}
    offset = 0

    for key in PARAMETER_KEYS:

        shape = template_model[key].shape
        size = template_model[key].size

        result[key] = (
            vector[offset:offset + size]
            .reshape(shape)
            .astype(np.float32)
        )

        offset += size

    if offset != len(vector):
        raise ValueError(
            "Update vector length does not match model parameters."
        )

    return result


def calculate_update_norm(update_vector):

    return float(
        np.linalg.norm(update_vector)
    )


def calculate_reference_update(update_vectors):
    """Coordinate-wise median reference update."""

    return np.median(
        np.vstack(update_vectors),
        axis=0
    )


def calculate_deviation(update_vector, reference_update):

    return float(
        np.linalg.norm(
            update_vector - reference_update
        )
    )


def calculate_adaptive_threshold(
    values,
    mad_factor=ADAPTIVE_MAD_FACTOR,
    floor=1e-6
):
    """Median + scaled MAD threshold with a nonzero safety floor."""

    values = np.asarray(
        values,
        dtype=np.float64
    )

    if values.size == 0:

        return {
            "median": 0.0,
            "mad": 0.0,
            "robust_std": 0.0,
            "threshold": float(floor)
        }

    median_value = float(
        np.median(values)
    )

    mad = float(
        np.median(
            np.abs(values - median_value)
        )
    )

    robust_std = MAD_NORMALIZER * mad

    threshold = (
        median_value
        + mad_factor * robust_std
    )

    # MAD can be zero for small client counts.
    # A small relative allowance avoids rejecting every
    # non-identical benign update when MAD collapses.
    threshold = max(
        threshold,
        median_value * 1.10,
        floor
    )

    return {
        "median": median_value,
        "mad": mad,
        "robust_std": robust_std,
        "threshold": float(threshold)
    }


def clip_update_vector(
    update_vector,
    max_norm=DEFAULT_CLIP_NORM
):
    """Limit an accepted update's L2 norm without changing its direction."""

    vector = np.asarray(
        update_vector,
        dtype=np.float64
    ).copy()

    norm = float(
        np.linalg.norm(vector)
    )

    if max_norm <= 0:
        raise ValueError("max_norm must be positive.")

    if norm > max_norm:

        vector *= (
            max_norm / (norm + 1e-12)
        )

    return (
        vector,
        norm,
        float(np.linalg.norm(vector))
    )


def aggregate_accepted_updates(
    global_model,
    accepted_models,
    accepted_sizes,
    aggregation_method="fedavg",
    clip_norm=DEFAULT_CLIP_NORM
):
    """Clip accepted client updates and aggregate by FedAvg or coordinate median."""

    if not accepted_models:

        return (
            copy.deepcopy(global_model),
            {
                "aggregation_method": aggregation_method,
                "clipped_clients": [],
                "pre_clip_norms": {},
                "post_clip_norms": {}
            }
        )

    clipped_models = []
    clipped_clients = []

    pre_clip_norms = {}
    post_clip_norms = {}

    for index, (local_model, size) in enumerate(
        zip(accepted_models, accepted_sizes)
    ):

        raw_update = calculate_model_update(
            global_model,
            local_model
        )

        raw_vector = flatten_update(
            raw_update
        )

        (
            clipped_vector,
            pre_norm,
            post_norm
        ) = clip_update_vector(
            raw_vector,
            clip_norm
        )

        clipped_update = vector_to_update(
            clipped_vector,
            global_model
        )

        clipped_model = {
            key: (
                global_model[key]
                + clipped_update[key]
            ).astype(np.float32)
            for key in PARAMETER_KEYS
        }

        clipped_models.append(
            clipped_model
        )

        pre_clip_norms[str(index)] = round(
            pre_norm, 8
        )

        post_clip_norms[str(index)] = round(
            post_norm, 8
        )

        if pre_norm > clip_norm:

            clipped_clients.append(index)

    method = aggregation_method.lower().strip()

    if method == "fedavg":

        updated_global = aggregate_models(
            clipped_models,
            accepted_sizes
        )

    elif method in {
        "coordinate_median",
        "median"
    }:

        update_dicts = [
            calculate_model_update(
                global_model,
                model
            )
            for model in clipped_models
        ]

        median_update = {}

        for key in PARAMETER_KEYS:

            median_update[key] = np.median(
                np.stack([
                    update[key]
                    for update in update_dicts
                ], axis=0),
                axis=0
            ).astype(np.float32)

        updated_global = {

            key: (
                global_model[key]
                + median_update[key]
            ).astype(np.float32)

            for key in PARAMETER_KEYS
        }

    else:

        raise ValueError(
            "aggregation_method must be "
            "'fedavg' or 'coordinate_median'."
        )

    diagnostics = {

        "aggregation_method": method,

        "clip_norm": float(clip_norm),

        "clipped_client_indices": clipped_clients,

        "pre_clip_norms": pre_clip_norms,

        "post_clip_norms": post_clip_norms,
    }

    return updated_global, diagnostics
# ==========================================================
# ADAPTIVE CLIENT INSPECTION
# ==========================================================

def inspect_round_updates(
    global_model,
    local_models,
    client_ids,
    client_sizes,
    defense,
    trusted_norm_history=None,
    trusted_deviation_history=None
):
    """Inspect updates, apply adaptive MAD checks, and retain accepted models.

    Threshold calibration uses only historical accepted-update values
    when available. On the first round, current-round robust statistics
    are used.
    """

    trusted_norm_history = list(
        trusted_norm_history or []
    )

    trusted_deviation_history = list(
        trusted_deviation_history or []
    )

    update_vectors = [

        flatten_update(
            calculate_model_update(
                global_model,
                model
            )
        )

        for model in local_models
    ]

    update_norms = [
        calculate_update_norm(vector)
        for vector in update_vectors
    ]

    reference_update = calculate_reference_update(
        update_vectors
    )

    deviations = [
        calculate_deviation(
            vector,
            reference_update
        )
        for vector in update_vectors
    ]

    # Calibrate from previously accepted updates when available,
    # not from the current round.
    norm_calibration_values = (
        trusted_norm_history
        if trusted_norm_history
        else update_norms
    )

    deviation_calibration_values = (
        trusted_deviation_history
        if trusted_deviation_history
        else deviations
    )

    norm_calibration = calculate_adaptive_threshold(
        norm_calibration_values
    )

    deviation_calibration = calculate_adaptive_threshold(
        deviation_calibration_values
    )

    norm_threshold = max(
        norm_calibration["threshold"],
        1e-6
    )

    deviation_threshold = max(
        deviation_calibration["threshold"],
        1e-6
    )

    # Apply thresholds to the existing ClientDefense object.
    # Fall back to setting public attributes if setter is absent.
    if hasattr(
        defense,
        "set_adaptive_thresholds"
    ):

        defense.set_adaptive_thresholds(
            norm_threshold,
            deviation_threshold
        )

    else:

        defense.max_update_norm = norm_threshold
        defense.max_deviation = deviation_threshold

    accepted_models = []
    accepted_sizes = []
    accepted_vectors = []

    security_results = []

    for i, client_id in enumerate(client_ids):

        result = defense.evaluate_update(
            client_id=client_id,
            update=update_vectors[i],
            reference_update=reference_update,
        )

        result["client_id"] = client_id

        result["update_norm"] = round(
            update_norms[i], 8
        )

        result["deviation"] = round(
            deviations[i], 8
        )

        result["norm_threshold"] = round(
            norm_threshold, 8
        )

        result["deviation_threshold"] = round(
            deviation_threshold, 8
        )

        result["samples"] = int(
            client_sizes[i]
        )

        if result.get("accepted", False):

            accepted_models.append(
                local_models[i]
            )

            accepted_sizes.append(
                client_sizes[i]
            )

            accepted_vectors.append(
                update_vectors[i]
            )

        security_results.append(result)

    adaptive_thresholds = {

        "norm": norm_calibration,

        "deviation": deviation_calibration,

        "calibration_source": (
            "historical_accepted_updates"
            if trusted_norm_history
            else "first_round_current_updates"
        ),
    }

    return (
        accepted_models,
        accepted_sizes,
        security_results,
        adaptive_thresholds,
        accepted_vectors
    )


# ==========================================================
# GLOBAL EVALUATION
# ==========================================================

def evaluate_model(model, X, y):

    _, _, probabilities = forward(
        model,
        X
    )

    probabilities = probabilities.reshape(-1)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(np.int32)

    y = y.astype(np.int32)

    accuracy = float(
        np.mean(predictions == y) * 100
    )

    tp = int(
        np.sum((predictions == 1) & (y == 1))
    )

    tn = int(
        np.sum((predictions == 0) & (y == 0))
    )

    fp = int(
        np.sum((predictions == 1) & (y == 0))
    )

    fn = int(
        np.sum((predictions == 0) & (y == 1))
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    false_positive_rate = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else 0.0
    )

    loss = calculate_loss(
        y,
        probabilities.reshape(-1, 1)
    )

    return {

        "accuracy": round(accuracy, 4),

        "precision": round(precision * 100, 4),

        "recall": round(recall * 100, 4),

        "f1_score": round(f1 * 100, 4),

        "specificity": round(specificity * 100, 4),

        "false_positive_rate": round(
            false_positive_rate * 100, 4
        ),

        "false_negative_rate": round(
            false_negative_rate * 100, 4
        ),

        "loss": round(loss, 6),

        "true_positives": tp,

        "true_negatives": tn,

        "false_positives": fp,

        "false_negatives": fn,

        "total_samples": int(len(y)),

        "benign_samples": int(np.sum(y == 0)),

        "attack_samples": int(np.sum(y == 1))
    }


# ==========================================================
# SAVE FEDERATED MODEL
# ==========================================================

def save_federated_model(
    model,
    mean,
    std,
    feature_count
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        MODEL_FILE,
        W1=model["W1"],
        b1=model["b1"],
        W2=model["W2"],
        b2=model["b2"],
        mean=mean,
        std=std,
        feature_count=np.array(feature_count),
        hidden_size=np.array(HIDDEN_SIZE),
        threshold=np.array(THRESHOLD)
    )

    print(
        f"Federated model saved: {MODEL_FILE}"
    )


# ==========================================================
# SAVE INDEPENDENT TEST PREDICTIONS
# ==========================================================

def save_test_predictions(
    model,
    X_test,
    y_test
):

    _, _, probabilities = forward(
        model,
        X_test
    )

    probabilities = probabilities.reshape(-1)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(np.int32)

    prediction_df = pd.DataFrame({

        "actual_label": y_test.astype(np.int32),

        "predicted_label": predictions,

        "attack_probability": np.round(
            probabilities, 6
        ),

        "actual_class": np.where(
            y_test == 1,
            "ATTACK",
            "BENIGN"
        ),

        "predicted_class": np.where(
            predictions == 1,
            "ATTACK",
            "BENIGN"
        ),

        "correct_prediction": (
            predictions == y_test
        )
    })

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df.to_csv(
        PREDICTION_FILE,
        index=False
    )

    print(
        f"Test predictions saved: {PREDICTION_FILE}"
    )
    # ==========================================================
# FEDERATED TRAINING
# ==========================================================

def run_federated_training(
    rounds=5,
    local_epochs=2
):

    if rounds < 1:
        raise ValueError("rounds must be at least 1")

    if local_epochs < 1:
        raise ValueError("local_epochs must be at least 1")

    start_time = time.time()

    print("\n======================================")
    print(" SENTINELFL FEDERATED TRAINING")
    print("======================================")

    # Load datasets
    X_train, y_train = load_dataset(TRAIN_FILE)
    X_test, y_test = load_dataset(TEST_FILE)

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # Normalize using training data only
    X_train, X_test, mean, std = normalize_data(
        X_train,
        X_test
    )

    # Simulated non-IID client partitions
    partitions = create_client_partitions(
        X_train,
        y_train,
        seed=RANDOM_SEED
    )

    for i, partition in enumerate(partitions):

        attack_count = int(
            np.sum(partition["y"] == 1)
        )

        benign_count = int(
            np.sum(partition["y"] == 0)
        )

        print(
            f"{CLIENTS[i]} | "
            f"Samples: {partition['samples']} | "
            f"Benign: {benign_count} | "
            f"Attacks: {attack_count}"
        )

    # Initialize global model
    global_model = initialize_model(
        input_size=X_train.shape[1],
        seed=RANDOM_SEED
    )

    # Persistent adaptive defense state across all federated rounds
    defense = ClientDefense(
        max_update_norm=50.0,
        max_deviation=30.0,
        min_trust=30.0,
        quarantine_threshold=2,
    )

    print("\nAdaptive Client Defense initialized.")

    history = []
    security_history = []

    trusted_norm_history = []
    trusted_deviation_history = []

    CLIP_NORM = DEFAULT_CLIP_NORM

    AGGREGATION_METHOD = "fedavg"

    # Change to "coordinate_median" to test robust aggregation

    # Initial evaluation
    initial_metrics = evaluate_model(
        global_model,
        X_test,
        y_test,
    )

    print(
        f"\nInitial Global Accuracy: "
        f"{initial_metrics['accuracy']}%"
    )

    # ======================================================
    # FEDERATED ROUNDS WITH ADAPTIVE DEFENSE
    # ======================================================

    for round_number in range(1, rounds + 1):

        print(
            f"\n--- Federated Round "
            f"{round_number}/{rounds} ---"
        )

        round_start = time.time()

        # --------------------------------------------------
        # 1. Filter eligible clients
        # --------------------------------------------------

        all_client_ids = CLIENTS.copy()

        eligibility = defense.filter_training_clients(
            all_client_ids
        )

        eligible_clients = eligibility["eligible"]

        blocked_clients = eligibility["blocked"]

        print("Eligible clients:", eligible_clients)
        print("Blocked clients:", blocked_clients)

        local_models = []
        client_sizes = []
        client_ids = []
        client_metrics = []

        # --------------------------------------------------
        # 2. Local training
        # --------------------------------------------------

        for client_name in eligible_clients:

            client_index = CLIENTS.index(client_name)

            partition = partitions[client_index]

            local_start = time.time()

            client_seed = (
                RANDOM_SEED
                + round_number * CLIENT_COUNT
                + client_index
            )

            local_model = train_local_model(
                global_model=global_model,
                X=partition["X"],
                y=partition["y"],
                epochs=local_epochs,
                seed=client_seed,
            )

            local_models.append(local_model)

            client_sizes.append(
                partition["samples"]
            )

            client_ids.append(client_name)

            local_result = evaluate_model(
                local_model,
                partition["X"],
                partition["y"],
            )

            client_metrics.append({
                "client": client_name,
                "samples": partition["samples"],
                "accuracy": local_result["accuracy"],
                "f1_score": local_result["f1_score"],
                "training_time_seconds": round(
                    time.time() - local_start,
                    3,
                ),
            })

            print(
                f"{client_name} trained | "
                f"Local accuracy: {local_result['accuracy']}% | "
                f"Time: {time.time() - local_start:.2f}s"
            )

        # --------------------------------------------------
        # 3. Security inspection
        # --------------------------------------------------

        if not local_models:

            print(
                "No eligible clients. "
                "Global model unchanged."
            )

            round_security = {
                "round": round_number,
                "accepted_clients": [],
                "rejected_clients": [],
                "blocked_clients": blocked_clients,
                "security_results": [],
                "adaptive_thresholds": None,
                "aggregation_performed": False,
                "aggregation_diagnostics": {
                    "aggregation_method": AGGREGATION_METHOD,
                    "clip_norm": CLIP_NORM,
                    "clipped_client_indices": [],
                    "pre_clip_norms": {},
                    "post_clip_norms": {},
                },
            }

            security_history.append(
                round_security
            )

        else:

            (
                accepted_models,
                accepted_sizes,
                security_results,
                adaptive_thresholds,
                accepted_update_vectors,
            ) = inspect_round_updates(
                global_model=global_model,
                local_models=local_models,
                client_ids=client_ids,
                client_sizes=client_sizes,
                defense=defense,
                trusted_norm_history=trusted_norm_history,
                trusted_deviation_history=trusted_deviation_history,
            )

            accepted_clients = [
                result["client_id"]
                for result in security_results
                if result["accepted"]
            ]

            rejected_clients = [
                result["client_id"]
                for result in security_results
                if not result["accepted"]
            ]

            print("\nSecurity inspection:")

            for result in security_results:

                print(
                    f"{result['client_id']} | "
                    f"Accepted: {result['accepted']} | "
                    f"Norm: {result['update_norm']} | "
                    f"Deviation: {result['deviation']} | "
                    f"Trust: {result['trust_score']} | "
                    f"Status: {result['status']} | "
                    f"Reasons: {result['reasons']}"
                )
                            # --------------------------------------------------
            # 4. Update trusted calibration history
            # --------------------------------------------------

            for accepted_vector, security_result in zip(
                accepted_update_vectors,
                [
                    result for result in security_results
                    if result.get("accepted", False)
                ],
            ):

                trusted_norm_history.append(
                    calculate_update_norm(
                        accepted_vector
                    )
                )

                # Accepted vectors are compared with this
                # round's median; retain distances for
                # future threshold calibration.
                trusted_deviation_history.append(
                    calculate_deviation(
                        accepted_vector,
                        calculate_reference_update(
                            accepted_update_vectors
                        )
                    )
                )

            trusted_norm_history = (
                trusted_norm_history[-100:]
            )

            trusted_deviation_history = (
                trusted_deviation_history[-100:]
            )

            # --------------------------------------------------
            # 5. Safe aggregation
            # --------------------------------------------------

            if accepted_models:

                global_model, aggregation_diagnostics = (
                    aggregate_accepted_updates(
                        global_model=global_model,
                        accepted_models=accepted_models,
                        accepted_sizes=accepted_sizes,
                        aggregation_method=AGGREGATION_METHOD,
                        clip_norm=CLIP_NORM,
                    )
                )

                aggregation_performed = True

                print(
                    f"\n{AGGREGATION_METHOD} performed using "
                    f"{len(accepted_models)} accepted clients. "
                    f"Clipped updates: "
                    f"{len(aggregation_diagnostics['clipped_client_indices'])}"
                )

            else:

                aggregation_performed = False

                aggregation_diagnostics = {
                    "aggregation_method": AGGREGATION_METHOD,
                    "clip_norm": CLIP_NORM,
                    "clipped_client_indices": [],
                    "pre_clip_norms": {},
                    "post_clip_norms": {},
                }

                print(
                    "\nAll updates were rejected. "
                    "Global model unchanged."
                )

            round_security = {

                "round": round_number,

                "accepted_clients": accepted_clients,

                "rejected_clients": rejected_clients,

                "blocked_clients": blocked_clients,

                "security_results": security_results,

                "adaptive_thresholds": adaptive_thresholds,

                "aggregation_performed": aggregation_performed,

                "aggregation_diagnostics": aggregation_diagnostics,

                "accepted_client_count": len(accepted_models),

                "rejected_client_count": len(rejected_clients),
            }

            security_history.append(
                round_security
            )

        # --------------------------------------------------
        # 5. Global evaluation
        # --------------------------------------------------

        global_metrics = evaluate_model(
            global_model,
            X_test,
            y_test,
        )

        round_duration = time.time() - round_start

        round_result = {

            "round": round_number,

            "global_metrics": global_metrics,

            "client_metrics": client_metrics,

            "participating_clients": len(client_ids),

            "accepted_clients": (
                len(round_security["accepted_clients"])
            ),

            "rejected_clients": (
                len(round_security["rejected_clients"])
            ),

            "aggregation_performed": (
                round_security["aggregation_performed"]
            ),

            "aggregation_diagnostics": (
                round_security.get(
                    "aggregation_diagnostics",
                    {}
                )
            ),

            "round_time_seconds": round_duration,
        }

        history.append(round_result)

        # --------------------------------------------------
        # 6. Round reporting
        # --------------------------------------------------

        print(
            f"\nGlobal Accuracy: "
            f"{global_metrics['accuracy']}%"
        )

        print(
            f"Global F1 Score: "
            f"{global_metrics['f1_score']}%"
        )

        print(
            f"Global Specificity: "
            f"{global_metrics['specificity']}%"
        )

        print(
            f"False Positive Rate: "
            f"{global_metrics['false_positive_rate']}%"
        )

        print(
            f"False Negative Rate: "
            f"{global_metrics['false_negative_rate']}%"
        )

        print(
            f"Global Loss: "
            f"{global_metrics['loss']}"
        )

        print(
            f"Accepted clients: "
            f"{round_result['accepted_clients']}"
        )

        print(
            f"Rejected clients: "
            f"{round_result['rejected_clients']}"
        )

        print(
            f"Aggregation performed: "
            f"{round_result['aggregation_performed']}"
        )

        print(
            f"Round duration: "
            f"{round_duration:.2f}s"
        )


    # Final results
    final_metrics = (
        history[-1]["global_metrics"]
        if history
        else initial_metrics
    )

    # Save model weights and preprocessing parameters
    save_federated_model(
        global_model,
        mean,
        std,
        X_train.shape[1]
    )

    # Save test predictions
    save_test_predictions(
        global_model,
        X_test,
        y_test
    )
    results = {
        "status": "success",
        "algorithm": "FedAvg",
        "model": "NumPy Neural Network",
        "client_count": CLIENT_COUNT,
        "rounds": rounds,
        "local_epochs": local_epochs,
        "feature_count": int(X_train.shape[1]),
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "threshold": THRESHOLD,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "history": history,
        "security_history": security_history,
        "security_configuration": {
            "adaptive_mad_factor": ADAPTIVE_MAD_FACTOR,
            "clip_norm": CLIP_NORM,
            "aggregation_method": AGGREGATION_METHOD,
            "threshold_calibration": (
                "historical accepted updates after first round; "
                "first-round robust calibration"
            ),
        },
        "total_training_time_seconds": round(
            time.time() - start_time, 3
        ),
        "artifacts": {
            "model_file": str(
                MODEL_FILE.relative_to(PROJECT_DIR)
            ),
            "predictions_file": str(
                PREDICTION_FILE.relative_to(PROJECT_DIR)
            )
        }
    }

    # Save results
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(RESULT_FILE, "w") as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("\n======================================")
    print(" FEDERATED TRAINING COMPLETED")
    print("======================================")

    print(
        f"Initial Accuracy: "
        f"{initial_metrics['accuracy']}%"
    )

    print(
        f"Final Accuracy: "
        f"{final_metrics['accuracy']}%"
    )

    print(
        f"Final F1 Score: "
        f"{final_metrics['f1_score']}%"
    )

    print(
        f"Specificity: "
        f"{final_metrics['specificity']}%"
    )

    print(
        f"False Positive Rate: "
        f"{final_metrics['false_positive_rate']}%"
    )

    print(
        f"False Negative Rate: "
        f"{final_metrics['false_negative_rate']}%"
    )

    print(
        f"Training Time: "
        f"{results['total_training_time_seconds']} seconds"
    )

    print(
        f"Results saved to: {RESULT_FILE}"
    )

    return results


# ==========================================================
# DIRECT EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_federated_training(
        rounds=5,
        local_epochs=2
    )