
from pathlib import Path
import json
import time

import numpy as np

from security.iot_inference import load_features_and_labels
from security.federated_engine import (
    normalize_data,
    initialize_model,
    forward,
    sigmoid,
    calculate_loss,
    train_local_model,
    evaluate_model,
    RANDOM_SEED,
    HIDDEN_SIZE,
    LEARNING_RATE,
    BATCH_SIZE,
    THRESHOLD
)


# ==========================================================
# SENTINELFL - CENTRALIZED NEURAL NETWORK BASELINE
# Same NN architecture as federated model, trained centrally
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_DIR / "data" / "training_pool.csv"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"

RESULT_DIR = PROJECT_DIR / "results"

RESULT_FILE = RESULT_DIR / "centralized_nn_results.json"

MODEL_FILE = PROJECT_DIR / "models" / "sentinelfl_centralized_nn.npz"

PREDICTION_FILE = RESULT_DIR / "centralized_nn_test_predictions.csv"

EPOCHS = 10


# ==========================================================
# DATA LOADING
# ==========================================================

def load_dataset(path):

    X, y = load_features_and_labels(path)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).reshape(-1)

    y = (y == 1).astype(np.float32)

    X = np.nan_to_num(
        X,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return X, y


# ==========================================================
# CENTRALIZED MODEL TRAINING
# ==========================================================

def train_centralized_model(
    X,
    y,
    epochs=EPOCHS
):

    # Initialize the same architecture used in federated learning
    model = initialize_model(
        input_size=X.shape[1],
        hidden_size=HIDDEN_SIZE,
        seed=RANDOM_SEED
    )

    # Train on the entire training dataset centrally
    model = train_local_model(
        global_model=model,
        X=X,
        y=y,
        epochs=epochs,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED
    )

    return model


# ==========================================================
# SAVE CENTRALIZED MODEL
# ==========================================================

def save_centralized_model(model, mean, std, feature_count):

    MODEL_FILE.parent.mkdir(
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

    print(f"Centralized NN model saved: {MODEL_FILE}")


# ==========================================================
# SAVE TEST PREDICTIONS
# ==========================================================

def save_predictions(model, X_test, y_test):

    _, _, probabilities = forward(
        model,
        X_test
    )

    probabilities = probabilities.reshape(-1)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(np.int32)

    import pandas as pd

    prediction_df = pd.DataFrame({
        "actual_label": y_test.astype(np.int32),
        "predicted_label": predictions,
        "attack_probability": np.round(probabilities, 6),
        "actual_class": np.where(
            y_test == 1, "ATTACK", "BENIGN"
        ),
        "predicted_class": np.where(
            predictions == 1, "ATTACK", "BENIGN"
        ),
        "correct_prediction": predictions == y_test
    })

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df.to_csv(
        PREDICTION_FILE,
        index=False
    )

    print(f"Centralized NN predictions saved: {PREDICTION_FILE}")


# ==========================================================
# MAIN EXPERIMENT
# ==========================================================

def run_centralized_nn():

    total_start = time.time()

    print("\n======================================")
    print(" SENTINELFL CENTRALIZED NN TRAINING")
    print("======================================")

    # Load datasets
    X_train, y_train = load_dataset(TRAIN_FILE)
    X_test, y_test = load_dataset(TEST_FILE)

    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Feature count: {X_train.shape[1]}")

    # Same preprocessing as federated learning
    X_train, X_test, mean, std = normalize_data(
        X_train,
        X_test
    )

    # Initialize centralized NN
    model = initialize_model(
        input_size=X_train.shape[1],
        hidden_size=HIDDEN_SIZE,
        seed=RANDOM_SEED
    )

    # Evaluate before training
    initial_metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    print(
        f"\nInitial Accuracy: "
        f"{initial_metrics['accuracy']}%"
    )

    print("\nTraining centralized neural network...")
    print(f"Epochs: {EPOCHS}")
    print(f"Hidden layer size: {HIDDEN_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Batch size: {BATCH_SIZE}")

    training_start = time.time()

    model = train_local_model(
        global_model=model,
        X=X_train,
        y=y_train,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        seed=RANDOM_SEED
    )

    training_time = time.time() - training_start

    # Evaluate trained model on independent test data
    final_metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    # Save model and predictions
    save_centralized_model(
        model,
        mean,
        std,
        X_train.shape[1]
    )

    save_predictions(
        model,
        X_test,
        y_test
    )

    total_time = time.time() - total_start

    # Experiment results
    results = {
        "status": "success",
        "algorithm": "Centralized Training",
        "model": "NumPy Neural Network",
        "architecture": {
            "input_features": int(X_train.shape[1]),
            "hidden_layer": HIDDEN_SIZE,
            "hidden_activation": "ReLU",
            "output_layer": 1,
            "output_activation": "Sigmoid"
        },
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "training_time_seconds": round(training_time, 4),
        "total_execution_time_seconds": round(total_time, 4),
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
    print(" CENTRALIZED NN TRAINING COMPLETED")
    print("======================================")

    print(f"Accuracy: {final_metrics['accuracy']}%")
    print(f"Precision: {final_metrics['precision']}%")
    print(f"Recall: {final_metrics['recall']}%")
    print(f"F1 Score: {final_metrics['f1_score']}%")
    print(f"Specificity: {final_metrics['specificity']}%")
    print(f"False Positive Rate: {final_metrics['false_positive_rate']}%")
    print(f"False Negative Rate: {final_metrics['false_negative_rate']}%")
    print(f"Loss: {final_metrics['loss']}")

    print("\nConfusion Matrix Values:")
    print(f"True Positives: {final_metrics['true_positives']}")
    print(f"True Negatives: {final_metrics['true_negatives']}")
    print(f"False Positives: {final_metrics['false_positives']}")
    print(f"False Negatives: {final_metrics['false_negatives']}")

    print(f"\nTraining Time: {training_time:.4f} seconds")
    print(f"Total Execution Time: {total_time:.4f} seconds")

    print(f"\nResults saved to: {RESULT_FILE}")

    return results


# ==========================================================
# DIRECT EXECUTION
# ==========================================================

if __name__ == "__main__":

    run_centralized_nn()
