
import time
from pathlib import Path

import numpy as np
import pandas as pd

from security.detection_logger import save_detection


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_DIR / "data" / "training_pool.csv"
TEST_FILE = PROJECT_DIR / "data" / "independent_test.csv"

LABEL_COLUMN = "Label"
RANDOM_SEED = 42


# --------------------------------------------------
# DATA PREPROCESSING
# --------------------------------------------------

def load_features_and_labels(file_path):

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Missing label column: {LABEL_COLUMN}")

    y = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")

    X = df.drop(columns=[LABEL_COLUMN]).apply(
        pd.to_numeric, errors="coerce"
    )

    X = X.replace([np.inf, -np.inf], np.nan)

    valid_rows = X.notna().all(axis=1)

    X = X.loc[valid_rows].reset_index(drop=True)
    y = y.loc[valid_rows].astype(int).reset_index(drop=True)

    if X.empty:
        raise ValueError("No valid feature records found.")

    return X, y


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

_model = None
_feature_columns = None


def get_model():

    global _model, _feature_columns

    if _model is not None:
        return _model

    from security.model_manager import load_saved_model

    _model, _feature_columns = load_saved_model()

    print("[IoT ML] Saved model loaded.")
    print("[IoT ML] Features:", len(_feature_columns))

    return _model


# --------------------------------------------------
# TRAFFIC SAMPLE SOURCE
# --------------------------------------------------

def get_traffic_sample():

    """
    Read one traffic feature record from independent_test.csv.

    Label is excluded from the model input.

    This is dataset traffic replay, not live network capture.
    """

    X_test, _ = load_features_and_labels(TEST_FILE)

    rng = np.random.default_rng()

    sample_index = int(rng.integers(0, len(X_test)))

    sample = X_test.iloc[[sample_index]].copy()

    return sample


# --------------------------------------------------
# INTRUSION DETECTION
# --------------------------------------------------

def predict_traffic(sample=None):

    # Load saved ML model
    model = get_model()

    # Get sample if none was supplied
    if sample is None:
        sample = get_traffic_sample()

    # Convert dictionary input into DataFrame
    if isinstance(sample, dict):
        sample = pd.DataFrame([sample])

    if not isinstance(sample, pd.DataFrame):
        raise TypeError(
            "Traffic sample must be a DataFrame or dictionary."
        )

    # Match the exact feature order used during training
    sample = sample.reindex(columns=_feature_columns)

    # Convert features to numeric
    sample = sample.apply(pd.to_numeric, errors="coerce")

    # Replace invalid values
    sample = sample.replace([np.inf, -np.inf], np.nan)

    # Validate sample
    if sample.isna().any().any():
        raise ValueError(
            "Traffic sample contains missing or invalid features."
        )

    # --------------------------------------------------
    # PREDICTION + INFERENCE TIME
    # --------------------------------------------------

    start_time = time.perf_counter()

    prediction = int(model.predict(sample)[0])

    probabilities = model.predict_proba(sample)[0]

    inference_ms = (
        time.perf_counter() - start_time
    ) * 1000

    # --------------------------------------------------
    # CONFIDENCE
    # --------------------------------------------------

    classes = list(model.classes_)

    confidence = float(
        probabilities[classes.index(prediction)]
    )

    # --------------------------------------------------
    # RESULT
    # --------------------------------------------------

    result = {
        "prediction": prediction,
        "label": "DDoS" if prediction == 1 else "NORMAL",
        "confidence": round(confidence * 100, 2),
        "detection": "ATTACK" if prediction == 1 else "BENIGN",
        "inference_ms": round(inference_ms, 3)
    }

    # --------------------------------------------------
    # SAVE DETECTION TO DATABASE
    # --------------------------------------------------

    save_detection(
        device="IoT Simulator",
        prediction=result["label"],
        confidence=result["confidence"],
        detection=result["detection"],
        source="independent_test_dataset_replay",
        inference_ms=result["inference_ms"]
    )

    return result


# --------------------------------------------------
# TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\n--- SENTINELFL IoT ML TEST ---")

    sample = get_traffic_sample()

    result = predict_traffic(sample)

    print("\nML PREDICTION:")
    print(result)

    print("\nNumber of input features:", sample.shape[1])

    print(
        "Label column included:",
        LABEL_COLUMN in sample.columns
    )
