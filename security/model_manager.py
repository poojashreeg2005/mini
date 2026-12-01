from pathlib import Path
import joblib

from security.iot_inference import load_features_and_labels
from sklearn.ensemble import RandomForestClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_FILE = PROJECT_DIR / "data" / "training_pool.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_FILE = MODEL_DIR / "sentinelfl_rf.joblib"

RANDOM_SEED = 42


def train_and_save_model():
    X_train, y_train = load_features_and_labels(TRAIN_FILE)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        class_weight="balanced"
    )

    print("[SentinelFL] Training Random Forest...")
    model.fit(X_train, y_train)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "features": list(X_train.columns)
    }, MODEL_FILE)

    print(f"[SentinelFL] Model saved: {MODEL_FILE}")
    return model


def load_saved_model():
    if not MODEL_FILE.exists():
        train_and_save_model()

    saved = joblib.load(MODEL_FILE)

    return saved["model"], saved["features"]


if __name__ == "__main__":
    train_and_save_model()