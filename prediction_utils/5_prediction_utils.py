"""Standalone prediction helpers for MediPredict (no Streamlit required)."""
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch

from ann_model.DiabetesANN import DiabetesANN

SAVED_DIR = ROOT / "preprocessing" / "saved"
WEIGHTS_PATH = ROOT / "model_training" / "diabetes_model.pth"
DEFAULT_THRESHOLD = 0.45
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_AS_MISSING = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


@lru_cache(maxsize=1)
def load_preprocessors():
    imputer = joblib.load(SAVED_DIR / "imputer.pkl")
    scaler = joblib.load(SAVED_DIR / "scaler.pkl")
    return imputer, scaler


@lru_cache(maxsize=1)
def load_model():
    model = DiabetesANN()
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    state_dict = state.get("model_state_dict", state) if isinstance(state, dict) else state
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_input(user_data):
    arr = np.asarray(user_data, dtype=np.float32).reshape(1, -1)
    if arr.shape[1] != len(FEATURES):
        raise ValueError(f"Expected exactly {len(FEATURES)} features in dataset order.")

    row = pd.DataFrame(arr, columns=FEATURES, dtype=np.float32)
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)

    imputer, scaler = load_preprocessors()
    transformed = scaler.transform(imputer.transform(row))
    return torch.tensor(transformed, dtype=torch.float32)


def predict_diabetes(user_data, threshold=DEFAULT_THRESHOLD):
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    x = preprocess_input(user_data)
    model = load_model()
    with torch.no_grad():
        probability = float(torch.sigmoid(model(x)).flatten()[0])
    return {"probability": probability, "prediction": int(probability >= threshold)}


if __name__ == "__main__":
    sample_patient = [6.0, 148.0, 72.0, 35.0, 0.0, 33.6, 0.627, 50.0]
    result = predict_diabetes(sample_patient)
    label = "Diabetes" if result["prediction"] == 1 else "No diabetes"
    print(f"Sample prediction : {label}")
