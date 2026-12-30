from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from ann_model.DiabetesANN import DiabetesANN

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "diabetes.csv"
SAVED_PATH = ROOT / "preprocessing" / "saved"
WEIGHTS_PATH = ROOT / "model_training" / "diabetes_model.pth"
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_MISSING = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI",
]
THRESHOLD = 0.45
LABELS = {
    "Pregnancies": "Pregnancies",
    "Glucose": "Glucose (mg/dL)",
    "BloodPressure": "Blood pressure (mmHg)",
    "SkinThickness": "Skin thickness (mm)",
    "Insulin": "Insulin (mu U/ml)",
    "BMI": "BMI (kg/m²)",
    "DiabetesPedigreeFunction": "Diabetes pedigree function",
    "Age": "Age (years)",
}
RANGES = {
    "Pregnancies": (0.0, 20.0), "Glucose": (1.0, 250.0),
    "BloodPressure": (1.0, 150.0), "SkinThickness": (0.0, 120.0),
    "Insulin": (0.0, 1000.0), "BMI": (1.0, 80.0),
    "DiabetesPedigreeFunction": (0.0, 3.0), "Age": (18.0, 120.0),
}


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def inject_global_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
        :root { --ink:#132238; --muted:#607089; --brand:#0b7285; --accent:#2a9d8f; --soft:#f3f8fa; }
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background: linear-gradient(135deg,#f7fbfc 0%,#eef7f7 48%,#f8fbfd 100%); color:var(--ink); }
        [data-testid="stSidebar"] { background: linear-gradient(180deg,#0b2635 0%,#123e50 100%); }
        [data-testid="stSidebar"] * { color:#eaf6f7 !important; }
        [data-testid="stSidebar"] .stRadio label { padding: .5rem .65rem; border-radius: 10px; }
        [data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.12); }
        .hero { padding: 2rem 2.2rem; border-radius: 24px; color:white; background: radial-gradient(circle at 88% 10%,rgba(80,220,198,.30),transparent 28%), linear-gradient(120deg,#0b2635,#0b7285 70%,#2a9d8f); box-shadow:0 18px 40px rgba(11,114,133,.16); margin-bottom:1.35rem; }
        .hero h1 { font-size:2.55rem; line-height:1.1; margin:0 0 .55rem; font-weight:800; }
        .hero p { max-width:720px; margin:0; color:#d9f6f4; font-size:1.05rem; }
        .eyebrow { letter-spacing:.16em; text-transform:uppercase; font-size:.72rem; font-weight:700; color:#96efe0; margin-bottom:.65rem; }
        .card { background:rgba(255,255,255,.90); border:1px solid #dbecef; border-radius:18px; padding:1.25rem 1.35rem; box-shadow:0 8px 26px rgba(19,34,56,.06); }
        .metric-card { background:white; border:1px solid #dbecef; border-radius:16px; padding:1rem 1.1rem; box-shadow:0 6px 18px rgba(19,34,56,.05); }
        .metric-label { color:#607089; font-size:.8rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }
        .metric-value { color:#0b7285; font-size:1.65rem; font-weight:800; margin-top:.15rem; }
        .result-positive { border-left:6px solid #e76f51; background:#fff6f3; padding:1rem 1.15rem; border-radius:12px; }
        .result-negative { border-left:6px solid #2a9d8f; background:#effbf8; padding:1rem 1.15rem; border-radius:12px; }
        .small-muted { color:#607089; font-size:.86rem; }
        div[data-testid="stForm"] { background:rgba(255,255,255,.76); border:1px solid #dbecef; border-radius:18px; padding:1.2rem; }
        .stButton > button, .stFormSubmitButton > button { border-radius:10px; font-weight:700; border:0; background:#0b7285; color:white; padding:.65rem 1rem; }
        .stButton > button:hover, .stFormSubmitButton > button:hover { background:#075b6a; color:white; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data

def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource

def load_artifacts() -> tuple[Any, Any, DiabetesANN]:
    imputer = joblib.load(SAVED_PATH / "imputer.pkl")
    scaler = joblib.load(SAVED_PATH / "scaler.pkl")
    model = DiabetesANN()
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state) if isinstance(state, dict) else state)
    model.eval()
    return imputer, scaler, model


def artifacts_ready() -> tuple[bool, str]:
    missing = [str(p.relative_to(ROOT)) for p in [SAVED_PATH / "imputer.pkl", SAVED_PATH / "scaler.pkl", WEIGHTS_PATH] if not p.exists()]
    if missing:
        return False, "Missing artifacts: " + ", ".join(missing)
    return True, ""


def validate_inputs(values: dict[str, float]) -> list[str]:
    errors = []
    for name in FEATURES:
        value = values.get(name)
        if value is None or not np.isfinite(value):
            errors.append(f"{LABELS[name]} is required.")
            continue
        low, high = RANGES[name]
        if value < low or value > high:
            errors.append(f"{LABELS[name]} must be between {low:g} and {high:g}.")
    return errors


def predict(values: dict[str, float]) -> dict[str, float | int | str]:
    imputer, scaler, model = load_artifacts()
    row = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES, dtype=np.float32)
    row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, np.nan)
    x = scaler.transform(imputer.transform(row))
    with torch.no_grad():
        probability = float(torch.sigmoid(model(torch.tensor(x, dtype=torch.float32))).flatten()[0])
    prediction = int(probability >= THRESHOLD)
    if probability < 0.30:
        band = "Lower likelihood"
    elif probability < 0.60:
        band = "Intermediate likelihood"
    else:
        band = "Higher likelihood"
    return {"probability": probability, "prediction": prediction, "band": band}


def metric_card(label: str, value: str, caption: str = "") -> None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="small-muted">{caption}</div></div>', unsafe_allow_html=True)


def model_outputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    data = np.load(SAVED_PATH / "processed_data.npz")
    _, _, model = load_artifacts()
    x_test = torch.tensor(data["X_test"], dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(x_test)).flatten().numpy()
    y_true = data["y_test"].astype(int).reshape(-1)
    y_pred = (probs >= THRESHOLD).astype(int)
    frame = pd.DataFrame({"actual": y_true, "probability": probs, "predicted": y_pred})
    return frame, y_true, y_pred


def get_metrics(outputs: tuple[pd.DataFrame, np.ndarray, np.ndarray] | None = None) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    frame, y_true, y_pred = outputs if outputs is not None else model_outputs()
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, frame["probability"])),
    }


def roc_figure(frame: pd.DataFrame) -> go.Figure:
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(frame["actual"], frame["probability"])
    auc = roc_auc_score(frame["actual"], frame["probability"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC {auc:.2f})", line=dict(color="#0b7285", width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline", line=dict(color="#9aa9b8", dash="dash")))
    fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate", template="plotly_white", height=390, margin=dict(l=20, r=20, t=35, b=20), legend=dict(orientation="h", y=1.1))
    return fig


def confusion_figure(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig = px.imshow(cm, text_auto=True, x=["No diabetes", "Diabetes"], y=["No diabetes", "Diabetes"], color_continuous_scale="Teal", labels=dict(x="Predicted", y="Actual", color="Count"))
    fig.update_layout(template="plotly_white", height=390, margin=dict(l=20, r=20, t=35, b=20))
    return fig
