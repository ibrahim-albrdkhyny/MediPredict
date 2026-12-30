import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ann_model.DiabetesANN import DiabetesANN

DATA_PATH = ROOT / "preprocessing" / "saved" / "processed_data.npz"
WEIGHTS_PATH = ROOT / "model_training" / "diabetes_model.pth"
OUTPUT_DIR = Path(__file__).resolve().parent / "evaluation_outputs"
THRESHOLD = 0.45


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(DATA_PATH)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    y_test = data["y_test"].reshape(-1)

    model = DiabetesANN()
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    state_dict = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    model.load_state_dict(state_dict)
    model.eval()

    with torch.no_grad():
        probs = torch.sigmoid(model(X_test).reshape(-1)).numpy()

    y_pred = (probs >= THRESHOLD).astype(int)

    results = {
        "threshold": THRESHOLD,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }

    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No diabetes", "Diabetes"], cmap="Blues"
    )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, probs)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=300)
    plt.close()

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Evaluation completed:")
    for key, value in results.items():
        if key == "threshold":
            print(f"  {key}: {value}")
        else:
            print(f"  {key}: {value * 100:.2f}%")
    print(f"Saved outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
