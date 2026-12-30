# MediPredict — Diabetes Prediction System

MediPredict is an educational Streamlit application that uses a small PyTorch artificial neural network to estimate diabetes likelihood from eight patient indicators. It includes a polished multi-page UI for patient data entry, prediction, model performance, and project documentation.

> **Medical disclaimer:** This project is for education and demonstration only. It is not a medical device or diagnosis and must not replace professional medical advice.

## Run locally

```bash
cd MediPredict
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python preprocessing/preprocess.py
python model_training/train_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit. The app can also be started from another working directory because all artifact paths are resolved relative to the project root.

## UI pages

- **Patient Data:** validated eight-feature form, realistic example, reset action, input guide, and session-state persistence.
- **AI Prediction:** cached model inference, probability meter, risk band, threshold explanation, JSON export, and responsible-use messaging.
- **Model Performance:** accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curve, and test-set snapshot.
- **About:** dataset profile, ANN architecture, preprocessing pipeline, and limitations.

## Project structure

```text
MediPredict/
├── app.py
├── explore_data.py
├── pages/
├── ui_pages/ui_helpers.py
├── data/diabetes.csv
├── preprocessing/preprocess.py
├── preprocessing/saved/
├── ann_model/DiabetesANN.py
├── model_training/train_model.py
├── model_training/diabetes_model.pth
├── model_evaluation/evaluation_outputs/
├── model_evaluation/4_model_evaluation.py
├── prediction_utils/5_prediction_utils.py
└── requirements.txt
```

The input order is: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`. During both preprocessing and inference, zero values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are treated as missing and median-imputed using training-set statistics. SMOTE-balanced arrays (`X_train_smote`, `y_train_smote`) are also saved in `processed_data.npz` for experimentation, while the default training scripts train on `X_train`/`y_train`.


## Model results (held-out test set)

From `model_evaluation/evaluation_outputs/metrics.json` (decision threshold 0.45):

| Metric | Value |
|---|---|
| Accuracy | 0.810 |
| Precision | 0.732 |
| Recall | 0.732 |
| F1-score | 0.732 |
| ROC-AUC | 0.864 |

Confusion matrix and ROC curve images are in `model_evaluation/evaluation_outputs/`.

## Tech stack

Python, PyTorch (ANN), scikit-learn, imbalanced-learn (SMOTE), pandas, NumPy, Streamlit, Plotly, Matplotlib.
