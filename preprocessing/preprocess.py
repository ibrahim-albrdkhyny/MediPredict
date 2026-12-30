from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "diabetes.csv"
OUTPUT_DIR = BASE_DIR / "preprocessing" / "saved"
ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


def handle_zero_values(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[ZERO_COLUMNS] = df[ZERO_COLUMNS].replace(0, np.nan)
    return df


def handle_missing_values(X_train, X_val, X_test):
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train)
    X_val = imputer.transform(X_val)
    X_test = imputer.transform(X_test)
    return X_train, X_val, X_test, imputer


def scale_data(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    return X_train, X_val, X_test, scaler


def balance_data(X_train, y_train):
    smote = SMOTE(random_state=42)
    return smote.fit_resample(X_train, y_train)


def save_preprocessors(imputer, scaler) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(imputer, OUTPUT_DIR / "imputer.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = handle_zero_values(df)

    X = df.drop("y", axis=1)
    y = df["y"]
    feature_names = X.columns.to_numpy(dtype=str)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    X_train, X_val, X_test, imputer = handle_missing_values(X_train, X_val, X_test)
    X_train, X_val, X_test, scaler = scale_data(X_train, X_val, X_test)
    save_preprocessors(imputer, scaler)

    X_train_smote, y_train_smote = balance_data(X_train, y_train)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_DIR / "processed_data.npz",
        feature_names=feature_names,
        X_train=X_train,
        y_train=y_train.to_numpy(),
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote.to_numpy(),
        X_val=X_val,
        y_val=y_val.to_numpy(),
        X_test=X_test,
        y_test=y_test.to_numpy(),
    )

    print(f"Preprocessing completed. Saved artifacts to {OUTPUT_DIR}")
    print(
        f"Shapes -> X_train: {X_train.shape}, X_train_smote: {X_train_smote.shape}, "
        f"X_val: {X_val.shape}, X_test: {X_test.shape}"
    )


if __name__ == "__main__":
    main()
