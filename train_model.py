"""
train_model.py
--------------
Trains a Random Forest Classifier on the agricultural crop recommendation dataset
(`dataset/Crop_recommendation.csv`) and saves the trained model artifact to
`models/crop_model.pkl`.
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Crop_recommendation.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


def train_and_save_model() -> None:
    """Load dataset, train RandomForestClassifier, evaluate, and save model."""
    if not os.path.exists(DATASET_PATH):
        print("=" * 70)
        print("ERROR: Dataset file not found!")
        print(f"Expected location: {DATASET_PATH}")
        print("\nHow to fix this:")
        print("1. Obtain or place 'Crop_recommendation.csv' inside the 'dataset/' folder.")
        print(
            "2. Ensure the CSV contains the columns: "
            "N, P, K, temperature, humidity, ph, rainfall, label"
        )
        print("3. Re-run training with: python train_model.py")
        print("=" * 70)
        sys.exit(1)

    print(f"Loading dataset from: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH)

    missing_cols = [
        col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns
    ]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}"
        )

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(str).str.strip().str.lower()

    print(f"Dataset loaded: {len(df)} records across {y.nunique()} crop classes.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    eval_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    eval_model.fit(X_train, y_train)
    y_pred = eval_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nValidation Accuracy (20% holdout): {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Train final model on full dataset for production inference
    final_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)
    artifact = {
        "model": final_model,
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(final_model.classes_),
        "validation_accuracy": round(float(accuracy * 100), 2),
        "sample_count": int(len(df)),
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Trained model successfully saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_model()
