"""
predict.py
----------
Standalone script to run a heart disease prediction for a new patient
using the saved trained model.

Usage:
    python predict.py

Requires the notebook to have been run at least once so that:
    outputs/final_heart_model.keras
    outputs/scaler.pkl
    outputs/feature_columns.pkl
all exist.
"""

import os
import pickle
import numpy as np
import pandas as pd

# ── Load saved artefacts ──────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "outputs")

def load_artefacts():
    from tensorflow import keras
    model   = keras.models.load_model(os.path.join(BASE, "final_heart_model.keras"))
    scaler  = pickle.load(open(os.path.join(BASE, "scaler.pkl"),          "rb"))
    columns = pickle.load(open(os.path.join(BASE, "feature_columns.pkl"), "rb"))
    return model, scaler, columns


# ── Prediction function ───────────────────────────────────────────────────────
def predict(patient: dict, threshold: float = 0.45) -> dict:
    """
    Predict heart disease for a single patient.

    Parameters
    ----------
    patient   : dict — keys: age, sex, cp, trestbps, chol, fbs, restecg,
                              thalach, exang, oldpeak, slope, ca, thal
    threshold : float — classification threshold (default 0.45, Youden-optimised)

    Returns
    -------
    dict with probability, prediction, diagnosis, risk_level
    """
    model, scaler, columns = load_artefacts()

    raw = pd.DataFrame([patient])
    enc = pd.get_dummies(raw,
                          columns=["cp", "restecg", "slope", "thal"],
                          drop_first=False).astype(float)
    for col in columns:
        if col not in enc.columns:
            enc[col] = 0.0
    enc = enc[columns]

    prob = float(model.predict(scaler.transform(enc), verbose=0)[0][0])
    pred = int(prob >= threshold)

    risk = ("HIGH RISK"   if prob >= 0.70 else
            "MEDIUM RISK" if prob >= 0.40 else
            "LOW RISK")

    return {
        "probability" : round(prob * 100, 2),
        "prediction"  : pred,
        "diagnosis"   : "Heart Disease Detected" if pred else "No Heart Disease Detected",
        "risk_level"  : risk,
    }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo_patients = [
        {   # Typical high-risk: older male, asymptomatic chest pain, high ST depression
            "label"    : "High-risk patient",
            "age"      : 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
            "fbs"      : 1,  "restecg": 0, "thalach": 150, "exang": 0,
            "oldpeak"  : 2.3, "slope": 0, "ca": 0, "thal": 1,
        },
        {   # Typical low-risk: young female, no risk factors
            "label"    : "Low-risk patient",
            "age"      : 35, "sex": 0, "cp": 1, "trestbps": 110, "chol": 175,
            "fbs"      : 0,  "restecg": 0, "thalach": 185, "exang": 0,
            "oldpeak"  : 0.0, "slope": 2, "ca": 0, "thal": 2,
        },
    ]

    print("=" * 52)
    print("   Heart Disease Prediction — Demo")
    print("=" * 52)

    for p in demo_patients:
        label = p.pop("label")
        result = predict(p)
        print(f"\n{label}")
        print(f"  Input    : {p}")
        print(f"  Probability  : {result['probability']}%")
        print(f"  Diagnosis    : {result['diagnosis']}")
        print(f"  Risk Level   : {result['risk_level']}")
        print("-" * 40)
