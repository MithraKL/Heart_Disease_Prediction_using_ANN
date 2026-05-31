"""
app.py
------
Streamlit web application for Heart Disease Prediction.

Run with:
    streamlit run app.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered",
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    from tensorflow import keras
    BASE    = os.path.join(os.path.dirname(__file__), "outputs")
    model   = keras.models.load_model(os.path.join(BASE, "final_heart_model.keras"))
    scaler  = pickle.load(open(os.path.join(BASE, "scaler.pkl"),          "rb"))
    columns = pickle.load(open(os.path.join(BASE, "feature_columns.pkl"), "rb"))
    return model, scaler, columns

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("❤️ Heart Disease Prediction")
st.markdown(
    "Enter the patient's clinical details below. "
    "The model will predict the probability of heart disease."
)
st.divider()

col1, col2 = st.columns(2)

with col1:
    age      = st.number_input("Age (years)",        min_value=20,  max_value=100, value=50)
    sex      = st.selectbox("Sex",                   options=[0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
    cp       = st.selectbox("Chest Pain Type (cp)",  options=[0,1,2,3],
                             format_func=lambda x: {0:"Typical Angina",1:"Atypical Angina",
                                                     2:"Non-anginal",3:"Asymptomatic"}[x])
    trestbps = st.number_input("Resting BP (mm Hg)", min_value=80,  max_value=220, value=120)
    chol     = st.number_input("Cholesterol (mg/dl)",min_value=100, max_value=600, value=200)
    fbs      = st.selectbox("Fasting Blood Sugar > 120",  options=[0,1],
                             format_func=lambda x: "No" if x == 0 else "Yes")
    restecg  = st.selectbox("Resting ECG",           options=[0,1,2],
                             format_func=lambda x: {0:"Normal",1:"ST-T Wave Abnormality",
                                                     2:"LV Hypertrophy"}[x])

with col2:
    thalach  = st.number_input("Max Heart Rate",     min_value=60,  max_value=220, value=150)
    exang    = st.selectbox("Exercise Induced Angina", options=[0,1],
                             format_func=lambda x: "No" if x == 0 else "Yes")
    oldpeak  = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=7.0,
                                value=1.0, step=0.1)
    slope    = st.selectbox("ST Slope",              options=[0,1,2],
                             format_func=lambda x: {0:"Upsloping",1:"Flat",2:"Downsloping"}[x])
    ca       = st.selectbox("Major Vessels (0–3)",   options=[0,1,2,3])
    thal     = st.selectbox("Thalassemia (thal)",    options=[0,1,2,3],
                             format_func=lambda x: {0:"Normal",1:"Fixed Defect",
                                                     2:"Reversable Defect",3:"Unknown"}[x])

st.divider()

THRESHOLD = 0.45   # Youden-optimised threshold

if st.button("🔍 Predict", use_container_width=True, type="primary"):
    try:
        model, scaler, columns = load_model()

        patient = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
            "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
            "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal
        }

        raw = pd.DataFrame([patient])
        enc = pd.get_dummies(raw,
                              columns=["cp","restecg","slope","thal"],
                              drop_first=False).astype(float)
        for c in columns:
            if c not in enc.columns:
                enc[c] = 0.0
        enc = enc[columns]

        prob = float(model.predict(scaler.transform(enc), verbose=0)[0][0])
        pred = int(prob >= THRESHOLD)

        st.subheader("Prediction Result")
        col_r1, col_r2 = st.columns(2)

        with col_r1:
            if pred == 1:
                st.error("⚠️ Heart Disease Detected")
            else:
                st.success("✅ No Heart Disease Detected")

        with col_r2:
            risk_color = "red" if prob >= 0.7 else "orange" if prob >= 0.4 else "green"
            risk_label = "HIGH RISK" if prob >= 0.7 else "MEDIUM RISK" if prob >= 0.4 else "LOW RISK"
            st.metric("Probability", f"{prob*100:.1f}%")
            st.markdown(f"**Risk Level:** :{risk_color}[{risk_label}]")

        st.progress(prob, text=f"Disease probability: {prob*100:.1f}%")

        with st.expander("ℹ️ About this prediction"):
            st.markdown(f"""
- **Model:** ANN (128→64→32→16→1)
- **Threshold used:** {THRESHOLD} (Youden-optimised)
- **Note:** This tool is for educational purposes only.  
  Always consult a qualified medical professional for diagnosis.
            """)

    except FileNotFoundError:
        st.error(
            "Model files not found. "
            "Please run the Jupyter notebook first to generate the saved model in `outputs/`."
        )

st.divider()
st.caption(
    "Heart Disease Prediction using ANN | "
    "UCI Cleveland Dataset | "
    "Final Year Deep Learning Project"
)
