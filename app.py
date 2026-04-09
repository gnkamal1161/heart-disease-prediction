import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the saved model and scaler
try:
    model = pickle.load(open('heart_model.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
except FileNotFoundError:
    st.error("Error: Model or Scaler file not found. Please run the training script first.")

st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️")

st.title("❤️ Heart Disease Prediction System")
st.write("This application uses Machine Learning to predict the risk of heart disease based on clinical data.")

# Create two columns for a clean UI
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[0, 1], format_func=lambda x: "Male" if x==1 else "Female")
    cp = st.selectbox("Chest Pain Type (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic)", options=[0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", value=120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", options=[0, 1])

with col2:
    restecg = st.selectbox("Resting ECG Results (0, 1, or 2)", options=[0, 1, 2])
    thalch = st.number_input("Max Heart Rate Achieved", value=150)
    exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", options=[0, 1])
    oldpeak = st.number_input("ST Depression (Oldpeak)", value=1.0, step=0.1)
    slope = st.selectbox("Slope of ST Segment (0, 1, or 2)", options=[0, 1, 2])
    ca = st.number_input("Major Vessels (0-3) Colored by Flourosopy", value=0)
    thal = st.selectbox("Thalassemia (0: Normal, 1: Fixed, 2: Reversable)", options=[0, 1, 2])


# Prediction Logic
if st.button("Predict Heart Health"):
    # Must match the exact order used in X_train
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, ca, thal]])
    
    # Apply the same scaling used in training
    input_scaled = scaler.transform(input_data)
    
    # Get Prediction
    prediction = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)[0][1]

    st.divider()
    if prediction[0] == 1:
        st.error(f"### ⚠️ HIGH RISK")
        st.write(f"The model predicts a high probability of heart disease. (Confidence: {prob:.2%})")
    else:
        st.success(f"### ✅ LOW RISK")
        st.write(f"The model predicts a low probability of heart disease. (Confidence: {1-prob:.2%})")

    # --- MOVE THE REPORT CODE HERE (Inside the IF block) ---
    report_text = f"""
    HEART DISEASE MEDICAL REPORT
    ---------------------------
    Age: {age}
    Sex: {'Male' if sex==1 else 'Female'}
    Blood Pressure: {trestbps} mg Hg
    Cholesterol: {chol} mg/dl
    ---------------------------
    PREDICTION: {'HIGH RISK' if prediction[0] == 1 else 'LOW RISK'}
    CONFIDENCE: {prob:.2%}
    """

    st.download_button(
        label="Download Medical Report",
        data=report_text,
        file_name="patient_report.txt",
        mime="text/plain"
    )