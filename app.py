import streamlit as st
import pickle
import pandas as pd

# -----------------------------
# Load Model & Scaler
# -----------------------------
with open("diabetes_logistic_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("diabetes_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -----------------------------
# App Title
# -----------------------------
st.title("Diabetes Prediction App")

st.write("Enter patient details below:")

# -----------------------------
# User Inputs
# -----------------------------
age = st.number_input("Age", 1, 120, 50)

hypertension = st.selectbox("Hypertension", [0, 1])

heart_disease = st.selectbox("Heart Disease", [0, 1])

bmi = st.number_input("BMI", value=25.0)

HbA1c_level = st.number_input("HbA1c Level", value=5.5)

blood_glucose_level = st.number_input("Blood Glucose Level", value=120)

gender = st.selectbox("Gender", ["Female", "Male"])

smoking = st.selectbox(
    "Smoking History",
    ["never", "former", "current", "not current", "ever"]
)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):

    # Base input (numerical)
    data = {
        'age': age,
        'hypertension': hypertension,
        'heart_disease': heart_disease,
        'bmi': bmi,
        'HbA1c_level': HbA1c_level,
        'blood_glucose_level': blood_glucose_level,

        # encoded defaults
        'gender_Male': 0,
        'smoking_history_former': 0,
        'smoking_history_never': 0,
        'smoking_history_not current': 0,
        'smoking_history_current': 0,
        'smoking_history_ever': 0
    }

    # Encode gender
    if gender == "Male":
        data['gender_Male'] = 1

    # Encode smoking
    if smoking == "former":
        data['smoking_history_former'] = 1
    elif smoking == "never":
        data['smoking_history_never'] = 1
    elif smoking == "not current":
        data['smoking_history_not current'] = 1
    elif smoking == "current":
        data['smoking_history_current'] = 1
    elif smoking == "ever":
        data['smoking_history_ever'] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([data])

    # 🔥 VERY IMPORTANT: Match training columns
    input_df = input_df.reindex(columns=scaler.feature_names_in_, fill_value=0)

    # Scale
    input_scaled = scaler.transform(input_df)

    # Predict
    result = model.predict(input_scaled)[0]

    # Output
    if result == 1:
        st.error("⚠️ High Risk of Diabetes")
    else:
        st.success("✅ Low Risk of Diabetes")
