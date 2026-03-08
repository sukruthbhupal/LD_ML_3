import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# -----------------------------
# Load Model Safely
# -----------------------------
# Use absolute paths so the app works even if invoked from a different
# current working directory (e.g. when running `streamlit run ...`).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model", "model.pkl")
try:
    model = joblib.load(model_path)
except Exception as e:
    st.error("❌ Model file not found. Please train the model first.")
    st.stop()

# -----------------------------
# Try Loading Scaler
# -----------------------------
use_scaler = False
scaler_path = os.path.join(BASE_DIR, "model", "scaler.pkl")
try:
    scaler = joblib.load(scaler_path)
    use_scaler = True
except Exception:
    # it's fine if scaler doesn't exist; we may be using a non-scaled model
    pass

# -----------------------------
# App Title
# -----------------------------
st.title("🎓 Student Course Purchase Prediction System")
st.write("Enter student details in the sidebar to predict course purchase likelihood.")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Student Details")

age = st.sidebar.slider("Age", 18, 40, 25)
study_hours = st.sidebar.slider("Study Hours per Week", 1, 40, 10)
previous_courses = st.sidebar.slider("Previous Courses Completed", 0, 10, 2)
platform_visits = st.sidebar.slider("Platform Visits per Month", 1, 60, 15)
completion_rate = st.sidebar.slider("Assignment Completion Rate (%)", 0, 100, 75)

# -----------------------------
# Prediction Button
# -----------------------------
if st.sidebar.button("Predict"):

    # assemble input in a DataFrame with the exact feature names used during training
    input_df = pd.DataFrame({
        "age": [age],
        "study_hours_per_week": [study_hours],
        "previous_courses_completed": [previous_courses],
        "platform_visits_per_month": [platform_visits],
        "assignment_completion_rate": [completion_rate]
    })

    # convert to numpy array before passing to model; scale if we have a scaler
    if use_scaler:
        input_data = scaler.transform(input_df)  # returns numpy array
    else:
        input_data = input_df.values

    # Make prediction
    prediction = model.predict(input_data)

    # Try probability safely
    try:
        probability = model.predict_proba(input_data)[0][1]
    except Exception:
        probability = None

    # -----------------------------
    # Show Result
    # -----------------------------
    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.success("✅ Student Likely to Purchase Course")
    else:
        st.error("❌ Student Not Likely to Purchase Course")

    if probability is not None:
        st.write(f"Prediction Probability: **{probability:.2f}**")

# -----------------------------
# Show Input Summary
# -----------------------------
st.subheader("Input Summary")

summary_df = pd.DataFrame({
    "Feature": [
        "Age",
        "Study Hours per Week",
        "Previous Courses Completed",
        "Platform Visits per Month",
        "Assignment Completion Rate"
    ],
    "Value": [
        age,
        study_hours,
        previous_courses,
        platform_visits,
        completion_rate
    ]
})

st.table(summary_df)