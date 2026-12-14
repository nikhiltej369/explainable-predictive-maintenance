from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "predictive_maintenance_model.joblib"

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="centered")
st.title("⚙️ Predictive Maintenance")
st.write(
    "Enter machine operating conditions to estimate whether the model "
    "classifies the machine as at risk of failure."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. First run: python src/train.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
model_name = bundle["model_name"]
threshold = bundle.get("threshold", 0.5)

st.caption(f"Model: {model_name} | Decision threshold: {threshold:.2f}")

with st.form("prediction_form"):
    air_temp = st.number_input("Air temperature [K]", min_value=290.0, max_value=310.0, value=298.1, step=0.1)
    process_temp = st.number_input("Process temperature [K]", min_value=300.0, max_value=320.0, value=308.6, step=0.1)
    rotational_speed = st.number_input("Rotational speed [rpm]", min_value=1000, max_value=3000, value=1500, step=10)
    torque = st.number_input("Torque [Nm]", min_value=3.0, max_value=80.0, value=40.0, step=0.5)
    tool_wear = st.number_input("Tool wear [min]", min_value=0, max_value=300, value=100, step=1)
    machine_type = st.selectbox("Machine type", ["L", "M", "H"])
    submitted = st.form_submit_button("Predict machine failure")

if submitted:
    sample = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type": machine_type,
    }])

    probability = float(pipeline.predict_proba(sample)[0, 1])
    prediction = int(probability >= threshold)

    st.subheader("Prediction")
    st.metric("Model-estimated failure probability", f"{probability:.1%}")
    if prediction == 1:
        st.error("The model classifies this input as a potential failure case.")
        st.write("Suggested action: inspect the equipment and review sensor trends.")
    else:
        st.success("The model does not classify this input as a failure case.")
        st.write("Continue routine monitoring and follow maintenance procedures.")

    st.caption(
        "This is a machine-learning screening result, not a guaranteed forecast "
        "or a substitute for industrial safety procedures. The displayed score "
        "is not necessarily a calibrated real-world probability."
    )
