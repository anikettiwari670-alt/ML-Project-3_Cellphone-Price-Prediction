import streamlit as st
import joblib
import numpy as np 
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Cellphone Price Prediction", page_icon="📱", layout="centered")
APP_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    names = ["Cellphone_Price_Prediction.pkl", "Scaler.pkl", "Model_Columns.pkl"]
    missing = [name for name in names if not (APP_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifact(s): " + ", ".join(missing))
    return joblib.load(APP_DIR / names[0]), joblib.load(APP_DIR / names[1]), list(joblib.load(APP_DIR / names[2]))

try:
    model, scaler, model_columns = load_artifacts()
except Exception as exc:
    st.error("The cellphone model artifacts could not be loaded.")
    st.exception(exc)
    st.stop()

st.title("Cellphone Price Prediction")

st.write("Please Enter the Following Details to Predict Cellphone Price:")

# Create input fields for user to enter data.
Sale = st.number_input("Sale", min_value = 0.0, step = 1.0)
Weight = st.number_input("Weight (in grams)", min_value = 0.0, step = 1.0)
Resolution = st.number_input("Resolution (in pixels)", min_value = 0.0, step = 1.0)
PPI = st.number_input("Pixels Per Inch (PPI)", min_value = 0.0, step = 1.0)
CPU_Core = st.number_input("Number of CPU Cores", min_value = 1, step = 1)
CPU_Frequency = st.number_input("CPU Frequency (in GHz)", min_value = 0.0, step = 0.1)
Internal_Memory = st.number_input("Internal Memory (in GB)", min_value = 0.0, step = 1.0)   
RAM = st.number_input("RAM (in GB)", min_value = 0.0, step = 1.0)
Rear_Camera = st.number_input("Rear Camera (in MP)", min_value = 0.0, step = 1.0)
Front_Camera = st.number_input("Front Camera (in MP)", min_value = 0.0, step = 1.0)
Battery = st.number_input("Battery Capacity (in mAh)", min_value = 0.0, step = 1.0)
Thickness = st.number_input("Thickness (in mm)", min_value = 0.0, step = 0.1)   

# When the user clicks the "Predict" button, make a prediction using the model.
if st.button("Predict"):
    # Create a dictionary of inputs.
    raw_data = {
        "Sale": Sale,
        "Weight": Weight,
        "Resolution": Resolution,
        "PPI": PPI,
        "CPU_Core": CPU_Core,
        "CPU_Frequency": CPU_Frequency,
        "Internal_Memory": Internal_Memory,
        "RAM": RAM,
        "Rear_Camera": Rear_Camera,
        "Front_Camera": Front_Camera,
        "Battery": Battery,
        "Thickness": Thickness
    }

    # Convert to DataFrame.
    df_input = pd.DataFrame([raw_data])      

    # Feature Scaling (Log Transformation). We apply log1p to the variables that were highly skewed in the analysis.
    skewed_features = ["Sale", "weight", "resolution", "internal_mem", "Front_Cam", "battery", "thickness"]
    
    # Map the UI variable names to the exact column names the model was trained on. Note: Ensure these keys match our "Model_Columns.pkl" exactly!
    column_mapping = {
        "Sale": "Sale",
        "Weight": "weight",
        "Resolution": "resolution",
        "PPI": "ppi",
        "CPU_Core": "cpu_core",
        "CPU_Frequency": "cpu_freq",
        "Internal_Memory": "internal_mem",
        "RAM": "ram",
        "Rear_Camera": "RearCam",
        "Front_Camera": "Front_Cam",
        "Battery": "battery",
        "Thickness": "thickness"
    }
    
    # Rename columns to match the training set names.
    df_input = df_input.rename(columns = column_mapping)

    # Apply log transformation to the skewed columns.
    for col in skewed_features:
        if col in df_input.columns:
            df_input[col] = np.log1p(df_input[col])

    # Data Alignment. Ensure columns are in the exact same order as the training set.
    df_final = df_input.reindex(columns = model_columns, fill_value = 0)

    # Scaling. Use the loaded scaler to transform the data.
    df_scaled = scaler.transform(df_final)

    # Prediction.
    prediction = np.asarray(model.predict(df_scaled)).reshape(-1)

    if prediction.size == 0 or not np.isfinite(prediction[0]):
        st.error("The model returned an invalid prediction. Please review the inputs and model artifacts.")
    else:
        st.subheader("Predicted Price:")
        st.success(f"Estimated price (dataset units): **{prediction[0]:,.2f}**")
        st.caption("The dataset currency/unit is not specified in the available project files; interpret this value in the original dataset units.")
