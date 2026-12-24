import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Grid-Balance Predictor", page_icon="⚡", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("grid_balance_model2.pkl")

st.title("⚡ Grid-Balance Demand Predictor")
st.caption("Regional electricity load forecast • Random Forest Regressor (R² = 0.9878, MAE = 0.67)")

model = load_model()

col1, col2 = st.columns(2)
with col1:
    hour = st.slider("Hour of Day", 0, 23, 14)
    day_of_week = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(7)), index=2)
    temp = st.number_input("Temperature (°C)", min_value=-5.0, max_value=55.0, value=34.0, step=0.5)
    rh = st.number_input("Relative Humidity (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0)
with col2:
    solar_rad = st.number_input("Solar Radiation (W/m²)", min_value=0.0, max_value=1200.0, value=600.0, step=10.0)
    wind_spd = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=30.0, value=3.5, step=0.1)
    prev_hour = st.number_input("Previous Hour Avg Load (kWh/reading)", min_value=0.0, max_value=1000.0, value=90.0, step=1.0)

if st.button("Predict Electricity Load", type="primary", use_container_width=True):
    X_input = pd.DataFrame([{
        "hour": hour,
        "day_of_week": day_of_week,
        "temp": temp,
        "rh": rh,
        "solar_rad": solar_rad,
        "wind_spd": wind_spd,
        "PrevHourAVG_mean": prev_hour,
    }])
    pred = model.predict(X_input)[0]
    st.success(f"Predicted Hourly Mean Load: **{pred:.2f} kWh/reading**")
