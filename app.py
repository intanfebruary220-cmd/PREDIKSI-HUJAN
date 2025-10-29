import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

# Judul Aplikasi
st.title("🌦️ Rain Prediction App")
st.markdown("""
A simple machine learning web app to predict whether it will rain today or not.
""")

# Load or train model
@st.cache_resource
def load_model():
    try:
        model = joblib.load("model.pkl")
    except:
        # Train model if not found
        data = pd.read_csv("data/weather_data.csv")
        X = data[["Temperature", "Humidity", "Pressure", "WindSpeed"]]
        y = data["Rain"]
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        joblib.dump(model, "model.pkl")
    return model

model = load_model()

# Input pengguna
st.sidebar.header("Masukkan Data Cuaca:")
temp = st.sidebar.number_input("Temperature (°C)", 0.0, 50.0, 25.0)
humidity = st.sidebar.number_input("Humidity (%)", 0.0, 100.0, 70.0)
pressure = st.sidebar.number_input("Pressure (hPa)", 900.0, 1100.0, 1010.0)
wind = st.sidebar.number_input("Wind Speed (km/h)", 0.0, 100.0, 10.0)

# Prediksi
if st.button("🔍 Prediksi"):
    input_data = np.array([[temp, humidity, pressure, wind]])
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"☔ Kemungkinan hujan hari ini! ({prob*100:.2f}% chance)")
    else:
        st.info(f"🌤️ Tidak ada hujan. ({(1-prob)*100:.2f}% chance)")

st.markdown("---")
st.caption("Created with ❤️ using Streamlit and scikit-learn")
