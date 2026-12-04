
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Bike Demand Prediction", page_icon="🚲")

st.title("🚲 Bike Sharing Demand Prediction")
st.write("Predict hourly bike rentals using a trained Random Forest model.")

@st.cache_resource
def load_model():
    return joblib.load("bike_model.joblib")

model = load_model()

st.subheader("Enter Weather and Time Details")

col1, col2 = st.columns(2)

with col1:
    season = st.selectbox("Season", [1, 2, 3, 4])
    holiday = st.selectbox("Holiday", [0, 1])
    workingday = st.selectbox("Working Day", [0, 1])
    temp = st.slider("Temperature", 0.0, 1.0, 0.5)
    atemp = st.slider("Feels-like Temperature", 0.0, 1.0, 0.5)
    hum = st.slider("Humidity", 0.0, 1.0, 0.5)

with col2:
    windspeed = st.slider("Windspeed", 0.0, 1.0, 0.2)
    hr = st.slider("Hour", 0, 23, 17)
    weekday = st.selectbox("Weekday", list(range(7)))
    mnth = st.slider("Month", 1, 12, 6)
    yr = st.selectbox("Year", [0, 1])
    weathersit = st.selectbox("Weather Situation", [1, 2, 3, 4])

if st.button("Predict Bike Demand"):
    input_data = pd.DataFrame([{
        "season": season,
        "holiday": holiday,
        "workingday": workingday,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed,
        "hr": hr,
        "weekday": weekday,
        "mnth": mnth,
        "yr": yr,
        "weathersit": weathersit
    }])

    try:
        prediction = model.predict(input_data)[0]
        st.success(f"Predicted bike rentals: {max(0, round(prediction))}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
