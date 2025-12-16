import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)


import streamlit as st
import pandas as pd
import requests
from ui.weather_anim import icon_for
import json



API_URL = "http://127.0.0.1:8000"


st.set_page_config(page_title="ClimaPredict", layout="centered", page_icon="☀️")

st.markdown("""
# ClimaPredict — Markov Weather Demo
A minimal but aesthetic demo. Use `data/sample_weather.csv` to train, then view predictions.
""")

with st.sidebar:
    st.header("Controls")
    uploaded = st.file_uploader("Upload CSV (with label column)", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.write(df.head())
        if st.button("Train from uploaded CSV"):
            # POST to a backend train endpoint or run a training script — for demo we'll call saved script
            with st.spinner("Training..."):
                st.success("Training started locally — run scripts/train_from_csv.py in dev environment")

st.markdown("---")

st.subheader("Recent data sample")
try:
    df = pd.read_csv("data/sample_weather.csv")
    st.dataframe(df.tail(10))
except Exception:
    st.warning("No local sample CSV found (place data/sample_weather.csv).")

st.subheader("Make a quick prediction")
col1, col2, col3 = st.columns(3)
with col1:
    temp = st.number_input("Temp (°C)", value=25.0, step=0.1)
with col2:
    hum = st.number_input("Humidity (%)", value=45.0, step=1.0)
with col3:
    pres = st.number_input("Pressure (hPa)", value=1012.0, step=0.1)

if st.button("Predict next"):
    payload = {"sequence": [{"temp": temp, "humidity": hum, "pressure": pres}]}
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        if r.status_code == 200:
            data = r.json()
            st.success("Prediction received")
            probs = data.get("next_probs", {})
            for s, p in probs.items():
                st.metric(label=f"{icon_for(s)} {s}", value=f"{p*100:.1f}%")
        else:
            st.error(f"API error: {r.status_code} {r.text}")
    except Exception as e:
        st.error(str(e))

st.markdown("---")
st.caption("This is a demo used for PBL: replace sample CSV with your dataset, run training script to create models.")