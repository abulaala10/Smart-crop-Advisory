import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models" if (HERE / "models").exists() else HERE.parent / "models"

st.set_page_config(page_title="Smart Crop Advisor", page_icon="🌾")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "crop_model.joblib")
    kmeans = joblib.load(MODELS / "kmeans.joblib")
    cscaler = joblib.load(MODELS / "cluster_scaler.joblib")
    meta = json.load(open(MODELS / "metadata.json"))
    return model, kmeans, cscaler, meta


model, kmeans, cscaler, meta = load_artifacts()
features = meta["features"]

# IDs must match the cluster table from your notebook
CLUSTER_NAMES = {
    0: "Warm, low-rainfall, low-nutrient zone",
    1: "Nitrogen-rich, warm and humid zone",
    2: "Wet and humid zone",
    3: "Phosphorus/potassium-rich zone",
    4: "Cool and dry zone",
}

# Ranges seen in the training data
RANGES = {
    "N": (0, 140, 50), "P": (5, 145, 50), "K": (5, 205, 50),
    "temperature": (8.0, 44.0, 25.0), "humidity": (14.0, 100.0, 70.0),
    "ph": (3.5, 9.9, 6.5), "rainfall": (20.0, 300.0, 100.0),
}

st.title("🌾 Smart Crop Advisor")
st.write("Enter your soil and weather readings to get crop recommendations.")

values = {}
for f in features:
    lo, hi, default = RANGES[f]
    values[f] = st.slider(f, float(lo), float(hi), float(default))

if st.button("Recommend crops"):
    x = pd.DataFrame([values], columns=features)

    proba = model.predict_proba(x)[0]
    top3 = np.argsort(proba)[::-1][:3]

    st.subheader("Top 3 recommended crops")
    for i in top3:
        st.write(f"**{model.classes_[i]}**: {proba[i]*100:.1f}%")
        st.progress(float(proba[i]))

    if proba[top3[0]] < 0.5:
        st.warning("Low confidence: your readings fall between several crops.")

    cid = int(kmeans.predict(cscaler.transform(x))[0])
    st.subheader("Your field's zone")
    st.info(CLUSTER_NAMES.get(cid, f"Cluster {cid}"))