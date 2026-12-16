
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Crop Advisor",
    page_icon="🌾",
    layout="centered"
)

HERE = Path(__file__).resolve().parent

# All trained model files are in the repository root
MODELS = HERE


# ==========================================
# 2. LOAD TRAINED MODEL FILES
# ==========================================

@st.cache_resource
def load_artifacts():

    required_files = [
        "crop_model.joblib",
        "kmeans.joblib",
        "cluster_scaler.joblib",
        "metadata.json"
    ]

    # Check whether all files exist
    missing_files = [
        filename
        for filename in required_files
        if not (MODELS / filename).is_file()
    ]

    if missing_files:
        raise FileNotFoundError(
            f"Missing model files: {', '.join(missing_files)}"
        )

    # Load machine learning models
    model = joblib.load(MODELS / "crop_model.joblib")

    kmeans = joblib.load(MODELS / "kmeans.joblib")

    cscaler = joblib.load(
        MODELS / "cluster_scaler.joblib"
    )

    # Load metadata
    with open(
        MODELS / "metadata.json",
        "r",
        encoding="utf-8"
    ) as f:
        meta = json.load(f)

    return model, kmeans, cscaler, meta


# Load artifacts safely
try:
    model, kmeans, cscaler, meta = load_artifacts()
    features = meta["features"]

except Exception as e:
    st.error("Unable to load the trained model files.")
    st.exception(e)
    st.stop()


# ==========================================
# 3. CLUSTER INFORMATION
# ==========================================

CLUSTER_NAMES = {
    0: "Warm, low-rainfall, low-nutrient zone",
    1: "Nitrogen-rich, warm and humid zone",
    2: "Wet and humid zone",
    3: "Phosphorus/potassium-rich zone",
    4: "Cool and dry zone",
}


# ==========================================
# 4. INPUT RANGES
# ==========================================

RANGES = {
    "N": (0, 140, 50),
    "P": (5, 145, 50),
    "K": (5, 205, 50),
    "temperature": (8.0, 44.0, 25.0),
    "humidity": (14.0, 100.0, 70.0),
    "ph": (3.5, 9.9, 6.5),
    "rainfall": (20.0, 300.0, 100.0),
}


# Validate metadata features
invalid_features = [
    feature for feature in features
    if feature not in RANGES
]

if invalid_features:
    st.error(
        f"Unsupported features in metadata: {invalid_features}"
    )
    st.stop()


# ==========================================
# 5. STREAMLIT USER INTERFACE
# ==========================================

st.title("🌾 Smart Crop Advisor")

st.markdown(
    """
    ### Intelligent Crop Recommendation System

    Enter your soil nutrients and weather conditions
    to receive suitable crop recommendations.
    """
)

st.divider()

st.subheader("🌱 Soil and Weather Information")

values = {}

for feature in features:

    low, high, default = RANGES[feature]

    values[feature] = st.slider(
        label=feature.capitalize(),
        min_value=float(low),
        max_value=float(high),
        value=float(default)
    )


# ==========================================
# 6. CROP RECOMMENDATION
# ==========================================

if st.button(
    "🌾 Recommend Crops",
    type="primary",
    use_container_width=True
):

    try:

        # Prepare input data
        x = pd.DataFrame(
            [values],
            columns=features
        )

        # Predict crop probabilities
        probabilities = model.predict_proba(x)[0]

        # Get top 3 crop recommendations
        top3 = np.argsort(probabilities)[::-1][:3]

        st.divider()

        st.subheader("🌿 Top 3 Recommended Crops")

        for i in top3:

            crop_name = model.classes_[i]

            confidence = float(probabilities[i])

            st.markdown(
                f"**{crop_name} — {confidence * 100:.1f}%**"
            )

            st.progress(confidence)

        # Confidence warning
        if probabilities[top3[0]] < 0.5:

            st.warning(
                "Low confidence: Your readings fall "
                "between several possible crops."
            )

        # ==================================
        # 7. FIELD CLUSTER PREDICTION
        # ==================================

        cid = int(
            kmeans.predict(
                cscaler.transform(x)
            )[0]
        )

        st.divider()

        st.subheader("🌍 Your Field's Zone")

        zone_name = CLUSTER_NAMES.get(
            cid,
            f"Cluster {cid}"
        )

        st.info(zone_name)

        st.success(
            "Crop recommendations generated successfully!"
        )

    except Exception as e:

        st.error(
            "An error occurred while generating recommendations."
        )

        st.exception(e)


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "Smart Crop Advisor | Machine Learning Based "
    "Agricultural Recommendation System"
)
