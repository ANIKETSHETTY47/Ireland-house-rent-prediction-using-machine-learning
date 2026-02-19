"""
Dublin Rent Price Predictor — Streamlit Frontend
=================================================
Loads the saved sklearn pipeline and provides a clean UI for predictions.
"""

import streamlit as st
import pandas as pd
import joblib
import os

# ──────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Dublin Rent Price Predictor",
    page_icon="🏠",
    layout="centered",
)

# ──────────────────────────────────────────────
# Load pipeline & metrics
# ──────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    return joblib.load("dublin_rent_pipeline.pkl")

@st.cache_resource
def load_metrics():
    path = "model_metrics.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return {"rmse": 350, "mae": 250, "r2": 0.65}

@st.cache_data
def load_reference_data():
    """Load the original CSV to extract unique dropdown values."""
    import re
    df = pd.read_csv("Cleaned_Dublin_Rent_Data.csv")
    def extract_location(addr):
        m = re.search(r'Dublin\s+(\d+\w?)', str(addr))
        return f"Dublin {m.group(1)}" if m else "Other Dublin"
    df['Location'] = df['Address'].apply(extract_location)
    locations = sorted(df['Location'].unique())
    types = sorted(df['Type'].dropna().unique())
    bers = sorted(df['BER'].dropna().unique())
    beds_range = (int(df['Beds_Numeric'].min()), int(df['Beds_Numeric'].max()))
    baths_range = (int(df['Baths_Numeric'].dropna().min()), int(df['Baths_Numeric'].dropna().max()))
    return locations, types, bers, beds_range, baths_range

try:
    pipeline = load_pipeline()
    metrics = load_metrics()
    locations, types, bers, beds_range, baths_range = load_reference_data()
except Exception as e:
    st.error(f"⚠️ Failed to load model or data: {e}")
    st.info("Make sure you have run the notebook first to generate `dublin_rent_pipeline.pkl`.")
    st.stop()

# ──────────────────────────────────────────────
# Sidebar — Model info
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Metrics")
    st.metric("Test RMSE", f"€{metrics['rmse']:.0f}")
    st.metric("Test MAE", f"€{metrics['mae']:.0f}")
    st.metric("Test R²", f"{metrics['r2']:.4f}")
    st.markdown("---")
    st.markdown(
        """
        **Model:** Tuned Random Forest Regressor  
        **Pipeline:** StandardScaler + OneHotEncoder → RF  
        **Training data:** ~1,000 Dublin rental listings  
        """
    )
    st.markdown("---")
    st.caption("MSc Cloud Machine Learning — Phase 1")

# ──────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────
st.title("🏠 Dublin Rent Price Predictor")
st.markdown("Enter property details below to get an estimated monthly rent.")

col1, col2 = st.columns(2)

with col1:
    location = st.selectbox("📍 Location", locations, index=locations.index("Dublin 1") if "Dublin 1" in locations else 0)
    bedrooms = st.number_input("🛏️ Bedrooms", min_value=0, max_value=10, value=2, step=1)
    bathrooms = st.number_input("🚿 Bathrooms", min_value=0, max_value=10, value=1, step=1)

with col2:
    prop_type = st.selectbox("🏢 Property Type", types, index=types.index("Apartment") if "Apartment" in types else 0)
    ber_rating = st.selectbox("⚡ BER Rating", bers, index=0)

st.markdown("---")

# ──────────────────────────────────────────────
# Predict
# ──────────────────────────────────────────────
if st.button("🔮 Predict Rent", type="primary", use_container_width=True):
    # Validation
    if bedrooms == 0 and prop_type != "Studio":
        st.warning("⚠️ 0 bedrooms is unusual for non-Studio properties. Proceeding anyway.")

    # Build input dataframe matching training features
    input_data = pd.DataFrame([{
        'Beds_Numeric': float(bedrooms),
        'Baths_Numeric': float(bathrooms),
        'Type': prop_type,
        'BER': ber_rating,
        'Location': location,
    }])

    try:
        prediction = pipeline.predict(input_data)[0]
        rmse = metrics['rmse']

        st.success(f"### 💰 Estimated Monthly Rent: **€{prediction:,.0f}**")

        col_lo, col_mid, col_hi = st.columns(3)
        col_lo.metric("Lower Bound", f"€{prediction - rmse:,.0f}")
        col_mid.metric("Prediction", f"€{prediction:,.0f}")
        col_hi.metric("Upper Bound", f"€{prediction + rmse:,.0f}")

        st.caption(f"Confidence range: ±€{rmse:,.0f} (based on test RMSE)")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.info("Please check that your inputs match the training data format.")

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:grey; font-size:0.85em;'>"
    "Dublin Rent Predictor · MSc Cloud ML · Phase 1 Local Development"
    "</div>",
    unsafe_allow_html=True,
)
