from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "loss_model.joblib"

COMMODITIES = ["Apple", "Banana", "Maize", "Mango", "Milk",
               "Onion", "Potato", "Rice", "Tomato", "Wheat"]
COUNTRIES = ["Brazil", "Germany", "India", "Kenya", "Nigeria", "USA", "Vietnam"]
STAGES = ["Harvest", "Post-harvest handling", "Storage",
          "Transport", "Wholesale", "Retail"]
STORAGE_TYPES = ["None", "Ambient", "Cold storage"]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="Post-Harvest Food Loss Estimator", page_icon="🌾")
st.title("🌾 Post-Harvest Food Loss Estimator")
st.write("Estimate the percentage of food lost for a crop at a given "
         "supply chain stage.")
st.caption("Note: the model is trained on a synthetic dataset, not real FAO data.")

col1, col2 = st.columns(2)
with col1:
    commodity = st.selectbox("Commodity", COMMODITIES)
    country = st.selectbox("Country", COUNTRIES)
    stage = st.selectbox("Supply chain stage", STAGES)
with col2:
    storage = st.selectbox("Storage type", STORAGE_TYPES)
    transit_days = st.slider("Transit days", 1, 14, 5)

if st.button("Estimate loss"):
    model = load_model()
    row = pd.DataFrame([{
        "commodity": commodity,
        "country": country,
        "stage": stage,
        "storage_type": storage,
        "transit_days": transit_days,
    }])
    loss = float(model.predict(row)[0])
    st.metric("Estimated food loss", f"{loss:.1f}%")

    if storage != "Cold storage":
        cold = row.copy()
        cold["storage_type"] = "Cold storage"
        cold_loss = float(model.predict(cold)[0])
        saved = loss - cold_loss
        if saved > 0:
            st.success(f"With cold storage, loss could drop to about "
                       f"{cold_loss:.1f}% (saving about {saved:.1f} points).")
    else:
        st.info("Cold storage is already selected.")