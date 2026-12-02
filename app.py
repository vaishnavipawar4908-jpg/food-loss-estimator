from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Post-Harvest Food Loss Estimator",
    page_icon="🌾",
    layout="centered",
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "food_loss_synthetic.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "loss_model.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🌾 Post-Harvest Food Loss Estimator (Cold Chain)")
st.write(
    "Estimate post-harvest food loss (%) by commodity, country, supply chain stage, "
    "storage type, and transit days."
)

if not DATA_PATH.exists() or not MODEL_PATH.exists():
    st.error(
        "Missing `data/food_loss_synthetic.csv` or `models/loss_model.joblib`. "
        "Run `src/generate_data.py` and `src/train_model.py` first."
    )
    st.stop()

df = load_data()
model = load_model()

col1, col2 = st.columns(2)

with col1:
    commodity = st.selectbox("Commodity", sorted(df["commodity"].unique()))
    country = st.selectbox("Country", sorted(df["country"].unique()))
    transit_days = st.slider("Transit Days", min_value=0, max_value=10, value=3)

with col2:
    stage = st.selectbox("Supply Chain Stage", sorted(df["supply_chain_stage"].unique()))
    storage = st.selectbox("Storage Type", sorted(df["storage_type"].unique()))

input_df = pd.DataFrame(
    [
        {
            "commodity": commodity,
            "country": country,
            "supply_chain_stage": stage,
            "storage_type": storage,
            "transit_days": transit_days,
        }
    ]
)

predicted_loss = float(model.predict(input_df)[0])
predicted_loss = max(0.0, min(60.0, predicted_loss))

st.divider()
st.metric(label="Estimated Food Loss", value=f"{predicted_loss:.2f}%")

st.subheader(f"Average Synthetic Loss Across Stages for {commodity}")
crop_stage_df = (
    df[df["commodity"] == commodity]
    .groupby("supply_chain_stage", as_index=False)["loss_percentage"]
    .mean()
    .sort_values("loss_percentage", ascending=False)
)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.barh(crop_stage_df["supply_chain_stage"], crop_stage_df["loss_percentage"], color="#2E7D32")
ax.set_xlabel("Average Loss (%)")
ax.set_ylabel("Stage")
ax.set_xlim(0, 60)
ax.invert_yaxis()
plt.tight_layout()
st.pyplot(fig)

st.divider()
st.caption(
    "Disclaimer: This app uses a synthetic dataset generated with rule-based assumptions "
    "inspired by the structure of the FAO Food Loss & Waste Database. It is NOT real FAO data."
)