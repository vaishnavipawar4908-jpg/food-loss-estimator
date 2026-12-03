from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "food_loss_synthetic.csv"

# Base loss % for each crop (perishables lose more)
COMMODITY_BASE = {
    "Tomato": 18, "Mango": 15, "Banana": 14, "Milk": 12, "Apple": 10,
    "Potato": 9, "Onion": 8, "Maize": 6, "Rice": 5, "Wheat": 4,
}
# Some stages lose more food than others
STAGE_FACTOR = {
    "Harvest": 1.0, "Post-harvest handling": 0.8, "Storage": 1.1,
    "Transport": 1.3, "Wholesale": 0.7, "Retail": 0.9,
}
# Cold storage reduces loss, no storage increases it
STORAGE_FACTOR = {"None": 1.4, "Ambient": 1.0, "Cold storage": 0.5}
# Infrastructure differences between countries
COUNTRY_FACTOR = {
    "India": 1.1, "Kenya": 1.2, "Nigeria": 1.3, "Brazil": 1.0,
    "Vietnam": 1.0, "USA": 0.7, "Germany": 0.6,
}


def main(n_rows=5000, seed=42):
    rng = np.random.default_rng(seed)
    commodity = rng.choice(list(COMMODITY_BASE), n_rows)
    country = rng.choice(list(COUNTRY_FACTOR), n_rows)
    stage = rng.choice(list(STAGE_FACTOR), n_rows)
    storage = rng.choice(list(STORAGE_FACTOR), n_rows, p=[0.25, 0.45, 0.30])
    transit_days = rng.integers(1, 15, n_rows)

    loss = np.array([
        COMMODITY_BASE[c] * STAGE_FACTOR[s] * STORAGE_FACTOR[st]
        * COUNTRY_FACTOR[co] * (1 + 0.05 * d)
        for c, s, st, co, d in zip(commodity, stage, storage, country, transit_days)
    ])
    loss = loss + rng.normal(0, 1.5, n_rows)  # random noise
    loss = np.clip(loss, 0.5, 70).round(2)

    df = pd.DataFrame({
        "commodity": commodity,
        "country": country,
        "stage": stage,
        "storage_type": storage,
        "transit_days": transit_days,
        "loss_percent": loss,
    })
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {DATA_PATH}")


if __name__ == "__main__":
    main()