from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "food_loss_synthetic.csv"
MODEL_PATH = ROOT / "models" / "loss_model.joblib"

CAT_COLS = ["commodity", "country", "stage", "storage_type"]
NUM_COLS = ["transit_days"]


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[CAT_COLS + NUM_COLS]
    y = df["loss_percent"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    best_name, best_r2, best_pipe = None, -1, None
    for name, model in models.items():
        pre = ColumnTransformer(
            [("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)],
            remainder="passthrough",
        )
        pipe = Pipeline([("prep", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        print(f"{name}: R2 = {r2:.3f}, MAE = {mae:.2f} percentage points")
        if r2 > best_r2:
            best_name, best_r2, best_pipe = name, r2, pipe

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_PATH, compress=3)
    print(f"\nBest model: {best_name} (R2 = {best_r2:.3f})")
    print(f"Saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()