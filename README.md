# Post-Harvest Food Loss Estimator (Cold Chain)

An interactive Streamlit web application that estimates percentage post-harvest food loss based on commodity, country, supply chain stage, storage type, and transit days.

## Dataset Disclaimer
This project uses a **synthetic dataset** generated with rule-based logic and random noise, modeled on the structure of the FAO Food Loss & Waste Database. It is **not** real FAO data.

## Project Structure
- `app.py` - Streamlit frontend application
- `src/generate_data.py` - Rule-based synthetic dataset generator (5,000 rows)
- `src/train_model.py` - Scikit-learn preprocessing pipeline, model comparison, and saved model (`models/loss_model.joblib`)
- `data/food_loss_synthetic.csv` - Generated synthetic dataset
- `models/loss_model.joblib` - Serialized regression pipeline
- `docs/app_screenshot.png` - Screenshot of the app

## How to Run
1. Install libraries: `python -m pip install -r requirements.txt`
2. Generate data: `python src/generate_data.py`
3. Train model: `python src/train_model.py`
4. Start the app: `python -m streamlit run app.py`

## Model Results
| Model | R2 | MAE (percentage points) |
|---|---|---|
| Linear Regression | 0.831 | 2.79 |
| Random Forest (selected) | 0.902 | 2.09 |
| Gradient Boosting | 0.902 | 2.09 |

The selected model is a Random Forest Regressor, saved in `models/loss_model.joblib`.

## Example Result
Tomato, India, Transport, 7 transit days: estimated loss is 36.8% with no storage, and 14.6% with cold storage (a saving of about 22 percentage points).

![App screenshot](docs/app_screenshot.png)

## Live App
(Add your Streamlit link here after deployment)