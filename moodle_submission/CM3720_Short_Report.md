# Final Project Report — Sri Lanka Used Car Price Predictor

## 1. Executive summary
This project builds a regression model that estimates fair **Sri Lankan used-car listing prices in LKR**, evaluates multiple baselines and boosted-tree ensembles, and deploys an interactive Streamlit application for end users.

**Selected model:** CatBoost  
**Test R²:** 0.9768 · **Test MAE:** Rs. 367,112 · **RMSE improvement vs Linear:** 52.83%

## 2. Problem statement
Used-car buyers and sellers in Sri Lanka need a quick, transparent estimate of a fair listing price. Prices vary by brand popularity, age, mileage, fuel type (including hybrid/EV), condition, and district. The system predicts continuous `price_lkr` from those attributes.

## 3. Data
- Curated Sri Lankan listings dataset (local market context)
- Raw rows: 4,455 → cleaned modelling rows: **4,255**
- Documented in `docs/DATA_CARD.md`
- Published: https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings

## 4. Method
1. Clean critical fields, clip ranges, create `vehicle_age`, brand-wise IQR outlier removal  
2. One-hot encode categoricals + scale numerics  
3. Train / validation / test split  
4. Train baselines (Linear Regression, Decision Tree)  
5. Train / Optuna-tune LightGBM & CatBoost; build Voting & Stacking ensembles  
6. Select by **lowest validation RMSE**; report test metrics  

Classification metrics (accuracy, confusion matrix) are **not** used because the target is continuous.

## 5. Results
See `reports/metrics.json`, `reports/evaluation_matrix.csv`, and `reports/EVALUATION_EXPLAINED.md`.

Selected (**catboost**) vs Linear Regression on test:

| Metric | Linear | CatBoost |
|---|---:|---:|
| RMSE (LKR) | 1,229,018 | 579,714 |
| MAE (LKR) | 846,270 | 367,112 |
| R² | 0.8958 | 0.9768 |
| MAPE (%) | 29.99 | 8.42 |

Figures: `reports/figures/01_*.png` … `07_*.png`

## 6. Application
Streamlit app (`app/streamlit_app.py`):
- Quick examples + guided vehicle form
- Price prediction with ± test MAE uncertainty band
- **View more** insights: evaluation matrix, metric rationale, baselines, charts, hyperparameters

Live: https://sri-lanka-used-car-price-predictor.streamlit.app/

## 7. Deployment
| Channel | Status |
|---|---|
| GitHub | https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor |
| Streamlit Cloud | Live (primary demo) |
| HF Dataset | Published |
| HF Model | Published |
| HF Docker Space | Not hosted (PRO required) |

## 8. Limitations
- Listing prices ≠ confirmed sale prices  
- Tax / import / FX shocks can change future levels  
- MAPE less stable on very cheap cars; RMSE/MAE remain primary  

## 9. Conclusion
The project completes the assignment loop: local dataset → preprocessing → tuned complex model with baseline comparison → evaluation matrices & figures → interactive deployed demo and presentation materials.
