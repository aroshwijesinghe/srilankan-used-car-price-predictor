---
license: mit
tags:
- tabular-regression
- sklearn
- lightgbm
- catboost
- sri-lanka
---

# Sri Lanka Used Car Price Model

Trained tabular regression artifact for predicting Sri Lankan used-car listing prices in **LKR**.

**Selected model in the live app:** CatBoost (lowest validation RMSE; ensemble candidates also trained and compared).

## Files
- `price_model.joblib` — preprocessor + model bundle used by the Streamlit app
- `preprocessor.joblib` — standalone preprocessor copy

## Performance (held-out test)
- RMSE ≈ Rs. 579,714
- MAE ≈ Rs. 367,112
- R² ≈ 0.9768
- MAPE ≈ 8.42%
- ≈ **52.83%** lower RMSE than Linear Regression

## Links
- **Dataset:** [AroshN/sri-lanka-used-car-listings](https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings)
- **Live demo (Streamlit):** https://sri-lanka-used-car-price-predictor.streamlit.app/
- **GitHub:** https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor
