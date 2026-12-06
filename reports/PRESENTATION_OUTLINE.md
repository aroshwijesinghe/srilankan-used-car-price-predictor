# Presentation Outline — Sri Lanka Used Car Price Predictor

**Deck file:** `reports/presentation/ML_Assignment_Presentation.pptx`  
**Rebuild:** `python src/build_presentation.py`  
**Live demo:** https://sri-lanka-used-car-price-predictor.streamlit.app/  
**GitHub:** https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor

## Slide 1 — Title
- Sri Lanka Used Car Price Predictor
- Regression ML assignment · Selected model: **CatBoost**
- Interactive Streamlit demo

## Slide 2 — Problem & objective
- Fair used-car listing prices in **LKR** are hard to judge by hand
- Predict price from brand, model, year, mileage, fuel, district, condition, features
- Ship trained model + usable web app

## Slide 3 — Dataset
- 4,455 raw → **4,255** cleaned Sri Lankan listings
- Local market context (Toyota/Suzuki/Honda heavy, hybrid/EV present, district effects)
- Target: `price_lkr`
- Docs: `docs/DATA_CARD.md` · HF dataset published

## Slide 4 — Method
- Cleaning + IQR outliers + one-hot + scaling
- Train / validation / test split
- Baselines: Linear Regression, Decision Tree
- Complex: LightGBM, CatBoost, Voting, Stacking (Optuna)
- Select by **lowest validation RMSE**

## Slide 5 — Results
From `reports/metrics.json` (selected = **catboost**):

| Metric | Value |
|---|---:|
| Test RMSE | Rs. 579,714 |
| Test MAE | Rs. 367,112 |
| Test R² | 0.9768 |
| Test MAPE | 8.42% |
| RMSE vs Linear | **−52.83%** |

## Slide 6–8 — Figures
1. `01_rmse_comparison.png` — model RMSE bars  
2. `03_pred_vs_actual.png` — calibration  
3. `04_residuals.png` — bias check  

## Slide 9 — App & deployment
- Streamlit: form → price + MAE uncertainty band + **View more** ML insights
- Streamlit Cloud live demo (primary)
- Hugging Face: dataset + model published
- HF Docker Space not hosted (PRO required); use Streamlit instead

## Slide 10 — Limits & close
- Listing prices ≠ guaranteed sold prices
- Policy / FX shocks can shift market
- Complex model clearly beats linear baseline
- End-to-end project complete: data → train → evaluate → deploy

## Suggested speaking time
~8–10 minutes (1 minute per major slide; spend extra on results + live demo).
