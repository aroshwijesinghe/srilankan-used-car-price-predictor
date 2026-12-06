# Evaluation Matrices & Metric Justifications

## Public links
| Resource | URL |
|---|---|
| GitHub | https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor |
| Dataset | https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings |
| Model | https://huggingface.co/AroshN/sri-lanka-used-car-price-model |
| Live demo | https://sri-lanka-used-car-price-predictor.streamlit.app/ |

## Acronym glossary
| Short | Long form |
|---|---|
| LKR | Sri Lankan Rupees |
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| MAPE | Mean Absolute Percentage Error |
| R² / R2 | Coefficient of Determination |
| IQR | Interquartile Range |
| CSV | Comma-Separated Values |
| GBDT | Gradient Boosted Decision Trees |

## 1. Why these evaluation metrics?

This is a **regression** problem (predict continuous price in Sri Lankan Rupees / LKR), so classification metrics such as accuracy or a confusion matrix are **not appropriate**.

| Metric | Long form | Formula idea | Why we use it here |
|---|---|---|---|
| **RMSE** | Root Mean Squared Error | sqrt(mean((actual - pred)^2)) | Penalises large pricing mistakes. **Primary selection metric**. |
| **MAE** | Mean Absolute Error | mean(|actual - pred|) | Easy to interpret in LKR. Shown in the app as an uncertainty band. |
| **R²** | Coefficient of Determination | variance explained | Shows how much price variation the model captures (0-1). |
| **MAPE** | Mean Absolute Percentage Error | mean absolute % error | Scale-free view across cheap and expensive cars. |

### Why not only R²?
R² can look strong even when absolute rupee error is still large. RMSE and MAE keep the business meaning (money).

### Why validation then test?
- **Validation:** tune hyperparameters / choose the winning complex model
- **Test:** final unbiased estimate after selection

## 2. How data was cleaned (summary)
1. Drop missing critical fields
2. Keep `price_lkr` > 100,000 LKR
3. Year 1995-2025; mileage 0-400,000 km; engine 0-6000 cc (0 for EV)
4. Create `vehicle_age`
5. Brand-wise IQR outlier removal
6. One-Hot Encoding + StandardScaler
7. Train / Validation / Test split

Raw rows: **4,455** -> Cleaned rows: **4,255**

## 3. Full evaluation matrix (from `reports/metrics.json`)

### Test set
| Model | RMSE (LKR) | MAE (LKR) | R² | MAPE (%) |
|:---|---:|---:|---:|---:|
| lightgbm | 627,508 | 402,994 | 0.9728 | 9.22 |
| **catboost (selected)** | **579,714** | **367,112** | **0.9768** | **8.42** |
| voting_ensemble | 582,150 | 368,638 | 0.9766 | 8.38 |
| stacking_ensemble | 575,500 | 365,237 | 0.9772 | 8.35 |
| linear_regression | 1,229,018 | 846,270 | 0.8958 | 29.99 |
| decision_tree | 1,225,682 | 839,285 | 0.8964 | 19.56 |

Selection used **validation RMSE** (not test). CatBoost won validation; stacking can look slightly stronger on test but was not selected by the locked rule.

### Validation set (selection)
| Model | RMSE (LKR) | MAE (LKR) | R² | MAPE (%) |
|:---|---:|---:|---:|---:|
| lightgbm | 687,102 | 388,903 | 0.9666 | 9.04 |
| **catboost** | **610,939** | **352,606** | **0.9736** | **8.46** |
| voting_ensemble | 627,291 | 354,242 | 0.9721 | 8.19 |
| stacking_ensemble | 611,500 | 351,558 | 0.9735 | 8.37 |
| linear_regression | 1,285,967 | 867,388 | 0.8829 | 32.26 |
| decision_tree | 1,414,778 | 914,857 | 0.8583 | 21.91 |

Files:
- `reports/evaluation_matrix.csv`
- `reports/evaluation_matrix_test.csv`
- `reports/metrics.json`

## 4. Selected model
- **Selected:** `catboost` (lowest validation RMSE among complex models)
- **Deployed in:** Streamlit live app
- **Test vs Linear Regression:** RMSE **52.83%** lower

| | Linear Regression | Selected (`catboost`) |
|---|---:|---:|
| RMSE (LKR) | 1,229,018 | 579,714 |
| MAE (LKR) | 846,270 | 367,112 |
| R² | 0.8958 | 0.9768 |
| MAPE (%) | 29.99 | 8.42 |

## 5. Why each modelling choice?
| Choice | Reason |
|---|---|
| Sri Lankan used-car data | Local market context for the assignment |
| Target = `price_lkr` | Directly useful for buyers/sellers |
| Train/val/test split | Prevents leaking tuning into the final score |
| One-hot + scaling | Mixed categorical/numeric tabular inputs |
| Optuna tuning | Systematic search for depth, learning rate, regularisation |
| Baseline comparison | Proves the complex model is justified |
| CatBoost as final model | Best validation RMSE; strong tabular performance |

## 6. How to read the figures
1. `01_rmse_comparison.png` — lower bar is better
2. `02_metrics_heatmap.png` — relative scores across models
3. `03_pred_vs_actual.png` — points near the diagonal are accurate
4. `04_residuals.png` — centred near 0 means little systematic bias
5. `05_baseline_vs_selected.png` — direct baseline gap
6. `06_brand_distribution.png` / `07_price_distribution.png` — dataset context

## 7. Limitations
- Metrics reflect **listing-style** prices, not guaranteed sold prices
- Market shocks (tax / import / FX) can shift future prices
- MAPE is less stable on very cheap cars; RMSE/MAE remain primary
