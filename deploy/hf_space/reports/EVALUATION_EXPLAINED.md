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
| MedAE | Median Absolute Error |
| MAPE | Mean Absolute Percentage Error |
| R² / R2 | Coefficient of Determination |
| IQR | Interquartile Range |
| CSV | Comma-Separated Values |
| GBDT | Gradient Boosted Decision Trees |

## 1. Why these evaluation metrics?

This is a **regression** problem (predict continuous price in Sri Lankan Rupees / LKR), so classification metrics such as accuracy or a confusion matrix are **not appropriate**.

| Metric | Long form | Formula idea | Why we use it here |
|---|---|---|---|
| **RMSE** | Root Mean Squared Error | √ mean((actual − pred)²) | Penalises large pricing mistakes. **Primary selection metric**. |
| **MAE** | Mean Absolute Error | mean(|actual − pred|) | Easy to interpret in Sri Lankan Rupees (LKR). Shown in the app as an uncertainty band. |
| **MedAE** | Median Absolute Error | median(|actual − pred|) | Robust “typical” error. |
| **R²** | Coefficient of Determination | variance explained | Shows how much price variation the model captures (0–1). |
| **MAPE** | Mean Absolute Percentage Error | mean absolute % error | Scale-free view across cheap and expensive cars. |

### Why not only Coefficient of Determination (R²)?
Coefficient of Determination (R²) can look strong even when absolute rupee error is still large. Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE) keep the business meaning (money).

## 2. How data was cleaned (summary)
1. Drop missing critical fields  
2. Keep price_lkr > 100,000 Sri Lankan Rupees (LKR)  
3. Year 1995–2025; mileage 0–400,000 km; engine 0–6000 cc (0 for Electric Vehicle / EV)  
4. Create vehicle_age  
5. Brand-wise Interquartile Range (IQR) outlier removal  
6. One-Hot Encoding + StandardScaler  
7. Train / Validation / Test split  

Raw rows: **4,455** → Cleaned rows: **4,255**

## 3. Full evaluation matrix (test set)

| Model | RMSE (Root Mean Squared Error, LKR) | MAE (Mean Absolute Error, LKR) | MedAE (Median Absolute Error, LKR) | R² (Coefficient of Determination) | MAPE (Mean Absolute Percentage Error, %) |
|---|---:|---:|---:|---:|---:|
| lightgbm | 685,374 | 450,640 | 280,231 | 0.9676 | 10.13 |
| catboost | 586,665 | 380,087 | 248,717 | 0.9763 | 8.87 |
| voting_ensemble | 605,350 | 387,899 | 247,510 | 0.9747 | 8.62 |
| stacking_ensemble | 586,148 | 378,938 | 242,003 | 0.9763 | 8.73 |
| linear_regression | 1,229,018 | 846,270 | 593,223 | 0.8958 | 29.99 |
| decision_tree | 1,225,682 | 839,285 | 567,033 | 0.8964 | 19.56 |

## 4. Selected model
- **Selected:** catboost (lowest validation RMSE; deployed in the live app)  
- **Rule:** lowest validation Root Mean Squared Error (RMSE)  
- **Test improvement:** Root Mean Squared Error (RMSE) **≈52.8%** lower than Linear Regression  
- **Live demo:** https://sri-lanka-used-car-price-predictor.streamlit.app/

## 5. Limitations
- Listing-style prices, not confirmed sales  
- Market / Foreign Exchange (FX) shifts  
- Mean Absolute Percentage Error (MAPE) is less stable on very cheap cars; Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE) remain primary  
