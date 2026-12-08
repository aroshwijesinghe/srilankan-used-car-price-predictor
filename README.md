# Sri Lanka Used Car Price Predictor

Estimate a fair Sri Lankan used-car listing price in LKR, from tuned ensemble models through to a live Streamlit demo.

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://sri-lanka-used-car-price-predictor.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41.1-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5.0-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00)](https://catboost.ai/)
[![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20tuning-5C4EE5)](https://optuna.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Live demo:** https://sri-lanka-used-car-price-predictor.streamlit.app/

Built by [Arosh Wijesinghe](https://github.com/aroshwijesinghe), AI undergraduate at the University of Moratuwa.

## What it does

Buyers and sellers in Sri Lanka often need a quick, data-driven estimate of a fair used-car listing price across brands, districts, fuel types, and conditions. This project predicts that price in **LKR**. It cleans a curated listings dataset, trains linear and tree baselines plus Optuna-tuned boosted trees and ensembles, selects the model with the lowest validation RMSE, and serves it in an interactive Streamlit app with the evaluation beside the prediction.

## Key features

- Vehicle form with quick examples (Toyota Aqua in Colombo, Suzuki Alto in Gampaha, Nissan Leaf in Kandy)
- Fair listing price in rupees and lakhs, plus an uncertainty band from the selected model's test MAE
- In-app evaluation: metric cards, model comparison, prediction and residual charts, and tuned hyperparameters
- Training loop in `src/`: cleaning, one-hot encoding, Optuna search, voting and stacking ensembles, saved metrics and figures
- Dataset and model published on Hugging Face; the app runs on Streamlit Community Cloud

## Screenshots

| Home | Prediction |
| --- | --- |
| ![App home, with CatBoost selected](reports/presentation/screenshots/01_app_hero.png) | ![Estimated price for a 2015 Toyota Aqua](reports/presentation/screenshots/03_app_prediction.png) |

![Held-out test metrics shown in the app](reports/presentation/screenshots/04_app_insights.png)

More UI captures live in [`reports/presentation/screenshots/`](reports/presentation/screenshots/).

## Results

**Selected model:** CatBoost, chosen for the lowest validation RMSE. Numbers below are that model's held-out test scores, rounded to the nearest rupee from [`reports/metrics.json`](reports/metrics.json).

| Metric | CatBoost (test) |
| --- | ---: |
| RMSE | Rs. 579,714 |
| MAE | Rs. 367,112 |
| R² | 0.9768 |
| MAPE | 8.42% |
| RMSE vs linear regression | 52.83% lower |

| Model | Test RMSE (LKR) | Test MAE (LKR) | Test R² | Test MAPE |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | 1,229,018 | 846,270 | 0.8958 | 29.99% |
| Decision tree | 1,225,682 | 839,285 | 0.8964 | 19.56% |
| LightGBM | 627,508 | 402,994 | 0.9728 | 9.22% |
| **CatBoost (selected)** | **579,714** | **367,112** | **0.9768** | **8.42%** |
| Voting ensemble | 582,150 | 368,638 | 0.9766 | 8.38% |
| Stacking ensemble | 575,500 | 365,237 | 0.9772 | 8.35% |

This is regression (RMSE, MAE, R², MAPE), not classification. Charts are in [`reports/figures/`](reports/figures/). The write-up is [`reports/EVALUATION_EXPLAINED.md`](reports/EVALUATION_EXPLAINED.md). `reports/metrics.json` is the source of truth if a chart and the table ever disagree.

## Dataset

Curated Sri Lankan used-car listings: brand, model, year, mileage, engine size, fuel, transmission, condition, district, feature flags, and price in LKR. [`src/generate_dataset.py`](src/generate_dataset.py) builds a synthetic set informed by publicly observable local market patterns. It is not a scrape of a marketplace.

- Raw rows: **4,455**
- Cleaned rows used for modelling: **4,255** (brand-wise IQR outlier removal, range filters, `vehicle_age`)
- Split: train / validation / test (15% validation, 15% test, `random_state=42`)
- Data card: [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- Hugging Face: https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings

Listing prices are estimates, not confirmed sale prices, and are not a formal vehicle valuation.

## Modelling

- **Baselines:** linear regression, decision tree (`max_depth=8`)
- **Tuned models:** LightGBM and CatBoost, Optuna on validation RMSE (25 and 20 trials)
- **Ensembles:** voting regressor (LightGBM 0.45, CatBoost 0.55) and stacking with a Ridge meta-learner
- **Preprocessing:** standard scaling for numerics, one-hot encoding for categoricals
- **Selection:** lowest validation RMSE, then report held-out test metrics
- **Artifacts:** `models/price_model.joblib` (selected model, preprocessor, and the full model bundle)

## Getting started

```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
# training, charts, and the slide deck also need:
pip install -r requirements-dev.txt
```

Run the app locally (uses the checked-in model; no retraining required):

```bash
streamlit run app/streamlit_app.py
```

Smoke-check inference:

```bash
python tests/test_smoke.py
python src/predict.py
```

Reproduce training and reports:

```bash
python src/generate_dataset.py
python src/train.py
python src/sync_reports_from_metrics.py
python src/evaluate.py
python src/build_presentation.py
```

`packages.txt` (`libgomp1`) is the Streamlit Cloud system dependency for LightGBM. App theme: [`.streamlit/config.toml`](.streamlit/config.toml). The Hugging Face image uses Python 3.11 (`deploy/hf_space/Dockerfile`).

## Project structure

```
app/streamlit_app.py          # Interactive web app
app/assets/                   # Background and favicon
data/raw/                     # Generated listings
data/processed/               # Cleaned table, splits, preprocessor
docs/DATA_CARD.md             # Dataset documentation
models/                       # Trained artifacts
reports/                      # Metrics, figures, evaluation, presentation
src/generate_dataset.py       # Dataset creation
src/preprocess.py             # Cleaning, encoding, splits
src/train.py                  # Training, tuning, model selection
src/predict.py                # Inference helper
src/evaluate.py               # Charts and evaluation helpers
src/sync_reports_from_metrics.py
src/build_presentation.py     # Rebuild the PPTX
deploy/                       # Hugging Face dataset, model, and Space bundle
tests/test_smoke.py           # Inference and app smoke checks
requirements.txt              # App and training libraries
requirements-dev.txt          # Optuna, plots, python-pptx
packages.txt                  # Streamlit Cloud system packages
```

## Links

| Item | Location |
| --- | --- |
| Live demo | https://sri-lanka-used-car-price-predictor.streamlit.app/ |
| GitHub | https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor |
| Dataset (HF) | https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings |
| Model (HF) | https://huggingface.co/AroshN/sri-lanka-used-car-price-model |
| Presentation (PPTX) | [`reports/presentation/ML_Assignment_Presentation.pptx`](reports/presentation/ML_Assignment_Presentation.pptx) |
| Presentation outline | [`reports/PRESENTATION_OUTLINE.md`](reports/PRESENTATION_OUTLINE.md) |
| Project report | [`reports/REPORT.md`](reports/REPORT.md) |

### Deployment

Streamlit Community Cloud is the primary demo: branch `main`, entrypoint `app/streamlit_app.py`, system packages from `packages.txt`.

Hugging Face hosts the dataset and model. The Docker Space is staged under `deploy/hf_space/` and is not running on the free tier (Docker Spaces need HF PRO). Stage or publish with:

```bash
python deploy/publish_to_hf.py --stage-only
python deploy/publish_to_hf.py   # requires a write token
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Arosh Wijesinghe.
