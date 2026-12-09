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

## How to run

The clone already contains the dataset, the trained model, and the report files. Local prediction does not use a database or any environment variables.

### Prerequisites

- **Python 3.10 or newer.** `numpy==2.2.6` in [`requirements.txt`](requirements.txt) requires Python >= 3.10. `streamlit==1.41.1` also excludes Python 3.9.7. The Hugging Face image pins Python 3.11 in [`deploy/hf_space/Dockerfile`](deploy/hf_space/Dockerfile).
- **Git.**
- **Linux only:** the OpenMP library `libgomp1`. LightGBM loads `libgomp.so.1`. Streamlit Community Cloud installs it from [`packages.txt`](packages.txt). Windows wheels ship their own OpenMP runtime.

Pinned runtime libraries in `requirements.txt`: NumPy 2.2.6, pandas 2.2.3, scikit-learn 1.6.1, LightGBM 4.5.0, CatBoost 1.2.10, joblib 1.4.2, Streamlit 1.41.1.

### 1. Clone

```bash
git clone https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor.git
cd srilankan-used-car-price-predictor
```

Run every later command from this directory.

### 2. Install dependencies

macOS and Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows Command Prompt (`python` can be `py` when the `python` command is not on PATH):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, use Command Prompt and `.venv\Scripts\activate` instead. That batch file does not depend on the execution policy.

`requirements.txt` is enough to run the app, `src/predict.py`, and `tests/test_smoke.py`. Training, charts, the slide deck, and Hugging Face publishing also need:

```bash
pip install -r requirements-dev.txt
```

That file includes `requirements.txt` plus matplotlib, seaborn, Optuna, PyYAML, python-pptx, tabulate, and huggingface_hub. `packages.txt` is an apt package list for Streamlit Cloud, not a pip file.

### 3. Model and data

Nothing else to download. The app loads [`models/price_model.joblib`](models/price_model.joblib) (selected model, preprocessor, and the full model bundle). Listings are already in [`data/raw/`](data/raw/) and [`data/processed/`](data/processed/).

### 4. Start the app

```bash
streamlit run app/streamlit_app.py
```

Open **http://localhost:8501**. Streamlit's default port is 8501, and [`.streamlit/config.toml`](.streamlit/config.toml) does not change it. That file sets `headless = true`, so the process does not open a browser. The first launch prints a usage-statistics notice.

The browser tab title is **Sri Lanka Used Car Price Predictor**. The page heading is **Used Car Price Predictor**, with quick examples (Toyota Aqua · Colombo, Suzuki Alto · Gampaha, Nissan Leaf · Kandy) and a **Predict price** button. The form opens on a 2015 Toyota Aqua, hybrid, automatic, 63,000 km, Colombo. After you predict, the page shows an estimated fair listing price in rupees and lakhs, the model name, and an uncertainty band from the selected model's test MAE.

### 5. Tests

```bash
python tests/test_smoke.py
python src/predict.py
```

`tests/test_smoke.py` checks that `models/price_model.joblib` exists, that a sample prediction returns a price, and that `app/streamlit_app.py` does not use `width="stretch"`. It prints `All smoke tests passed.` The repository does not depend on pytest; run the file with Python.

`python src/predict.py` prints a price dict for a sample 2018 Toyota Aqua in Colombo. With the checked-in artifact the model name is `catboost`.

### 6. Optional: regenerate data, retrain, and rebuild reports

Skip this section to use the checked-in model. These commands overwrite files in `data/`, `models/`, and `reports/`. Install `requirements-dev.txt` first, and stay in the repository root.

```bash
python src/generate_dataset.py
python src/train.py
python src/evaluate.py
python src/sync_reports_from_metrics.py
python src/build_presentation.py
```

- `src/generate_dataset.py` writes `data/raw/sri_lanka_used_car_listings.csv`. The default is `--n-rows 4500`, and the random generator is seeded (`numpy` Generator seed 42). `--output` is relative to the current directory.
- `src/train.py` cleans that CSV (the same step as `python src/preprocess.py`), tunes LightGBM for 25 Optuna trials and CatBoost for 20, fits the voting and stacking ensembles, and writes `models/price_model.joblib`, `models/best_model.joblib`, `models/preprocessor.joblib`, and `reports/metrics.json`. The Optuna studies have no sampler seed, so a new run can choose different hyperparameters, select a different model, and change the scores in the Results section.
- `src/evaluate.py` redraws `reports/figures/*.png`, rewrites `reports/EVALUATION_EXPLAINED.md`, and writes the evaluation CSVs with a MedAE column. It needs `tabulate` (pulled in by `requirements-dev.txt`) because it calls `DataFrame.to_markdown()`.
- `src/sync_reports_from_metrics.py` rewrites those three CSVs from `reports/metrics.json` only: no MedAE column, and the baseline column is named `Selected Model`. That is the CSV layout committed in this repo. Running it after `evaluate.py` replaces the CSVs evaluate just wrote. It does not redraw the figures.
- `src/build_presentation.py` rebuilds `reports/presentation/ML_Assignment_Presentation.pptx` and `.pdf` from the metrics, figures, and the screenshots already in `reports/presentation/screenshots/`. It also copies them into `moodle_submission/`, which is gitignored.

### 7. Optional: Hugging Face and Docker

Stage the Space bundle locally. This deletes and recreates [`deploy/hf_space/`](deploy/hf_space/). The README it writes is the short template inside `deploy/publish_to_hf.py`, which drops the extra paragraphs currently committed in `deploy/hf_space/README.md`.

```bash
python deploy/publish_to_hf.py --stage-only
```

Upload the dataset, model, and Space. Create a write token at https://huggingface.co/settings/tokens and pass it as `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN`. The app never reads this token.

```bash
# macOS / Linux
export HF_TOKEN="hf_..."

# Windows PowerShell
# $env:HF_TOKEN = "hf_..."

# Windows Command Prompt
# set HF_TOKEN=hf_...

python deploy/publish_to_hf.py
```

`deploy/publish_to_hf.py` imports `huggingface_hub` (in `requirements-dev.txt`, minimum 0.25.0, which is the first release that provides `huggingface_hub.errors`). Docker Spaces need Hugging Face PRO; on a free account the script skips the Space with HTTP 402 and still uploads the dataset and model. The public demo is the Streamlit Cloud app.

To run the staged image yourself, from `deploy/hf_space/` (Python 3.11, container port 7860):

```bash
docker build -t sri-lanka-used-car-price .
docker run --rm -p 7860:7860 sri-lanka-used-car-price
```

Then open **http://localhost:7860**.

### Troubleshooting

- **`ImportError: libgomp.so.1: cannot open shared object file` on Linux.** Install the package named in `packages.txt`: `sudo apt-get install -y libgomp1`.
- **`generate_dataset.py` writes the CSV somewhere else, and training still uses the old file.** Its default `--output` is `data/raw/sri_lanka_used_car_listings.csv` relative to the current directory. `train.py` always reads that path under the repository root. Run the generator from the repository root.
- **`ModuleNotFoundError: No module named 'preprocess'`.** `src/train.py` imports its sibling with `from preprocess import prepare_splits`. Run `python src/train.py`. `python -m src.train` does not put `src/` on the import path, so that form fails.
- **The app says `Model artifact not found. Run python src/train.py first.`** `models/price_model.joblib` is missing. A normal clone includes it. Restore the file, or train a new one with `python src/train.py`.
- **`src/evaluate.py` or `src/train.py` prints `FutureWarning: 'force_all_finite' was renamed to 'ensure_all_finite'`.** scikit-learn 1.6 emits that while loading the saved LightGBM and CatBoost estimators. The scripts continue. `evaluate.py` is done when it prints `Wrote ... EVALUATION_EXPLAINED.md`.
- **`python deploy/publish_to_hf.py` exits with `Missing HF_TOKEN`.** Set `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` to a write token. `--stage-only` does not need a token.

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
requirements-dev.txt          # Optuna, plots, slides, tabulate, huggingface_hub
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

Streamlit Community Cloud is the primary demo: branch `main`, entrypoint `app/streamlit_app.py`, Python dependencies from `requirements.txt`, system package `libgomp1` from `packages.txt`.

Hugging Face hosts the dataset and model. The Docker Space under `deploy/hf_space/` is not running on the free tier (Docker Spaces need HF PRO). Staging and publishing commands are in [How to run](#how-to-run).

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Arosh Wijesinghe.
