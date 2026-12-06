# Sri Lanka Used Car Price Predictor

End-to-end ML assignment: estimate fair **used-car listing prices in LKR**, train and compare models on Sri Lankan market data, and ship an interactive **Streamlit** demo.

## Final deliverables
| Item | Location |
|---|---|
| Live demo | https://sri-lanka-used-car-price-predictor.streamlit.app/ |
| GitHub | https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor |
| Dataset (HF) | https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings |
| Model (HF) | https://huggingface.co/AroshN/sri-lanka-used-car-price-model |
| Presentation (PPTX) | [`reports/presentation/ML_Assignment_Presentation.pptx`](reports/presentation/ML_Assignment_Presentation.pptx) |
| Presentation outline | [`reports/PRESENTATION_OUTLINE.md`](reports/PRESENTATION_OUTLINE.md) |
| Evaluation write-up | [`reports/EVALUATION_EXPLAINED.md`](reports/EVALUATION_EXPLAINED.md) |
| Data card | [`docs/DATA_CARD.md`](docs/DATA_CARD.md) |

## Problem
Buyers and sellers in Sri Lanka often lack a quick, data-driven estimate of a fair used-car listing price across brands, districts, fuel types and conditions. This project predicts listing price in **LKR** from vehicle attributes.

## Results (selected model)
- **Selected model:** `catboost` (lowest validation RMSE)
- **Test RMSE:** Rs. 579,714  
- **Test MAE:** Rs. 367,112  
- **Test R²:** 0.9768  
- **Test MAPE:** 8.42%  
- **RMSE vs Linear Regression:** **−52.83%**

Source of truth: [`reports/metrics.json`](reports/metrics.json)

## What the app does
1. Enter vehicle details (or tap a quick example)
2. Predict a fair listing price + MAE uncertainty band
3. Open **View more** for evaluation matrices, charts, baselines, and modelling notes

## Dataset
- Sri Lankan used-car listings (brand, model, year, mileage, fuel, transmission, condition, district, features, price in LKR)
- Raw: 4,455 rows → Cleaned for modelling: **4,255**
- Data card: [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- Generator: `python src/generate_dataset.py`

## Modelling
- **Baselines:** Linear Regression, Decision Tree
- **Complex models:** LightGBM, CatBoost, Voting ensemble, Stacking ensemble
- **Tuning:** Optuna on validation RMSE
- **Selection:** best validation RMSE → report held-out test metrics
- This is **regression** (RMSE / MAE / R² / MAPE) — not classification / confusion matrices

## Project structure
```
app/streamlit_app.py          # Interactive web app
app/assets/                   # Background + favicon
data/raw/                     # Raw dataset
data/processed/               # Cleaned splits + preprocessor
docs/DATA_CARD.md             # Dataset documentation
models/                       # Trained artifacts
reports/                      # Metrics, figures, evaluation, presentation
src/generate_dataset.py       # Dataset creation
src/preprocess.py             # Cleaning + encoding
src/train.py                  # Training + tuning
src/predict.py                # Inference helper
src/evaluate.py               # Charts / evaluation helpers
src/sync_reports_from_metrics.py
src/build_presentation.py     # Rebuild PPTX
deploy/                       # Hugging Face publish helpers
requirements.txt
packages.txt                  # Streamlit Cloud system deps (libgomp1)
```

## Setup
```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
# optional local training extras:
pip install -r requirements-dev.txt
```

## Reproduce training & reports
```bash
python src/generate_dataset.py
python src/train.py
python src/predict.py
python src/sync_reports_from_metrics.py
python src/build_presentation.py
```

## Run the app locally
```bash
streamlit run app/streamlit_app.py
```

## Deployment status (project close)
### Streamlit Community Cloud — primary live demo
- Repo: `aroshwijesinghe/srilankan-used-car-price-predictor`
- Branch: `main`
- Main file: `app/streamlit_app.py`
- System packages: `packages.txt`
- Config: `.streamlit/config.toml`
- URL: https://sri-lanka-used-car-price-predictor.streamlit.app/

### Hugging Face
- Dataset + model: published and updated
- Docker Space: **not hosted** on free tier (HF PRO required for Docker Spaces)
- Staging bundle: `deploy/hf_space/` via `python deploy/publish_to_hf.py --stage-only`
- Publish (write token): `python deploy/publish_to_hf.py`

## License
MIT
