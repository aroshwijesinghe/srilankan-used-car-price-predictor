# Sri Lanka Used Car Price Predictor

End-to-end machine learning project that estimates fair **used-car listing prices in LKR**, trains an ensemble model on Sri Lankan market data, and ships an interactive **Streamlit** app.

## Problem
Buyers and sellers in Sri Lanka often lack a quick, data-driven estimate of a fair used-car listing price across brands, districts, fuel types and conditions. This project predicts listing price in **LKR** from vehicle attributes.

## Links
| Resource | URL |
|---|---|
| GitHub repository | https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor |
| Published dataset | https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings |
| Trained model | https://huggingface.co/AroshN/sri-lanka-used-car-price-model |
| Live demo (Streamlit) | https://sri-lanka-used-car-price-predictor.streamlit.app/ |

## Dataset
- Sri Lankan used-car listings (brand, model, year, mileage, fuel, transmission, condition, district, features, price in LKR).
- Data card: [`docs/DATA_CARD.md`](docs/DATA_CARD.md)
- Raw CSV: `data/raw/sri_lanka_used_car_listings.csv`
- Generator: `python src/generate_dataset.py`

## Model
- **Baseline:** Linear Regression, Decision Tree
- **Ensemble models:** LightGBM, CatBoost, Voting ensemble, Stacking ensemble
- **Tuning:** Optuna hyperparameter search on validation RMSE
- **Selection:** best model by validation RMSE, then evaluated on a held-out test set
- Metrics: `reports/metrics.json`

## Project structure
```
app/streamlit_app.py          # Web application
data/raw/                     # Raw dataset
data/processed/               # Cleaned splits + preprocessor
docs/DATA_CARD.md             # Dataset documentation
models/                       # Trained artifacts
reports/                      # Metrics, figures, evaluation notes
src/generate_dataset.py       # Dataset creation
src/preprocess.py             # Cleaning + encoding
src/train.py                  # Training + tuning
src/predict.py                # Inference helper
deploy/                       # Hugging Face publish helpers
requirements.txt
```

## Setup
```bash
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Reproduce training
```bash
python src/generate_dataset.py
python src/train.py
python src/predict.py
```

## Run the app locally
```bash
streamlit run app/streamlit_app.py
```

## Deployment
**Live app:** https://sri-lanka-used-car-price-predictor.streamlit.app/

### Streamlit Community Cloud
- Repository: `aroshwijesinghe/srilankan-used-car-price-predictor`
- Branch: `main`
- Main file: `app/streamlit_app.py`
- Python: 3.12 recommended
- System packages: `packages.txt` (`libgomp1` for LightGBM)
- Theme / toolbar: `.streamlit/config.toml` (dark theme, minimal toolbar, Deploy button hidden in-app)

Pushing to `main` triggers a Cloud rebuild. After UI changes, confirm the app reboot finishes on the Streamlit dashboard.

### Hugging Face
- Dataset: https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings
- Model: https://huggingface.co/AroshN/sri-lanka-used-car-price-model
- Optional Space helpers: `deploy/hf_space/` (Docker Spaces currently require HF PRO)

Refresh the Space staging bundle (no token required):
```bash
python deploy/publish_to_hf.py --stage-only
```

Publish dataset / Space / model (needs a write token):
```bash
# PowerShell
$env:HF_TOKEN = "hf_..."
python deploy/publish_to_hf.py
```

## License
MIT
