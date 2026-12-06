r"""
Publish dataset + Streamlit Space to Hugging Face Hub.

Usage (PowerShell):
  $env:HF_TOKEN = "hf_..."
  .\.venv\Scripts\python.exe deploy\publish_to_hf.py
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo, upload_folder, whoami

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "deploy" / "hf_dataset"
SPACE_STAGING = ROOT / "deploy" / "hf_space"

DATASET_REPO = "AroshN/sri-lanka-used-car-listings"
SPACE_REPO = "AroshN/sri-lanka-used-car-price-predictor"
MODEL_REPO = "AroshN/sri-lanka-used-car-price-model"


def require_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        print("Missing HF_TOKEN. Create a write token at https://huggingface.co/settings/tokens")
        print('Then run:  $env:HF_TOKEN = "hf_..."')
        sys.exit(1)
    return token


def stage_space() -> None:
    if SPACE_STAGING.exists():
        shutil.rmtree(SPACE_STAGING)
    SPACE_STAGING.mkdir(parents=True)

    # App + inference + model + evaluation artifacts needed at runtime
    copies = [
        (ROOT / "app" / "streamlit_app.py", SPACE_STAGING / "app" / "streamlit_app.py"),
        (ROOT / "app" / "assets" / "app_bg_car.jpg", SPACE_STAGING / "app" / "assets" / "app_bg_car.jpg"),
        (ROOT / "app" / "assets" / "favicon.svg", SPACE_STAGING / "app" / "assets" / "favicon.svg"),
        (ROOT / "src" / "predict.py", SPACE_STAGING / "src" / "predict.py"),
        (ROOT / "src" / "__init__.py", SPACE_STAGING / "src" / "__init__.py"),
        (ROOT / "models" / "price_model.joblib", SPACE_STAGING / "models" / "price_model.joblib"),
        (ROOT / "models" / "preprocessor.joblib", SPACE_STAGING / "models" / "preprocessor.joblib"),
        (ROOT / ".streamlit" / "config.toml", SPACE_STAGING / ".streamlit" / "config.toml"),
        (ROOT / "reports" / "metrics.json", SPACE_STAGING / "reports" / "metrics.json"),
        (ROOT / "reports" / "evaluation_matrix.csv", SPACE_STAGING / "reports" / "evaluation_matrix.csv"),
        (ROOT / "reports" / "evaluation_matrix_test.csv", SPACE_STAGING / "reports" / "evaluation_matrix_test.csv"),
        (ROOT / "reports" / "baseline_vs_selected.csv", SPACE_STAGING / "reports" / "baseline_vs_selected.csv"),
        (ROOT / "reports" / "EVALUATION_EXPLAINED.md", SPACE_STAGING / "reports" / "EVALUATION_EXPLAINED.md"),
        (ROOT / "data" / "processed" / "cleaned_listings.csv", SPACE_STAGING / "data" / "processed" / "cleaned_listings.csv"),
    ]
    for src, dst in copies:
        if not src.exists():
            raise FileNotFoundError(f"Required file missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    figures_src = ROOT / "reports" / "figures"
    figures_dst = SPACE_STAGING / "reports" / "figures"
    figures_dst.mkdir(parents=True, exist_ok=True)
    for fig in figures_src.glob("*.png"):
        shutil.copy2(fig, figures_dst / fig.name)

    # Slim runtime deps for the Space
    (SPACE_STAGING / "requirements.txt").write_text(
        "\n".join(
            [
                "numpy>=1.24.0",
                "pandas>=2.0.0",
                "scikit-learn>=1.3.0",
                "lightgbm>=4.0.0",
                "catboost>=1.2.0",
                "joblib>=1.3.0",
                "streamlit>=1.28.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # HF Spaces no longer offers a native Streamlit SDK — use Docker.
    (SPACE_STAGING / "Dockerfile").write_text(
        "\n".join(
            [
                "FROM python:3.11-slim",
                "",
                "WORKDIR /app",
                "",
                "RUN apt-get update && apt-get install -y --no-install-recommends \\",
                "    build-essential \\",
                "    && rm -rf /var/lib/apt/lists/*",
                "",
                "COPY requirements.txt .",
                "RUN pip install --no-cache-dir -r requirements.txt",
                "",
                "COPY . .",
                "",
                "EXPOSE 7860",
                'ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0',
                "ENV STREAMLIT_SERVER_PORT=7860",
                "ENV STREAMLIT_SERVER_HEADLESS=true",
                "ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false",
                "",
                'CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0"]',
                "",
            ]
        ),
        encoding="utf-8",
    )

    readme = """---
title: Sri Lanka Used Car Price Predictor
emoji: 🚗
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
datasets:
- AroshN/sri-lanka-used-car-listings
tags:
- tabular
- regression
- sri-lanka
- used-cars
- streamlit
short_description: Predict Sri Lankan used-car listing prices in LKR
---

# Sri Lanka Used Car Price Predictor

Interactive Streamlit demo that predicts used-car listing prices in **LKR** from brand, model, year, mileage, fuel type, district and other attributes.

- **Dataset:** [AroshN/sri-lanka-used-car-listings](https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings)
- **Source code:** [GitHub](https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor)
"""
    (SPACE_STAGING / "README.md").write_text(readme, encoding="utf-8")


def publish_dataset(api: HfApi, token: str) -> str:
    create_repo(DATASET_REPO, repo_type="dataset", exist_ok=True, private=False, token=token)
    upload_folder(
        folder_path=str(DATASET_DIR),
        repo_id=DATASET_REPO,
        repo_type="dataset",
        token=token,
        commit_message="Add Sri Lankan used car listings dataset and data card",
    )
    url = f"https://huggingface.co/datasets/{DATASET_REPO}"
    print(f"Dataset published: {url}")
    return url


def publish_space(api: HfApi, token: str) -> str | None:
    """Docker Spaces currently require HF PRO on free accounts."""
    from huggingface_hub.errors import HfHubHTTPError

    stage_space()
    try:
        create_repo(
            SPACE_REPO,
            repo_type="space",
            exist_ok=True,
            private=False,
            token=token,
            space_sdk="docker",
        )
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 402:
            print(
                "Space skipped: Docker Spaces need Hugging Face PRO "
                "(https://huggingface.co/pro)."
            )
            print(
                "Use the free Streamlit Cloud app instead: "
                "https://sri-lanka-used-car-price-predictor.streamlit.app/"
            )
            return None
        raise

    upload_folder(
        folder_path=str(SPACE_STAGING),
        repo_id=SPACE_REPO,
        repo_type="space",
        token=token,
        commit_message="Deploy Streamlit used-car price predictor (Docker Space)",
    )
    url = f"https://huggingface.co/spaces/{SPACE_REPO}"
    print(f"Space published: {url}")
    return url


def publish_model(api: HfApi, token: str) -> str:
    """Optional: upload trained joblib artifact as a model repo."""
    create_repo(MODEL_REPO, repo_type="model", exist_ok=True, private=False, token=token)
    model_dir = ROOT / "deploy" / "hf_model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "models" / "price_model.joblib", model_dir / "price_model.joblib")
    shutil.copy2(ROOT / "models" / "preprocessor.joblib", model_dir / "preprocessor.joblib")
    (model_dir / "README.md").write_text(
        """---
license: mit
tags:
- tabular-regression
- sklearn
- lightgbm
- catboost
- sri-lanka
---

# Sri Lanka Used Car Price Model

Trained stacking / ensemble artifact for predicting used-car listing prices in LKR.

**Files**
- `price_model.joblib` — preprocessor + model bundle used by the Streamlit app
- `preprocessor.joblib` — standalone preprocessor copy

**Dataset:** [AroshN/sri-lanka-used-car-listings](https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings)  
**Demo:** [AroshN/sri-lanka-used-car-price-predictor](https://huggingface.co/spaces/AroshN/sri-lanka-used-car-price-predictor)
""",
        encoding="utf-8",
    )
    upload_folder(
        folder_path=str(model_dir),
        repo_id=MODEL_REPO,
        repo_type="model",
        token=token,
        commit_message="Add trained used-car price model artifacts",
    )
    url = f"https://huggingface.co/{MODEL_REPO}"
    print(f"Model published: {url}")
    return url


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"--stage-only", "stage"}:
        stage_space()
        print(f"Staged Space files in: {SPACE_STAGING}")
        return

    token = require_token()
    api = HfApi(token=token)
    info = whoami(token=token)
    print(f"Logged in as: {info.get('name')}")

    dataset_url = publish_dataset(api, token)
    space_url = publish_space(api, token)
    model_url = publish_model(api, token)

    print("\n=== DONE ===")
    print(f"Dataset: {dataset_url}")
    print(f"Space:   {space_url or 'skipped (HF PRO required for Docker Spaces)'}")
    print(f"Model:   {model_url}")
    print("Streamlit: https://sri-lanka-used-car-price-predictor.streamlit.app/")


if __name__ == "__main__":
    main()
