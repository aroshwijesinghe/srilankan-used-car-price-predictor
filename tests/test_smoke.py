"""Smoke tests for model inference and Streamlit Cloud API compatibility."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import predict_price  # noqa: E402


def test_predict_price_returns_lkr() -> None:
    result = predict_price(
        {
            "brand": "Toyota",
            "model": "Aqua",
            "year_of_manufacture": 2018,
            "engine_cc": 1500,
            "fuel_type": "Hybrid",
            "transmission": "Automatic",
            "mileage_km": 65000,
            "condition": "Used",
            "district": "Colombo",
            "air_conditioning": "Available",
            "power_steering": "Available",
            "power_mirror": "Available",
            "power_window": "Available",
        }
    )
    assert "predicted_price_lkr" in result
    assert result["predicted_price_lkr"] >= 100_000
    assert result["model_name"]


def test_streamlit_app_avoids_width_stretch() -> None:
    """Streamlit Cloud 1.41 rejects width='stretch' on buttons/images."""
    source = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    assert 'width="stretch"' not in source
    assert "width='stretch'" not in source
    ast.parse(source)


def test_model_artifact_exists() -> None:
    assert (ROOT / "models" / "price_model.joblib").exists()


if __name__ == "__main__":
    test_model_artifact_exists()
    test_streamlit_app_avoids_width_stretch()
    test_predict_price_returns_lkr()
    print("All smoke tests passed.")
