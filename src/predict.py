"""Inference helpers for the trained price model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

FEATURE_ORDER = [
    "year_of_manufacture",
    "engine_cc",
    "mileage_km",
    "vehicle_age",
    "brand",
    "model",
    "fuel_type",
    "transmission",
    "condition",
    "district",
    "air_conditioning",
    "power_steering",
    "power_mirror",
    "power_window",
]


def load_artifact(path: Path | None = None):
    root = Path(__file__).resolve().parents[1]
    path = path or (root / "models" / "price_model.joblib")
    return joblib.load(path)


def predict_price(inputs: dict, artifact=None) -> dict:
    if artifact is None:
        artifact = load_artifact()

    row = dict(inputs)
    if "vehicle_age" not in row:
        row["vehicle_age"] = 2025 - int(row["year_of_manufacture"])

    frame = pd.DataFrame([{k: row[k] for k in FEATURE_ORDER}])
    X = artifact["preprocessor"].transform(frame)
    pred = float(artifact["model"].predict(X)[0])
    pred = max(pred, 100_000)

    return {
        "predicted_price_lkr": int(round(pred, -3)),
        "predicted_price_lakhs": round(pred / 100_000, 2),
        "model_name": artifact.get("model_name", "unknown"),
    }


if __name__ == "__main__":
    sample = {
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
    print(predict_price(sample))
