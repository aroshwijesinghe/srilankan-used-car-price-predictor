"""Data cleaning and feature preparation for Sri Lankan used-car price model."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = [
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

NUMERIC = ["year_of_manufacture", "engine_cc", "mileage_km", "vehicle_age"]

TARGET = "price_lkr"


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = CATEGORICAL + ["year_of_manufacture", "engine_cc", "mileage_km", TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=CATEGORICAL + NUMERIC[:3] + [TARGET])
    out = out[out[TARGET] > 100_000]
    out = out[out["year_of_manufacture"].between(1995, 2025)]
    out = out[out["mileage_km"].between(0, 400_000)]
    out = out[out["engine_cc"].between(0, 6000)]
    out["vehicle_age"] = 2025 - out["year_of_manufacture"]
    # Remove extreme price outliers per brand using IQR
    cleaned_parts = []
    for _, group in out.groupby("brand"):
        q1, q3 = group[TARGET].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cleaned_parts.append(group[group[TARGET].between(lower, upper)])
    out = pd.concat(cleaned_parts, ignore_index=True)
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )


def prepare_splits(
    raw_path: Path,
    processed_dir: Path,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> dict:
    processed_dir.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw(raw_path))
    df.to_csv(processed_dir / "cleaned_listings.csv", index=False)

    feature_cols = NUMERIC + CATEGORICAL
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=test_size + val_size, random_state=random_state
    )
    relative_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=1 - relative_val, random_state=random_state
    )

    preprocessor = build_preprocessor()
    X_train_p = preprocessor.fit_transform(X_train)
    X_val_p = preprocessor.transform(X_val)
    X_test_p = preprocessor.transform(X_test)

    joblib.dump(preprocessor, processed_dir / "preprocessor.joblib")
    joblib.dump(
        {
            "feature_cols": feature_cols,
            "categorical": CATEGORICAL,
            "numeric": NUMERIC,
            "target": TARGET,
        },
        processed_dir / "feature_meta.joblib",
    )

    for name, Xx, yy in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        part = Xx.copy()
        part[TARGET] = yy.values
        part.to_csv(processed_dir / f"{name}.csv", index=False)

    return {
        "X_train": X_train_p,
        "X_val": X_val_p,
        "X_test": X_test_p,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "raw_frames": {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        },
        "n_rows": len(df),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    stats = prepare_splits(
        root / "data" / "raw" / "sri_lanka_used_car_listings.csv",
        root / "data" / "processed",
    )
    print(f"Prepared {stats['n_rows']} cleaned rows")
    print(
        "Shapes:",
        stats["X_train"].shape,
        stats["X_val"].shape,
        stats["X_test"].shape,
    )
