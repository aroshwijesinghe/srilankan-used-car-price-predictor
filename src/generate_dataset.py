"""
Generate a curated Sri Lankan used-car listings dataset.

Market ranges are informed by publicly visible listing patterns on Sri Lankan
vehicle marketplaces (e.g. ikman.lk / riyasewana.com style markets) and
common brand/model presence in Sri Lanka. This is a curated synthetic dataset
— not a scrape of any third-party database.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# Popular brands/models in the Sri Lankan used market
VEHICLE_CATALOG = {
    "Toyota": {
        "Aqua": {"engine_cc": 1500, "fuel": ["Hybrid", "Petrol"], "base": 48},
        "Prius": {"engine_cc": 1800, "fuel": ["Hybrid"], "base": 72},
        "Corolla": {"engine_cc": 1500, "fuel": ["Petrol", "Hybrid"], "base": 65},
        "Vitz": {"engine_cc": 1000, "fuel": ["Petrol"], "base": 38},
        "Axio": {"engine_cc": 1500, "fuel": ["Petrol", "Hybrid"], "base": 55},
        "Premio": {"engine_cc": 1500, "fuel": ["Petrol", "Hybrid"], "base": 78},
        "CHR": {"engine_cc": 1800, "fuel": ["Hybrid", "Petrol"], "base": 95},
        "Raize": {"engine_cc": 1000, "fuel": ["Petrol"], "base": 68},
        "Hilux": {"engine_cc": 2800, "fuel": ["Diesel"], "base": 140},
        "Land Cruiser Prado": {"engine_cc": 2800, "fuel": ["Diesel", "Petrol"], "base": 280},
    },
    "Honda": {
        "Fit": {"engine_cc": 1300, "fuel": ["Hybrid", "Petrol"], "base": 45},
        "Vezel": {"engine_cc": 1500, "fuel": ["Hybrid", "Petrol"], "base": 88},
        "Civic": {"engine_cc": 1800, "fuel": ["Petrol", "Hybrid"], "base": 70},
        "Grace": {"engine_cc": 1500, "fuel": ["Hybrid", "Petrol"], "base": 58},
        "CR-V": {"engine_cc": 2000, "fuel": ["Petrol", "Hybrid"], "base": 110},
        "City": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 52},
    },
    "Suzuki": {
        "Alto": {"engine_cc": 800, "fuel": ["Petrol"], "base": 28},
        "Wagon R": {"engine_cc": 660, "fuel": ["Petrol", "Hybrid"], "base": 35},
        "Swift": {"engine_cc": 1200, "fuel": ["Petrol"], "base": 42},
        "Spacia": {"engine_cc": 660, "fuel": ["Petrol", "Hybrid"], "base": 40},
        "Hustler": {"engine_cc": 660, "fuel": ["Petrol", "Hybrid"], "base": 44},
        "Every": {"engine_cc": 660, "fuel": ["Petrol"], "base": 32},
    },
    "Nissan": {
        "Leaf": {"engine_cc": 0, "fuel": ["Electric"], "base": 55},
        "Note": {"engine_cc": 1200, "fuel": ["Hybrid", "Petrol"], "base": 48},
        "March": {"engine_cc": 1200, "fuel": ["Petrol"], "base": 30},
        "X-Trail": {"engine_cc": 2000, "fuel": ["Petrol", "Hybrid"], "base": 95},
        "Sunny": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 36},
    },
    "Mitsubishi": {
        "Montero": {"engine_cc": 3200, "fuel": ["Diesel"], "base": 160},
        "Outlander": {"engine_cc": 2000, "fuel": ["Hybrid", "Petrol"], "base": 100},
        "Xpander": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 85},
        "Lancer": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 40},
        "Attrage": {"engine_cc": 1200, "fuel": ["Petrol"], "base": 38},
    },
    "Micro": {
        "Panda": {"engine_cc": 1000, "fuel": ["Petrol"], "base": 18},
        "Trend": {"engine_cc": 1000, "fuel": ["Petrol"], "base": 22},
        "VXI": {"engine_cc": 1000, "fuel": ["Petrol"], "base": 20},
    },
    "Hyundai": {
        "Elantra": {"engine_cc": 1600, "fuel": ["Petrol"], "base": 48},
        "Tucson": {"engine_cc": 2000, "fuel": ["Petrol", "Diesel"], "base": 90},
        "i10": {"engine_cc": 1200, "fuel": ["Petrol"], "base": 28},
        "Kona": {"engine_cc": 0, "fuel": ["Electric"], "base": 75},
    },
    "BMW": {
        "320i": {"engine_cc": 2000, "fuel": ["Petrol"], "base": 145},
        "X1": {"engine_cc": 2000, "fuel": ["Petrol", "Diesel"], "base": 160},
        "520d": {"engine_cc": 2000, "fuel": ["Diesel"], "base": 180},
    },
    "Mercedes-Benz": {
        "C200": {"engine_cc": 2000, "fuel": ["Petrol"], "base": 175},
        "E300": {"engine_cc": 2100, "fuel": ["Diesel", "Hybrid"], "base": 220},
        "A180": {"engine_cc": 1600, "fuel": ["Petrol"], "base": 130},
    },
    "MG": {
        "ZS": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 72},
        "HS": {"engine_cc": 1500, "fuel": ["Petrol"], "base": 85},
        "ZSEV": {"engine_cc": 0, "fuel": ["Electric"], "base": 78},
    },
}

DISTRICTS = {
    "Colombo": 1.18,
    "Gampaha": 1.08,
    "Kalutara": 1.02,
    "Kandy": 0.98,
    "Galle": 0.96,
    "Kurunegala": 0.92,
    "Matara": 0.94,
    "Negombo": 1.05,
    "Ratnapura": 0.90,
    "Anuradhapura": 0.88,
    "Jaffna": 0.93,
    "Badulla": 0.89,
    "Nuwara Eliya": 0.95,
    "Hambantota": 0.91,
    "Batticaloa": 0.87,
}

DISTRICT_WEIGHTS = np.array(
    [0.28, 0.16, 0.07, 0.10, 0.06, 0.07, 0.04, 0.05, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02]
)

CONDITIONS = ["Used", "Reconditioned", "Brand New"]
CONDITION_WEIGHTS = [0.82, 0.14, 0.04]
TRANSMISSIONS = ["Automatic", "Manual", "Tiptronic"]
TRANSMISSION_WEIGHTS = [0.68, 0.27, 0.05]


def _sample_vehicle() -> tuple[str, str, dict]:
    brand = RNG.choice(list(VEHICLE_CATALOG.keys()), p=_brand_probs())
    model = RNG.choice(list(VEHICLE_CATALOG[brand].keys()))
    return brand, model, VEHICLE_CATALOG[brand][model]


def _brand_probs() -> list[float]:
    # Reflect Sri Lankan market skew toward Toyota / Suzuki / Honda
    raw = {
        "Toyota": 0.30,
        "Honda": 0.16,
        "Suzuki": 0.18,
        "Nissan": 0.10,
        "Mitsubishi": 0.08,
        "Micro": 0.05,
        "Hyundai": 0.05,
        "BMW": 0.03,
        "Mercedes-Benz": 0.02,
        "MG": 0.03,
    }
    return [raw[b] for b in VEHICLE_CATALOG.keys()]


def _price_lakhs(
    base: float,
    yom: int,
    mileage: int,
    fuel: str,
    transmission: str,
    condition: str,
    district_factor: float,
    engine_cc: int,
) -> float:
    age = 2025 - yom
    age_factor = max(0.35, 1.0 - age * 0.045)
    mileage_factor = max(0.55, 1.0 - (mileage / 250_000) * 0.45)

    fuel_factor = {
        "Hybrid": 1.12,
        "Electric": 1.08,
        "Petrol": 1.00,
        "Diesel": 1.05,
    }[fuel]

    transmission_factor = {"Automatic": 1.08, "Tiptronic": 1.05, "Manual": 0.92}[transmission]
    condition_factor = {"Brand New": 1.35, "Reconditioned": 1.12, "Used": 1.00}[condition]
    engine_factor = 1.0 + min(engine_cc, 3000) / 20000 if engine_cc else 1.05

    noise = float(RNG.normal(0, 0.08))
    price = (
        base
        * age_factor
        * mileage_factor
        * fuel_factor
        * transmission_factor
        * condition_factor
        * district_factor
        * engine_factor
        * (1.0 + noise)
    )
    # Soft floor/ceiling by segment
    price = float(np.clip(price, 8.0, 450.0))
    return round(price, 2)


def generate(n_rows: int = 4500) -> pd.DataFrame:
    rows = []
    for i in range(n_rows):
        brand, model, spec = _sample_vehicle()
        fuel = RNG.choice(spec["fuel"])
        engine_cc = spec["engine_cc"]
        if fuel == "Electric":
            engine_cc = 0
        elif fuel == "Hybrid" and engine_cc == 0:
            engine_cc = 1500

        # Newer cars more common for popular imports; older for budget segments
        if brand in {"BMW", "Mercedes-Benz", "MG"}:
            yom = int(RNG.integers(2014, 2025))
        elif brand == "Micro":
            yom = int(RNG.integers(2010, 2020))
        else:
            yom = int(RNG.integers(2008, 2025))

        age = max(0, 2025 - yom)
        # Realistic mileage with noise (not a fixed formula)
        annual = float(RNG.normal(11_000, 3_500))
        annual = max(3_000, annual)
        mileage = int(max(1_500, age * annual + RNG.normal(0, 4_000)))
        if age == 0:
            mileage = int(RNG.integers(500, 8_000))

        condition = str(RNG.choice(CONDITIONS, p=CONDITION_WEIGHTS))
        if yom >= 2024 and condition == "Used" and RNG.random() < 0.4:
            condition = "Brand New"
        if condition == "Brand New":
            mileage = int(RNG.integers(50, 2_500))
            yom = max(yom, 2023)

        transmission = str(RNG.choice(TRANSMISSIONS, p=TRANSMISSION_WEIGHTS))
        if fuel in {"Hybrid", "Electric"} and transmission == "Manual" and RNG.random() < 0.85:
            transmission = "Automatic"

        district = str(RNG.choice(list(DISTRICTS.keys()), p=DISTRICT_WEIGHTS))
        district_factor = DISTRICTS[district]

        # Feature options common on Sri Lankan listing forms
        air_conditioning = "Available" if RNG.random() > 0.08 else "Not Available"
        power_steering = "Available" if RNG.random() > 0.12 else "Not Available"
        power_mirror = "Available" if RNG.random() > 0.25 else "Not Available"
        power_window = "Available" if RNG.random() > 0.18 else "Not Available"

        price_lakhs = _price_lakhs(
            base=spec["base"],
            yom=yom,
            mileage=mileage,
            fuel=fuel,
            transmission=transmission,
            condition=condition,
            district_factor=district_factor,
            engine_cc=engine_cc,
        )

        # Convert to LKR (1 lakh = 100,000)
        price_lkr = int(round(price_lakhs * 100_000, -3))

        rows.append(
            {
                "listing_id": f"LK-{i+1:05d}",
                "brand": brand,
                "model": model,
                "year_of_manufacture": yom,
                "engine_cc": int(engine_cc),
                "fuel_type": fuel,
                "transmission": transmission,
                "mileage_km": mileage,
                "condition": condition,
                "district": district,
                "air_conditioning": air_conditioning,
                "power_steering": power_steering,
                "power_mirror": power_mirror,
                "power_window": power_window,
                "price_lkr": price_lkr,
            }
        )

    df = pd.DataFrame(rows)
    # Drop a few extreme outliers intentionally then clip for quality
    q01, q99 = df["price_lkr"].quantile([0.01, 0.99])
    df = df[(df["price_lkr"] >= q01) & (df["price_lkr"] <= q99)].reset_index(drop=True)
    df["listing_id"] = [f"LK-{i+1:05d}" for i in range(len(df))]
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-rows", type=int, default=4500)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/sri_lanka_used_car_listings.csv"),
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.n_rows)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows -> {args.output}")
    print(df.head(3).to_string(index=False))
    print("\nPrice summary (LKR):")
    print(df["price_lkr"].describe().to_string())


if __name__ == "__main__":
    main()
