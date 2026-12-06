---
license: mit
task_categories:
- tabular-regression
language:
- en
tags:
- sri-lanka
- used-cars
- vehicle-pricing
- tabular
pretty_name: Sri Lankan Used Car Listings
size_categories:
- 1K<n<10K
---

# Data Card — Sri Lankan Used Car Listings

## Dataset title
**Sri Lankan Used Car Listings**

## Summary
A curated tabular dataset of used-car listing attributes and prices in **Sri Lankan Rupees (LKR)**, covering popular brands and districts in Sri Lanka. Built to train and demo local-market price prediction models.

## Motivation / Sri Lankan context
Vehicle ownership costs and second-hand market prices are a major household decision in Sri Lanka. Prices vary strongly by brand popularity (especially Toyota/Suzuki/Honda), import condition (used vs reconditioned), fuel type (including hybrids), and location (Colombo and suburbs vs outstation districts).

## Source
- **Type:** Curated synthetic dataset informed by publicly observable Sri Lankan used-vehicle market patterns (brand/model mix, district concentration, typical feature fields on local listing sites).
- **Not a direct scrape** of any marketplace database dump.
- Generator script available in the companion GitHub repository: `src/generate_dataset.py`

## Publisher links
- **Dataset URL:** https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings
- **Model URL:** https://huggingface.co/AroshN/sri-lanka-used-car-price-model
- **Live demo:** https://sri-lanka-used-car-price-predictor.streamlit.app/
- **GitHub repository:** https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor

## Records
- Raw generated listings: **4,455** (`sri_lanka_used_car_listings.csv`)
- Cleaned rows used for modelling: **4,255** (`sri_lanka_used_car_listings_cleaned.csv`)
- One row = one vehicle listing snapshot

## Files
| File | Description |
|---|---|
| `sri_lanka_used_car_listings.csv` | Full curated dataset (4,455 rows) |
| `sri_lanka_used_car_listings_cleaned.csv` | Cleaned modelling subset (4,255 rows) |

## Columns

| Column | Type | Description |
|---|---|---|
| `listing_id` | string | Unique listing identifier |
| `brand` | categorical | Manufacturer (e.g. Toyota, Honda, Suzuki) |
| `model` | categorical | Model name |
| `year_of_manufacture` | integer | Manufacturing year |
| `engine_cc` | integer | Engine capacity in cc (`0` for pure EV where applicable) |
| `fuel_type` | categorical | Petrol / Diesel / Hybrid / Electric |
| `transmission` | categorical | Automatic / Manual / Tiptronic |
| `mileage_km` | integer | Odometer reading in kilometres |
| `condition` | categorical | Used / Reconditioned / Brand New |
| `district` | categorical | Sri Lankan district / major city area |
| `air_conditioning` | categorical | Available / Not Available |
| `power_steering` | categorical | Available / Not Available |
| `power_mirror` | categorical | Available / Not Available |
| `power_window` | categorical | Available / Not Available |
| `price_lkr` | integer | Listed price in Sri Lankan Rupees |

## Collection / generation process
1. Define brand–model catalog reflecting common Sri Lankan market presence.
2. Sample districts with higher weight on Colombo / Gampaha (market concentration).
3. Sample year, mileage, condition, transmission and feature flags with realistic constraints.
4. Derive listing price from structured market factors + noise.
5. Apply IQR-style cleaning before modelling.

## Intended use
- Tabular regression and ensemble modelling experiments
- Interactive demos for Sri Lankan used-car price estimation

## Out-of-scope / limitations
- Not verified completed transactions; prices reflect listing-style estimates.
- Market conditions change with taxes, import policy, fuel prices and FX rates.
- Mileage and option features are simulated with constraints; treat as modelling signal, not audited ground truth.
- Geographic coverage is district-level, not neighbourhood-level.
- Luxury brands are under-represented relative to mass-market brands by design.

## Ethical considerations
- No personal seller identities, phone numbers or exact addresses.
- Should not be used alone for financial/legal vehicle valuation advice.

## License
MIT

## Citation
```
Sri Lankan Used Car Listings.
https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings
```
