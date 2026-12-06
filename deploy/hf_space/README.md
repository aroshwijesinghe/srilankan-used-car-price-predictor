---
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

**Selected model:** CatBoost (lowest validation RMSE)

## Live demo
Docker Spaces require Hugging Face PRO on free accounts. Use the primary live app:

https://sri-lanka-used-car-price-predictor.streamlit.app/

## Links
- **Dataset:** [AroshN/sri-lanka-used-car-listings](https://huggingface.co/datasets/AroshN/sri-lanka-used-car-listings)
- **Model:** [AroshN/sri-lanka-used-car-price-model](https://huggingface.co/AroshN/sri-lanka-used-car-price-model)
- **Source code:** [GitHub](https://github.com/aroshwijesinghe/srilankan-used-car-price-predictor)
