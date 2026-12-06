"""
Generate evaluation matrices, charts, and a written explanation of every metric choice.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100)
    medae = float(np.median(np.abs(y_true - y_pred)))
    return {
        "RMSE (LKR)": round(rmse, 2),
        "MAE (LKR)": round(mae, 2),
        "MedAE (LKR)": round(medae, 2),
        "R2": round(r2, 4),
        "MAPE (%)": round(mape, 2),
    }


def load_split(name: str):
    df = pd.read_csv(ROOT / "data" / "processed" / f"{name}.csv")
    y = df["price_lkr"]
    X = df.drop(columns=["price_lkr"])
    return X, y


def main() -> None:
    artifact = joblib.load(ROOT / "models" / "price_model.joblib")
    with open(ROOT / "reports" / "metrics.json", encoding="utf-8") as f:
        saved = json.load(f)

    preprocessor = artifact["preprocessor"]
    models = artifact["all_models"]
    best_name = artifact["model_name"]

    X_test, y_test = load_split("test")
    X_val, y_val = load_split("val")
    X_test_p = preprocessor.transform(X_test)
    X_val_p = preprocessor.transform(X_val)

    # ---- Evaluation matrix (all models x metrics) ----
    rows = []
    preds_test = {}
    for name, model in models.items():
        pred = model.predict(X_test_p)
        preds_test[name] = pred
        m = regression_metrics(y_test, pred)
        m["Model"] = name
        m["Split"] = "test"
        rows.append(m)
        pred_v = model.predict(X_val_p)
        mv = regression_metrics(y_val, pred_v)
        mv["Model"] = name
        mv["Split"] = "validation"
        rows.append(mv)

    matrix = pd.DataFrame(rows)
    matrix = matrix[
        ["Model", "Split", "RMSE (LKR)", "MAE (LKR)", "MedAE (LKR)", "R2", "MAPE (%)"]
    ]
    matrix.to_csv(ROOT / "reports" / "evaluation_matrix.csv", index=False)

    test_matrix = matrix[matrix["Split"] == "test"].drop(columns=["Split"]).set_index("Model")
    test_matrix.to_csv(ROOT / "reports" / "evaluation_matrix_test.csv")

    # ---- Chart 1: RMSE comparison ----
    order = [
        "linear_regression",
        "decision_tree",
        "lightgbm",
        "catboost",
        "voting_ensemble",
        "stacking_ensemble",
    ]
    plot_df = test_matrix.loc[[m for m in order if m in test_matrix.index]].copy()
    colors = ["#9AA5B1" if m in {"linear_regression", "decision_tree"} else "#0B6E4F" for m in plot_df.index]
    if best_name in plot_df.index:
        colors[list(plot_df.index).index(best_name)] = "#F4A261"

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar([m.replace("_", "\n") for m in plot_df.index], plot_df["RMSE (LKR)"], color=colors)
    ax.set_title("Evaluation Matrix — Test RMSE by Model")
    ax.set_ylabel("RMSE (LKR)")
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.set_xlabel("Grey = baseline · Green = complex · Orange = selected")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_rmse_comparison.png", dpi=160)
    plt.close(fig)

    # ---- Chart 2: multi-metric heatmap (normalized) ----
    heat = plot_df[["RMSE (LKR)", "MAE (LKR)", "MAPE (%)"]].copy()
    # lower is better → invert for display where higher = better
    heat_norm = 1 - (heat - heat.min()) / (heat.max() - heat.min() + 1e-9)
    heat_norm["R2"] = (plot_df["R2"] - plot_df["R2"].min()) / (
        plot_df["R2"].max() - plot_df["R2"].min() + 1e-9
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.heatmap(
        heat_norm.rename(index=lambda s: s.replace("_", " ")),
        annot=plot_df[["RMSE (LKR)", "MAE (LKR)", "MAPE (%)", "R2"]].rename(
            index=lambda s: s.replace("_", " ")
        ),
        fmt=".3g",
        cmap="YlGn",
        ax=ax,
        cbar_kws={"label": "Relative score (higher better)"},
    )
    ax.set_title("Evaluation Heatmap — Raw metrics annotated, colour = relative quality")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_metrics_heatmap.png", dpi=160)
    plt.close(fig)

    # ---- Chart 3: predicted vs actual for best model ----
    best_pred = preds_test[best_name]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(y_test / 1e6, best_pred / 1e6, alpha=0.45, s=28, c="#0B6E4F")
    lims = [
        min(y_test.min(), best_pred.min()) / 1e6,
        max(y_test.max(), best_pred.max()) / 1e6,
    ]
    ax.plot(lims, lims, "--", color="#E76F51", linewidth=2, label="Perfect prediction")
    ax.set_xlabel("Actual price (million LKR)")
    ax.set_ylabel("Predicted price (million LKR)")
    ax.set_title(f"Predicted vs Actual — {best_name.replace('_', ' ')}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_pred_vs_actual.png", dpi=160)
    plt.close(fig)

    # ---- Chart 4: residual distribution ----
    residuals = (y_test - best_pred) / 1e6
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(residuals, bins=35, kde=True, color="#2A9D8F", ax=ax)
    ax.axvline(0, color="#E76F51", linestyle="--", linewidth=2)
    ax.set_xlabel("Residual (Actual − Predicted) in million LKR")
    ax.set_title("Residual Distribution — selected model")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_residuals.png", dpi=160)
    plt.close(fig)

    # ---- Chart 5: baseline vs selected ----
    compare = pd.DataFrame(
        {
            "Metric": ["RMSE (LKR)", "MAE (LKR)", "MAPE (%)", "R2"],
            "Linear Regression": [
                test_matrix.loc["linear_regression", "RMSE (LKR)"],
                test_matrix.loc["linear_regression", "MAE (LKR)"],
                test_matrix.loc["linear_regression", "MAPE (%)"],
                test_matrix.loc["linear_regression", "R2"],
            ],
            "Selected Ensemble": [
                test_matrix.loc[best_name, "RMSE (LKR)"],
                test_matrix.loc[best_name, "MAE (LKR)"],
                test_matrix.loc[best_name, "MAPE (%)"],
                test_matrix.loc[best_name, "R2"],
            ],
        }
    )
    compare.to_csv(ROOT / "reports" / "baseline_vs_selected.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, metric, scale in [
        (axes[0], "RMSE (LKR)", 1),
        (axes[1], "MAE (LKR)", 1),
    ]:
        vals = [
            test_matrix.loc["linear_regression", metric],
            test_matrix.loc[best_name, metric],
        ]
        b = ax.bar(["Linear\nRegression", "Selected\nEnsemble"], vals, color=["#9AA5B1", "#F4A261"])
        ax.set_title(metric)
        ax.bar_label(b, fmt="%.0f")
    fig.suptitle("Baseline vs Selected Complex Model", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_baseline_vs_selected.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ---- Dataset overview charts ----
    raw = pd.read_csv(ROOT / "data" / "raw" / "sri_lanka_used_car_listings.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    raw["brand"].value_counts().plot(kind="bar", color="#0B6E4F", ax=ax)
    ax.set_title("Dataset Composition — Listings by Brand")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_brand_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(raw["price_lkr"] / 1e6, bins=40, color="#264653", ax=ax)
    ax.set_xlabel("Price (million LKR)")
    ax.set_title("Dataset — Price Distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_price_distribution.png", dpi=160)
    plt.close(fig)

    # ---- Markdown explanation ----
    improvement = saved["baseline_comparison"]["rmse_improvement_vs_linear_pct"]
    best_test = saved["test_metrics"][best_name]
    linear_test = saved["test_metrics"]["linear_regression"]

    md = f"""# Evaluation Matrices & Metric Justifications

## 1. Why these evaluation metrics?

This is a **regression** problem (predict continuous price in LKR), so classification metrics such as accuracy or a confusion matrix are **not appropriate**. Instead we use a metric matrix:

| Metric | Formula idea | Why we use it here |
|---|---|---|
| **RMSE** | √ mean((actual − pred)²) | Penalises large pricing mistakes more heavily. Important because a Rs. 5M miss is worse than several small misses. Used as the **primary selection metric**. |
| **MAE** | mean(|actual − pred|) | Easy to interpret in rupees: average absolute error a user can expect. Shown in the app as an uncertainty band. |
| **MedAE** | median(|actual − pred|) | Robust to a few extreme listings; shows “typical” error. |
| **R²** | variance explained | Shows how much price variation the model captures (0–1). Good for comparing models on the same data. |
| **MAPE (%)** | mean absolute % error | Scale-free view of error; useful because car prices range from ~1M to 20M+ LKR. |

### Why not only R²?
R² can look strong even when absolute rupee error is still large. RMSE/MAE keep the business meaning (money).

### Why validation then test?
- **Validation:** tune hyperparameters / choose the winning complex model.
- **Test:** final unbiased estimate after selection (reported below).

## 2. Full evaluation matrix (test set)

{test_matrix.to_markdown()}

Files:
- `reports/evaluation_matrix.csv` (validation + test)
- `reports/evaluation_matrix_test.csv` (test only)

## 3. Selected model and reasons

- **Selected model:** `{best_name}`
- **Selection rule:** lowest **validation RMSE** among complex models (LightGBM, CatBoost, Voting, Stacking).
- **Why stacking over a single tree booster?** Combining LightGBM and CatBoost reduces reliance on one algorithm’s inductive bias; a Ridge meta-learner learns how to weight their predictions.
- **Why not Linear Regression as final model?** It is kept only as a **baseline**. It cannot capture brand×year×fuel interactions as well as boosted trees.

### Test performance — selected vs linear baseline
| | Linear Regression | Selected (`{best_name}`) |
|---|---:|---:|
| RMSE (LKR) | {linear_test['rmse_lkr']:,.2f} | {best_test['rmse_lkr']:,.2f} |
| MAE (LKR) | {linear_test['mae_lkr']:,.2f} | {best_test['mae_lkr']:,.2f} |
| R² | {linear_test['r2']:.4f} | {best_test['r2']:.4f} |
| MAPE (%) | {linear_test['mape_pct']:.2f} | {best_test['mape_pct']:.2f} |
| RMSE improvement | — | **{improvement}%** lower RMSE |

## 4. Why each modelling choice?

| Choice | Reason |
|---|---|
| Sri Lankan used-car data | Local market context for brands, districts, and fuel mix. |
| Target = `price_lkr` | Directly useful for buyers/sellers. |
| Train/val/test split | Prevents leaking tuning decisions into final score. |
| One-hot + scaling | Prepares mixed categorical/numeric tabular inputs. |
| Optuna tuning | Systematic search beats manual guesswork for depth, learning rate, regularisation. |
| Ensemble as final model | Combines strong GBDT models for better accuracy and stability. |
| Baseline comparison | Shows the ensemble is justified against simpler models. |

## 5. How to read the figures

1. `01_rmse_comparison.png` — lower bar is better; orange = selected.
2. `02_metrics_heatmap.png` — greener relative score is better; numbers are raw metrics.
3. `03_pred_vs_actual.png` — points near the red diagonal are accurate.
4. `04_residuals.png` — centred near 0 means little systematic bias.
5. `05_baseline_vs_selected.png` — direct baseline gap.
6. `06_brand_distribution.png` / `07_price_distribution.png` — dataset context.

## 6. Limitations of the evaluation
- Metrics reflect **listing-style** prices, not guaranteed sold prices.
- Market shocks (tax/import policy) can shift future prices.
- MAPE is less stable on very cheap cars; RMSE/MAE remain primary.
"""

    out = ROOT / "reports" / "EVALUATION_EXPLAINED.md"
    out.write_text(md, encoding="utf-8")
    print(f"Wrote {out}")
    print(f"Wrote figures in {FIG_DIR}")
    print(test_matrix)


if __name__ == "__main__":
    main()
