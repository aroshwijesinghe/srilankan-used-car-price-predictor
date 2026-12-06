"""Sync evaluation CSVs from reports/metrics.json (source of truth for the app)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    with open(REPORTS / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)

    rows = []
    for split_key, split_name in [("validation_metrics", "validation"), ("test_metrics", "test")]:
        for model, vals in metrics[split_key].items():
            rows.append(
                {
                    "Model": model,
                    "Split": split_name,
                    "RMSE (LKR)": round(vals["rmse_lkr"], 2),
                    "MAE (LKR)": round(vals["mae_lkr"], 2),
                    "R2": round(vals["r2"], 4),
                    "MAPE (%)": round(vals["mape_pct"], 2),
                }
            )

    full = pd.DataFrame(rows)
    full = full[["Model", "Split", "RMSE (LKR)", "MAE (LKR)", "R2", "MAPE (%)"]]
    full.to_csv(REPORTS / "evaluation_matrix.csv", index=False)

    test = full[full["Split"] == "test"].drop(columns=["Split"]).reset_index(drop=True)
    test.to_csv(REPORTS / "evaluation_matrix_test.csv", index=False)

    best = metrics["best_model"]
    linear = metrics["baseline_comparison"]["linear_regression_test"]
    selected = metrics["baseline_comparison"]["best_complex_test"]
    baseline = pd.DataFrame(
        [
            {
                "Metric": "RMSE (LKR)",
                "Linear Regression": linear["rmse_lkr"],
                "Selected Model": selected["rmse_lkr"],
            },
            {
                "Metric": "MAE (LKR)",
                "Linear Regression": linear["mae_lkr"],
                "Selected Model": selected["mae_lkr"],
            },
            {
                "Metric": "MAPE (%)",
                "Linear Regression": linear["mape_pct"],
                "Selected Model": selected["mape_pct"],
            },
            {
                "Metric": "R2",
                "Linear Regression": linear["r2"],
                "Selected Model": selected["r2"],
            },
        ]
    )
    baseline.to_csv(REPORTS / "baseline_vs_selected.csv", index=False)

    print(f"Synced evaluation CSVs for selected model: {best}")
    print(f"Test RMSE improvement vs linear: {metrics['baseline_comparison']['rmse_improvement_vs_linear_pct']}%")


if __name__ == "__main__":
    main()
