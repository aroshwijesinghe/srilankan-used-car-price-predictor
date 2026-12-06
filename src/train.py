"""
Train baseline + complex ensemble models for Sri Lankan used-car price prediction.

Complex model: VotingRegressor of tuned LightGBM + CatBoost (with optional stacking).
Baseline: Linear Regression (and Decision Tree for extra comparison).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from preprocess import prepare_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)


def metrics(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1, None))) * 100)
    return {
        "rmse_lkr": round(rmse, 2),
        "mae_lkr": round(mae, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def tune_lightgbm(X_train, y_train, X_val, y_val, n_trials: int = 25) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 96),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": 42,
            "verbosity": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, pred)))

    study = optuna.create_study(direction="minimize", study_name="lgbm_price")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    best.update({"random_state": 42, "verbosity": -1})
    return best


def tune_catboost(X_train, y_train, X_val, y_val, n_trials: int = 20) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 300, 900),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "loss_function": "RMSE",
            "random_seed": 42,
            "verbose": False,
        }
        model = CatBoostRegressor(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)
        pred = model.predict(X_val)
        return float(np.sqrt(mean_squared_error(y_val, pred)))

    study = optuna.create_study(direction="minimize", study_name="catboost_price")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = study.best_params
    best.update({"loss_function": "RMSE", "random_seed": 42, "verbose": False})
    return best


def evaluate_all(models: dict, X, y) -> dict:
    return {name: metrics(y, model.predict(X)) for name, model in models.items()}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("Preparing data splits...")
    data = prepare_splits(
        root / "data" / "raw" / "sri_lanka_used_car_listings.csv",
        root / "data" / "processed",
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print("Training baselines...")
    linear = LinearRegression()
    linear.fit(X_train, y_train)

    tree = DecisionTreeRegressor(max_depth=8, random_state=42)
    tree.fit(X_train, y_train)

    print("Tuning LightGBM (Optuna)...")
    lgbm_params = tune_lightgbm(X_train, y_train, X_val, y_val, n_trials=25)
    lgbm = lgb.LGBMRegressor(**lgbm_params)
    lgbm.fit(X_train, y_train)

    print("Tuning CatBoost (Optuna)...")
    cat_params = tune_catboost(X_train, y_train, X_val, y_val, n_trials=20)
    cat = CatBoostRegressor(**cat_params)
    cat.fit(X_train, y_train, eval_set=(X_val, y_val), verbose=False)

    print("Building voting + stacking ensembles...")
    voting = VotingRegressor(
        estimators=[("lgbm", lgbm), ("catboost", cat)],
        weights=[0.45, 0.55],
    )
    voting.fit(X_train, y_train)

    stacking = StackingRegressor(
        estimators=[("lgbm", lgbm), ("catboost", cat)],
        final_estimator=Ridge(alpha=1.0),
        passthrough=False,
        n_jobs=-1,
    )
    stacking.fit(X_train, y_train)

    model_bundle = {
        "linear_regression": linear,
        "decision_tree": tree,
        "lightgbm": lgbm,
        "catboost": cat,
        "voting_ensemble": voting,
        "stacking_ensemble": stacking,
    }

    val_scores = evaluate_all(model_bundle, X_val, y_val)
    test_scores = evaluate_all(model_bundle, X_test, y_test)

    # Choose best complex model by validation RMSE
    complex_names = ["lightgbm", "catboost", "voting_ensemble", "stacking_ensemble"]
    best_name = min(complex_names, key=lambda n: val_scores[n]["rmse_lkr"])
    best_model = model_bundle[best_name]

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "preprocessor": data["preprocessor"],
        "all_models": {k: model_bundle[k] for k in complex_names + ["linear_regression", "decision_tree"]},
    }
    joblib.dump(artifact, models_dir / "price_model.joblib")
    joblib.dump(best_model, models_dir / "best_model.joblib")
    joblib.dump(data["preprocessor"], models_dir / "preprocessor.joblib")

    results = {
        "n_rows_cleaned": data["n_rows"],
        "best_model": best_name,
        "lightgbm_best_params": lgbm_params,
        "catboost_best_params": cat_params,
        "validation_metrics": val_scores,
        "test_metrics": test_scores,
        "baseline_comparison": {
            "linear_regression_test": test_scores["linear_regression"],
            "decision_tree_test": test_scores["decision_tree"],
            "best_complex_test": test_scores[best_name],
            "rmse_improvement_vs_linear_pct": round(
                (
                    1
                    - test_scores[best_name]["rmse_lkr"]
                    / test_scores["linear_regression"]["rmse_lkr"]
                )
                * 100,
                2,
            ),
        },
    }
    with open(reports_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Validation RMSE (LKR) ===")
    for name, score in val_scores.items():
        mark = " <-- selected" if name == best_name else ""
        print(f"{name:20s} RMSE={score['rmse_lkr']:,.0f}  R2={score['r2']:.4f}{mark}")

    print("\n=== Test metrics (selected) ===")
    print(json.dumps(test_scores[best_name], indent=2))
    print(f"\nSaved model artifact -> {models_dir / 'price_model.joblib'}")
    print(f"Saved metrics -> {reports_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
