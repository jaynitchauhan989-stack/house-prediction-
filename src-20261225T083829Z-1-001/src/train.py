"""Model training, 5-fold cross-validation, held-out evaluation, and artifact persistence."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    CV_FOLDS,
    DATASET_METADATA,
    EVALUATION_RESULTS_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TRAIN_CSV_PATH,
)
from src.data_loader import (
    compute_dataset_summary,
    identify_target_column,
    load_housing_dataset,
)
from src.preprocessing import (
    build_default_feature_record,
    build_preprocessor,
    make_train_test_split,
    split_features_target,
)


def get_model_catalog() -> list[dict[str, Any]]:
    """Return all regression model specifications to compare via cross-validation."""
    return [
        {
            "name": "Dummy Regressor",
            "uses_log_target": False,
            "description": "Baseline predicting the training median price regardless of property features.",
            "estimator_fn": lambda: DummyRegressor(strategy="median"),
        },
        {
            "name": "Linear Regression",
            "uses_log_target": False,
            "description": "Ordinary least squares regression on scaled numeric and one-hot encoded features.",
            "estimator_fn": lambda: LinearRegression(),
        },
        {
            "name": "Ridge Regression",
            "uses_log_target": False,
            "description": "L2-regularized linear model (alpha=15.0) stabilizing correlated housing features.",
            "estimator_fn": lambda: Ridge(alpha=15.0),
        },
        {
            "name": "Decision Tree Regressor",
            "uses_log_target": False,
            "description": "Non-linear tree regressor (max_depth=8, min_samples_leaf=5) capturing threshold rules.",
            "estimator_fn": lambda: DecisionTreeRegressor(
                max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE
            ),
        },
        {
            "name": "Random Forest Regressor",
            "uses_log_target": False,
            "description": "Bagged ensemble of 300 decision trees reducing variance across property types.",
            "estimator_fn": lambda: RandomForestRegressor(
                n_estimators=300,
                max_features=0.6,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        },
        {
            "name": "Gradient Boosting Regressor",
            "uses_log_target": False,
            "description": "Sequential boosted tree ensemble (300 trees, lr=0.05, max_depth=3) minimizing residuals.",
            "estimator_fn": lambda: GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "name": "Gradient Boosting (Log-Target)",
            "uses_log_target": True,
            "description": "Gradient Boosting trained on log1p(SalePrice) with automatic expm1 inverse transform.",
            "estimator_fn": lambda: GradientBoostingRegressor(
                n_estimators=400,
                learning_rate=0.04,
                max_depth=3,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "name": "Extra Trees Regressor",
            "uses_log_target": False,
            "description": "Randomized split tree ensemble (300 trees) offering strong regularization against noise.",
            "estimator_fn": lambda: ExtraTreesRegressor(
                n_estimators=300,
                max_features=0.6,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        },
    ]


def build_model_estimator(
    X_sample: pd.DataFrame,
    regressor: Any,
    uses_log_target: bool = False,
) -> Pipeline | TransformedTargetRegressor:
    """Wrap preprocessing and regressor (optionally with log1p/expm1 target transform)."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_sample, min_frequency=5)),
            ("regressor", regressor),
        ]
    )
    if uses_log_target:
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return pipeline


def _extract_underlying_pipeline(estimator: Pipeline | TransformedTargetRegressor) -> Pipeline:
    """Return the fitted Pipeline whether wrapped in TransformedTargetRegressor or not."""
    if isinstance(estimator, TransformedTargetRegressor):
        return estimator.regressor_
    return estimator


def _aggregate_original_feature_importance(
    pipeline: Pipeline,
    raw_columns: list[str],
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Map encoded model importances or standardized linear magnitudes back to raw features."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(regressor, "feature_importances_"):
        raw_weights = np.asarray(regressor.feature_importances_, dtype=float)
    elif hasattr(regressor, "coef_"):
        raw_weights = np.abs(np.asarray(regressor.coef_, dtype=float).ravel())
    else:
        return []

    total_weight = float(raw_weights.sum())
    if total_weight <= 0:
        return []

    normalized = raw_weights / total_weight
    sorted_raw_cols = sorted(raw_columns, key=len, reverse=True)
    grouped: dict[str, float] = {col: 0.0 for col in raw_columns}

    for encoded_name, weight in zip(feature_names, normalized):
        if encoded_name in grouped:
            grouped[encoded_name] += float(weight)
            continue
        matched = None
        for col in sorted_raw_cols:
            if encoded_name.startswith(f"{col}_"):
                matched = col
                break
        if matched is not None:
            grouped[matched] += float(weight)

    ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    return [
        {"feature": feat, "importance": round(float(val), 6)}
        for feat, val in ranked[:top_n]
        if val > 0
    ]


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute genuine held-out regression metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    return {
        "mae": round(mae, 2),
        "mse": round(mse, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape": round(mape, 2),
    }


def extract_ui_feature_choices(df: pd.DataFrame) -> dict[str, Any]:
    """Extract genuine bounds, medians, and unique category options from the training data."""
    numeric_cols = [
        "BedroomAbvGr",
        "FullBath",
        "HalfBath",
        "GrLivArea",
        "LotArea",
        "TotRmsAbvGrd",
        "TotalBsmtSF",
        "1stFlrSF",
        "2ndFlrSF",
        "YearBuilt",
        "YearRemodAdd",
        "OverallQual",
        "OverallCond",
        "GarageCars",
        "GarageArea",
        "Fireplaces",
        "WoodDeckSF",
        "OpenPorchSF",
        "LotFrontage",
    ]
    numeric_bounds: dict[str, dict[str, float]] = {}
    for col in numeric_cols:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            numeric_bounds[col] = {
                "min": float(series.min()),
                "median": float(series.median()),
                "max": float(series.max()),
            }

    categorical_cols = [
        "Neighborhood",
        "MSZoning",
        "BldgType",
        "HouseStyle",
        "LotConfig",
        "KitchenQual",
        "ExterQual",
        "ExterCond",
        "BsmtQual",
        "HeatingQC",
        "CentralAir",
        "GarageType",
        "GarageFinish",
        "Foundation",
        "PavedDrive",
        "MSSubClass",
    ]
    categorical_options: dict[str, list[str]] = {}
    for col in categorical_cols:
        if col in df.columns:
            vals = df[col].fillna("None").astype(str).value_counts().index.tolist()
            categorical_options[col] = vals

    return {
        "numeric_bounds": numeric_bounds,
        "categorical_options": categorical_options,
    }


def run_training_pipeline(
    data_path: Path | str = TRAIN_CSV_PATH,
    models_dir: Path | str = MODELS_DIR,
) -> dict[str, Any]:
    """Execute end-to-end loading, CV benchmarking, model selection, test evaluation, and saving."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, delimiter = load_housing_dataset(data_path)
    target_col = identify_target_column(df)
    dataset_summary = compute_dataset_summary(df, target_col=target_col, delimiter=delimiter)

    X, y = split_features_target(df, target_col=target_col)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    catalog = get_model_catalog()
    fitted_models: dict[str, Pipeline | TransformedTargetRegressor] = {}
    model_results: dict[str, Any] = {}

    for spec in catalog:
        name = spec["name"]
        uses_log = spec["uses_log_target"]
        estimator = build_model_estimator(
            X_train, spec["estimator_fn"](), uses_log_target=uses_log
        )

        cv_res = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        fold_mae = (-cv_res["test_mae"]).round(2).tolist()
        fold_rmse = (-cv_res["test_rmse"]).round(2).tolist()
        fold_r2 = cv_res["test_r2"].round(4).tolist()

        # Fit strictly on X_train before single held-out evaluation on X_test
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        test_metrics = compute_regression_metrics(y_test.to_numpy(), y_pred)

        fitted_pipeline = _extract_underlying_pipeline(estimator)
        model_importance = _aggregate_original_feature_importance(
            fitted_pipeline, list(X_train.columns), top_n=20
        )

        if name == "Dummy Regressor":
            perm_importance = []
        else:
            perm = permutation_importance(
                estimator,
                X_test,
                y_test,
                n_repeats=8,
                random_state=RANDOM_STATE,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            perm_order = np.argsort(perm.importances_mean)[::-1][:20]
            perm_importance = [
                {
                    "feature": str(X_test.columns[idx]),
                    "importance_mean": round(float(perm.importances_mean[idx]), 2),
                    "importance_std": round(float(perm.importances_std[idx]), 2),
                }
                for idx in perm_order
                if perm.importances_mean[idx] > 0
            ]

        fitted_models[name] = estimator
        model_results[name] = {
            "name": name,
            "uses_log_target": uses_log,
            "description": spec["description"],
            "cv_metrics": {
                "mae_mean": round(float(np.mean(fold_mae)), 2),
                "mae_std": round(float(np.std(fold_mae)), 2),
                "rmse_mean": round(float(np.mean(fold_rmse)), 2),
                "rmse_std": round(float(np.std(fold_rmse)), 2),
                "r2_mean": round(float(np.mean(fold_r2)), 4),
                "r2_std": round(float(np.std(fold_r2)), 4),
                "fold_mae": fold_mae,
                "fold_rmse": fold_rmse,
                "fold_r2": fold_r2,
            },
            "test_metrics": test_metrics,
            "test_actual": [round(float(v), 2) for v in y_test.to_numpy()],
            "test_predictions": [round(float(v), 2) for v in y_pred],
            "test_residuals": [round(float(a - p), 2) for a, p in zip(y_test.to_numpy(), y_pred)],
            "model_feature_importance": model_importance,
            "permutation_importance": perm_importance,
        }

    # Select best model strictly by 5-fold cross-validation RMSE (not test results!)
    best_model_name = min(
        model_results.keys(),
        key=lambda m: model_results[m]["cv_metrics"]["rmse_mean"],
    )
    best_estimator = fitted_models[best_model_name]

    best_model_path = out_dir / BEST_MODEL_PATH.name
    all_models_path = out_dir / ALL_MODELS_PATH.name
    eval_json_path = out_dir / EVALUATION_RESULTS_PATH.name

    joblib.dump(best_estimator, best_model_path)
    joblib.dump(fitted_models, all_models_path)

    evaluation_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_metadata": DATASET_METADATA,
        "dataset_summary": dataset_summary,
        "split_config": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
            "feature_count": int(X_train.shape[1]),
            "feature_names": list(X_train.columns),
        },
        "selection_criterion": "Lowest 5-fold cross-validation RMSE on the training split",
        "best_model_name": best_model_name,
        "default_feature_record": build_default_feature_record(X_train),
        "ui_feature_choices": extract_ui_feature_choices(
            df.assign(MSSubClass=df["MSSubClass"].astype(str))
        ),
        "models": model_results,
    }

    with eval_json_path.open("w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, indent=2)

    return evaluation_payload


if __name__ == "__main__":
    results = run_training_pipeline()
    print(f"Best CV Model: {results['best_model_name']}")
    for name, info in results["models"].items():
        cv_m = info["cv_metrics"]
        te_m = info["test_metrics"]
        print(
            f"  {name:30s} | CV RMSE=${cv_m['rmse_mean']:8,.0f} (R2={cv_m['r2_mean']:.4f}) "
            f"| Test MAE=${te_m['mae']:8,.0f} RMSE=${te_m['rmse']:8,.0f} R2={te_m['r2']:.4f}"
        )
