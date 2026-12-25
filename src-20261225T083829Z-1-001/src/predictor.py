"""Prediction inference, input validation, interpretation, and similar-property lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ALL_MODELS_PATH,
    BEST_MODEL_PATH,
    CURRENCY_SYMBOL,
    EVALUATION_RESULTS_PATH,
    FEATURE_EXPLANATIONS,
    NOMINAL_NUMERIC_AS_CATEGORY,
)


def load_evaluation_results(path: Path | str = EVALUATION_RESULTS_PATH) -> dict[str, Any]:
    """Load saved training/evaluation JSON metadata."""
    eval_path = Path(path)
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Evaluation results not found at '{eval_path}'. Run `python -m src.train` first."
        )
    with eval_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_best_model(path: Path | str = BEST_MODEL_PATH) -> Any:
    """Load the persisted Joblib best-performing ML pipeline."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def load_all_models(path: Path | str = ALL_MODELS_PATH) -> dict[str, Any]:
    """Load the dictionary of all persisted Joblib regression pipelines."""
    models_path = Path(path)
    if not models_path.exists():
        raise FileNotFoundError(
            f"Trained model collection not found at '{models_path}'. Run `python -m src.train` first."
        )
    return joblib.load(models_path)


def validate_property_inputs(user_inputs: dict[str, Any]) -> list[str]:
    """Validate user-entered property characteristics and return human-readable error messages."""
    errors: list[str] = []

    gr_liv_area = user_inputs.get("GrLivArea", 0)
    lot_area = user_inputs.get("LotArea", 0)
    bedrooms = user_inputs.get("BedroomAbvGr", 0)
    full_bath = user_inputs.get("FullBath", 0)
    half_bath = user_inputs.get("HalfBath", 0)
    year_built = user_inputs.get("YearBuilt", 1970)
    year_remod = user_inputs.get("YearRemodAdd", year_built)
    overall_qual = user_inputs.get("OverallQual", 5)
    overall_cond = user_inputs.get("OverallCond", 5)
    garage_cars = user_inputs.get("GarageCars", 0)
    garage_area = user_inputs.get("GarageArea", 0)
    total_bsmt = user_inputs.get("TotalBsmtSF", 0)
    tot_rms = user_inputs.get("TotRmsAbvGrd", 1)

    if gr_liv_area is None or float(gr_liv_area) < 200:
        errors.append("Living area (GrLivArea) must be at least 200 sq ft.")
    if lot_area is None or float(lot_area) < 500:
        errors.append("Lot area (LotArea) must be at least 500 sq ft.")
    if int(bedrooms) < 0 or int(bedrooms) > 12:
        errors.append("Bedrooms above grade must be between 0 and 12.")
    if int(full_bath) < 0 or int(half_bath) < 0:
        errors.append("Bathroom counts cannot be negative.")
    if int(year_built) < 1850 or int(year_built) > 2026:
        errors.append("Year built must be between 1850 and 2026.")
    if int(year_remod) < int(year_built):
        errors.append("Remodel year cannot be earlier than the construction year.")
    if not (1 <= int(overall_qual) <= 10):
        errors.append("Overall quality rating must be between 1 and 10.")
    if not (1 <= int(overall_cond) <= 10):
        errors.append("Overall condition rating must be between 1 and 10.")
    if int(garage_cars) < 0 or float(garage_area) < 0:
        errors.append("Garage capacity and area cannot be negative.")
    if int(garage_cars) > 0 and float(garage_area) == 0:
        errors.append("Garage area must be greater than 0 sq ft when garage capacity > 0 cars.")
    if float(total_bsmt) < 0:
        errors.append("Basement area cannot be negative.")
    if int(tot_rms) < int(bedrooms):
        errors.append("Total rooms above grade cannot be fewer than bedrooms above grade.")

    return errors


def build_feature_dataframe(
    user_inputs: dict[str, Any],
    default_record: dict[str, Any],
    feature_names: list[str],
) -> pd.DataFrame:
    """Assemble a complete ordered single-row DataFrame matching training columns."""
    merged = dict(default_record)
    merged.update(user_inputs)

    # Maintain internal geometric consistency when user edits high-level living area or garage fields
    if "GrLivArea" in user_inputs and "1stFlrSF" not in user_inputs and "2ndFlrSF" not in user_inputs:
        gr_area = float(user_inputs["GrLivArea"])
        house_style = str(merged.get("HouseStyle", "1Story"))
        if house_style in {"2Story", "2.5Fin", "2.5Unf", "1.5Fin", "1.5Unf"}:
            merged["1stFlrSF"] = round(gr_area * 0.55, 1)
            merged["2ndFlrSF"] = round(gr_area * 0.45, 1)
        else:
            merged["1stFlrSF"] = round(gr_area, 1)
            merged["2ndFlrSF"] = 0.0

    if "YearBuilt" in user_inputs and "GarageYrBlt" not in user_inputs:
        if int(merged.get("GarageCars", 0)) > 0:
            merged["GarageYrBlt"] = int(user_inputs["YearBuilt"])

    if int(merged.get("GarageCars", 0)) == 0:
        merged["GarageArea"] = 0.0
        merged["GarageType"] = "None"
        merged["GarageFinish"] = "None"
        merged["GarageQual"] = "None"
        merged["GarageCond"] = "None"

    if float(merged.get("TotalBsmtSF", 0)) == 0:
        merged["BsmtQual"] = "None"
        merged["BsmtCond"] = "None"
        merged["BsmtExposure"] = "None"
        merged["BsmtFinType1"] = "None"
        merged["BsmtFinType2"] = "None"
        merged["BsmtFinSF1"] = 0.0
        merged["BsmtFinSF2"] = 0.0
        merged["BsmtUnfSF"] = 0.0
    elif "TotalBsmtSF" in user_inputs and "BsmtUnfSF" not in user_inputs:
        total_bsmt = float(user_inputs["TotalBsmtSF"])
        fin1 = min(float(merged.get("BsmtFinSF1", 0.0)), total_bsmt)
        fin2 = min(float(merged.get("BsmtFinSF2", 0.0)), max(0.0, total_bsmt - fin1))
        merged["BsmtFinSF1"] = fin1
        merged["BsmtFinSF2"] = fin2
        merged["BsmtUnfSF"] = max(0.0, total_bsmt - fin1 - fin2)

    row = {col: merged.get(col, np.nan) for col in feature_names}
    df_row = pd.DataFrame([row], columns=feature_names)
    for col in NOMINAL_NUMERIC_AS_CATEGORY:
        if col in df_row.columns:
            df_row[col] = df_row[col].astype(str)
    return df_row


def predict_property_price(
    user_inputs: dict[str, Any],
    model: Any,
    eval_results: dict[str, Any],
    model_name: str | None = None,
) -> dict[str, Any]:
    """Validate inputs, predict SalePrice with the trained pipeline, and build interpretation."""
    errors = validate_property_inputs(user_inputs)
    if errors:
        raise ValueError(" | ".join(errors))

    split_cfg = eval_results["split_config"]
    default_record = eval_results["default_feature_record"]
    feature_names = split_cfg["feature_names"]
    selected_name = model_name or eval_results["best_model_name"]
    selected_test_metrics = eval_results["models"][selected_name]["test_metrics"]
    price_stats = eval_results["dataset_summary"]["price_stats"]

    input_df = build_feature_dataframe(user_inputs, default_record, feature_names)
    raw_pred = float(model.predict(input_df)[0])
    predicted_price = max(0.0, raw_pred)

    median_price = float(price_stats["median"])
    mean_price = float(price_stats["mean"])
    q25 = float(price_stats["q25"])
    q75 = float(price_stats["q75"])
    mae = float(selected_test_metrics["mae"])

    diff_vs_median_pct = ((predicted_price - median_price) / median_price) * 100.0
    diff_vs_mean_pct = ((predicted_price - mean_price) / mean_price) * 100.0

    if predicted_price < q25:
        tier = "Entry / Budget Segment (Below 25th Percentile)"
    elif predicted_price < median_price:
        tier = "Lower-Mid Market Segment (25th–50th Percentile)"
    elif predicted_price < q75:
        tier = "Upper-Mid Market Segment (50th–75th Percentile)"
    else:
        tier = "Premium / Luxury Segment (Top 25% of Historical Sales)"

    lower_band = max(0.0, predicted_price - mae)
    upper_band = predicted_price + mae

    # Generate factual comparisons against dataset medians
    bounds = eval_results["ui_feature_choices"]["numeric_bounds"]
    drivers: list[str] = []
    qual = int(input_df["OverallQual"].iloc[0])
    qual_med = int(bounds["OverallQual"]["median"])
    if qual > qual_med:
        drivers.append(f"Above-typical build quality ({qual}/10 vs dataset median {qual_med}/10).")
    elif qual < qual_med:
        drivers.append(f"Below-typical build quality ({qual}/10 vs dataset median {qual_med}/10).")
    else:
        drivers.append(f"Typical build quality ({qual}/10, matching the dataset median).")

    area = float(input_df["GrLivArea"].iloc[0])
    area_med = float(bounds["GrLivArea"]["median"])
    if area > area_med * 1.15:
        drivers.append(f"Spacious living area ({area:,.0f} sq ft vs median {area_med:,.0f} sq ft).")
    elif area < area_med * 0.85:
        drivers.append(f"Compact living area ({area:,.0f} sq ft vs median {area_med:,.0f} sq ft).")
    else:
        drivers.append(f"Mid-range living area ({area:,.0f} sq ft vs median {area_med:,.0f} sq ft).")

    garage_cars = int(input_df["GarageCars"].iloc[0])
    if garage_cars >= 3:
        drivers.append(f"Large {garage_cars}-car garage adds substantial capacity premium.")
    elif garage_cars == 0:
        drivers.append("No garage specified, which lowers estimated value relative to 2-car homes.")

    yr_built = int(input_df["YearBuilt"].iloc[0])
    yr_med = int(bounds["YearBuilt"]["median"])
    if yr_built >= 2000:
        drivers.append(f"Modern construction ({yr_built} vs median {yr_med}).")
    elif yr_built < 1955:
        drivers.append(f"Older construction ({yr_built} vs median {yr_med}).")

    interpretation = (
        f"Estimated at {CURRENCY_SYMBOL}{predicted_price:,.0f} ({tier}), which is "
        f"{abs(diff_vs_median_pct):.1f}% {'above' if diff_vs_median_pct >= 0 else 'below'} the historical median "
        f"({CURRENCY_SYMBOL}{median_price:,.0f}). Accounting for the held-out model MAE of "
        f"±{CURRENCY_SYMBOL}{mae:,.0f}, comparable historical estimates typically fall around "
        f"{CURRENCY_SYMBOL}{lower_band:,.0f}–{CURRENCY_SYMBOL}{upper_band:,.0f}."
    )

    return {
        "predicted_price": round(predicted_price, 2),
        "model_used": selected_name,
        "model_mae": mae,
        "model_rmse": float(selected_test_metrics["rmse"]),
        "model_r2": float(selected_test_metrics["r2"]),
        "typical_error_low": round(lower_band, 2),
        "typical_error_high": round(upper_band, 2),
        "market_tier": tier,
        "diff_vs_median_pct": round(diff_vs_median_pct, 1),
        "diff_vs_mean_pct": round(diff_vs_mean_pct, 1),
        "interpretation": interpretation,
        "key_drivers": drivers,
        "feature_explanations": FEATURE_EXPLANATIONS,
        "submitted_summary": {k: user_inputs[k] for k in user_inputs},
    }


def find_similar_historical_properties(
    df: pd.DataFrame,
    user_inputs: dict[str, Any],
    area_tolerance: float = 0.15,
    min_matches: int = 5,
) -> pd.DataFrame:
    """Find historical records of similar living area (and matching bedrooms when sufficient)."""
    area = float(user_inputs.get("GrLivArea", df["GrLivArea"].median()))
    low_area = area * (1.0 - area_tolerance)
    high_area = area * (1.0 + area_tolerance)

    area_matches = df[(df["GrLivArea"] >= low_area) & (df["GrLivArea"] <= high_area)].copy()
    if "BedroomAbvGr" in user_inputs and "BedroomAbvGr" in area_matches.columns:
        bed = int(user_inputs["BedroomAbvGr"])
        bed_matches = area_matches[area_matches["BedroomAbvGr"] == bed]
        if len(bed_matches) >= min_matches:
            return bed_matches

    if len(area_matches) >= min_matches:
        return area_matches

    # Widen tolerance gracefully to ±30% if still fewer than min_matches
    wider = df[(df["GrLivArea"] >= area * 0.70) & (df["GrLivArea"] <= area * 1.30)].copy()
    return wider


def generate_optional_test_predictions(
    test_csv_path: Path | str,
    model: Any,
    output_csv_path: Path | str,
) -> pd.DataFrame:
    """Optionally predict SalePrice for a Kaggle competition test.csv if supplied by the user."""
    from src.data_loader import clean_raw_dataframe, load_housing_dataset

    test_df, _ = load_housing_dataset(test_csv_path)
    ids = test_df["Id"] if "Id" in test_df.columns else pd.Series(range(1, len(test_df) + 1))
    features = clean_raw_dataframe(test_df, drop_excluded=True)
    preds = np.clip(model.predict(features), 0.0, None)
    submission = pd.DataFrame({"Id": ids, "SalePrice": preds})
    out_path = Path(output_csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_path, index=False)
    return submission

