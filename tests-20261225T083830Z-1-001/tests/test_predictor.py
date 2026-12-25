"""Tests for prediction validation, inference consistency, and similar-property lookup."""

import pytest

from src.config import BEST_MODEL_PATH, EVALUATION_RESULTS_PATH, TRAIN_CSV_PATH
from src.data_loader import load_housing_dataset
from src.predictor import (
    build_feature_dataframe,
    find_similar_historical_properties,
    generate_optional_test_predictions,
    load_all_models,
    load_best_model,
    load_evaluation_results,
    predict_property_price,
    validate_property_inputs,
)


def _sample_valid_inputs():
    return {
        "BedroomAbvGr": 3,
        "FullBath": 2,
        "HalfBath": 1,
        "GrLivArea": 1850.0,
        "LotArea": 9600.0,
        "HouseStyle": "2Story",
        "TotRmsAbvGrd": 7,
        "TotalBsmtSF": 900.0,
        "Neighborhood": "CollgCr",
        "MSZoning": "RL",
        "BldgType": "1Fam",
        "LotConfig": "Inside",
        "YearBuilt": 2004,
        "YearRemodAdd": 2005,
        "OverallQual": 7,
        "OverallCond": 5,
        "GarageCars": 2,
        "GarageArea": 520.0,
        "GarageType": "Attchd",
        "KitchenQual": "Gd",
        "ExterQual": "Gd",
        "CentralAir": "Y",
        "Fireplaces": 1,
        "BsmtQual": "Gd",
    }


def test_validate_property_inputs_catches_invalid_values():
    bad = _sample_valid_inputs()
    bad["YearRemodAdd"] = 1990  # earlier than YearBuilt 2004
    bad["GarageArea"] = 0.0  # GarageCars == 2
    bad["GrLivArea"] = 50.0  # below minimum 200

    errs = validate_property_inputs(bad)
    assert len(errs) == 3

    with pytest.raises(ValueError):
        predict_property_price(bad, load_best_model(BEST_MODEL_PATH), load_evaluation_results(EVALUATION_RESULTS_PATH))


def test_predict_property_price_is_positive_and_monotonic_with_quality():
    model = load_best_model(BEST_MODEL_PATH)
    all_models = load_all_models()
    eval_data = load_evaluation_results(EVALUATION_RESULTS_PATH)

    low_house = _sample_valid_inputs()
    low_house["OverallQual"] = 4
    low_house["GrLivArea"] = 1100.0
    low_house["Neighborhood"] = "OldTown"

    high_house = _sample_valid_inputs()
    high_house["OverallQual"] = 9
    high_house["GrLivArea"] = 2600.0
    high_house["Neighborhood"] = "NridgHt"

    res_low = predict_property_price(low_house, model, eval_data)
    res_high = predict_property_price(high_house, model, eval_data)
    res_ridge = predict_property_price(
        high_house, all_models["Ridge Regression"], eval_data, model_name="Ridge Regression"
    )

    assert res_low["predicted_price"] > 30000
    assert res_high["predicted_price"] > res_low["predicted_price"]
    assert res_high["model_used"] == eval_data["best_model_name"]
    assert res_ridge["model_used"] == "Ridge Regression"
    assert res_ridge["model_mae"] == eval_data["models"]["Ridge Regression"]["test_metrics"]["mae"]
    assert res_high["typical_error_low"] < res_high["predicted_price"] < res_high["typical_error_high"]


def test_build_feature_dataframe_handles_zero_garage_and_zero_basement():
    eval_data = load_evaluation_results(EVALUATION_RESULTS_PATH)
    inputs = _sample_valid_inputs()
    inputs["GarageCars"] = 0
    inputs["GarageArea"] = 250.0
    inputs["TotalBsmtSF"] = 0.0

    row_df = build_feature_dataframe(
        inputs,
        eval_data["default_feature_record"],
        eval_data["split_config"]["feature_names"],
    )
    assert row_df["GarageArea"].iloc[0] == 0.0
    assert row_df["GarageType"].iloc[0] == "None"
    assert row_df["BsmtQual"].iloc[0] == "None"
    assert row_df["BsmtUnfSF"].iloc[0] == 0.0


def test_find_similar_historical_properties_returns_real_matches():
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    matches = find_similar_historical_properties(df, _sample_valid_inputs())
    assert len(matches) >= 5
    assert (matches["SalePrice"] > 0).all()


def test_optional_test_predictions_helper_preserves_ids(tmp_path):
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    sample_test = df.drop(columns=["SalePrice"]).head(5).copy()
    in_csv = tmp_path / "sample_test.csv"
    out_csv = tmp_path / "preds.csv"
    sample_test.to_csv(in_csv, index=False)

    sub = generate_optional_test_predictions(
        in_csv, load_best_model(BEST_MODEL_PATH), out_csv
    )
    assert out_csv.exists()
    assert list(sub.columns) == ["Id", "SalePrice"]
    assert len(sub) == 5
    assert (sub["SalePrice"] > 0).all()

