"""Tests for CSV delimiter detection, target identification, and dataset integrity."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import TRAIN_CSV_PATH
from src.data_loader import (
    clean_raw_dataframe,
    compute_dataset_summary,
    detect_csv_delimiter,
    detect_price_outliers,
    identify_target_column,
    load_housing_dataset,
)


def test_actual_dataset_loads_with_expected_shape():
    df, sep = load_housing_dataset(TRAIN_CSV_PATH)
    assert sep == ","
    assert df.shape == (1460, 81)
    assert "SalePrice" in df.columns
    assert "Id" in df.columns


def test_detect_csv_delimiter_handles_comma_and_semicolon(tmp_path: Path):
    comma_file = tmp_path / "comma.csv"
    comma_file.write_text("Id,LotArea,SalePrice\n1,8450,208500\n", encoding="utf-8")

    semi_file = tmp_path / "semi.csv"
    semi_file.write_text("Id;LotArea;SalePrice\n1;8450;208500\n", encoding="utf-8")

    assert detect_csv_delimiter(comma_file) == ","
    assert detect_csv_delimiter(semi_file) == ";"

    df_semi, sep_semi = load_housing_dataset(semi_file)
    assert sep_semi == ";"
    assert list(df_semi.columns) == ["Id", "LotArea", "SalePrice"]
    assert df_semi["SalePrice"].iloc[0] == 208500


def test_identify_target_column_candidates():
    df1 = pd.DataFrame({"LotArea": [5000], "SalePrice": [150000]})
    df2 = pd.DataFrame({"LotArea": [5000], "selling_price": [150000]})
    df_bad = pd.DataFrame({"LotArea": [5000], "Beds": [3]})

    assert identify_target_column(df1) == "SalePrice"
    assert identify_target_column(df2) == "selling_price"
    with pytest.raises(ValueError):
        identify_target_column(df_bad)


def test_clean_raw_dataframe_excludes_id_and_post_sale_columns():
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    cleaned = clean_raw_dataframe(df, target_col="SalePrice", drop_excluded=True)

    for col in ["Id", "MoSold", "YrSold", "SaleType", "SaleCondition"]:
        assert col not in cleaned.columns
    assert pd.api.types.is_string_dtype(cleaned["MSSubClass"])


def test_outlier_detection_preserves_valid_luxury_sales():
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    outliers = detect_price_outliers(df, "SalePrice")
    assert outliers["max_valid_high_price"] == 755000.0
    assert len(outliers["suspicious_area_price_anomalies"]) == 2
    summary = compute_dataset_summary(df, "SalePrice", ",")
    assert summary["raw_rows"] == 1460
    assert summary["modeling_feature_count"] == 75
