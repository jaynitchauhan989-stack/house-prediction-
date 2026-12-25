"""Tests for leakage-free preprocessing and train/test splitting."""

import numpy as np
import pandas as pd

from src.config import TRAIN_CSV_PATH
from src.data_loader import load_housing_dataset
from src.preprocessing import (
    build_default_feature_record,
    build_preprocessor,
    make_train_test_split,
    split_features_target,
)


def test_split_and_preprocessor_no_leakage_and_handles_missing_and_unseen():
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    X, y = split_features_target(df, target_col="SalePrice")

    assert "SalePrice" not in X.columns
    assert "Id" not in X.columns
    assert len(X) == len(y) == 1460

    X_train, X_test, y_train, y_test = make_train_test_split(X, y, test_size=0.2, random_state=42)
    assert len(X_train) == 1168
    assert len(X_test) == 292

    pre = build_preprocessor(X_train, min_frequency=5)
    Xt_train = pre.fit_transform(X_train)
    Xt_test = pre.transform(X_test)

    assert not np.isnan(Xt_train).any()
    assert not np.isnan(Xt_test).any()
    assert Xt_train.shape[1] == Xt_test.shape[1]

    # Unseen category + missing numeric values should transform cleanly without raising
    unseen_row = X_test.iloc[[0]].copy()
    unseen_row["Neighborhood"] = "UNSEEN_DISTRICT"
    unseen_row["LotFrontage"] = np.nan
    unseen_row["PoolQC"] = np.nan
    Xt_unseen = pre.transform(unseen_row)
    assert Xt_unseen.shape == (1, Xt_train.shape[1])
    assert not np.isnan(Xt_unseen).any()


def test_default_feature_record_covers_all_modeling_columns():
    df, _ = load_housing_dataset(TRAIN_CSV_PATH)
    X, _ = split_features_target(df, target_col="SalePrice")
    defaults = build_default_feature_record(X)
    assert set(defaults.keys()) == set(X.columns)
    assert defaults["PoolQC"] == "None"
