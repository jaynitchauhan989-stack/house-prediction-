"""Scikit-learn preprocessing pipeline and leakage-safe train/test splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ABSENCE_CATEGORICAL_COLUMNS,
    DEFAULT_TARGET_COL,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.data_loader import clean_raw_dataframe


def split_features_target(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return cleaned feature matrix X and target vector y without IDs or post-sale columns."""
    cleaned = clean_raw_dataframe(df, target_col=target_col, drop_excluded=True)
    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' missing from dataframe.")
    X = cleaned.drop(columns=[target_col])
    y = cleaned[target_col].astype(float)
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset reproducibly before fitting any preprocessing transformers."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def classify_feature_columns(X: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Partition features into numeric, structural-absence categorical, and standard categorical lists."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    absence_cols = [c for c in ABSENCE_CATEGORICAL_COLUMNS if c in cat_cols]
    standard_cat_cols = [c for c in cat_cols if c not in absence_cols]
    return num_cols, absence_cols, standard_cat_cols


def build_preprocessor(
    X_sample: pd.DataFrame,
    min_frequency: int | None = 5,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer for numerical and categorical housing features."""
    num_cols, absence_cols, standard_cat_cols = classify_feature_columns(X_sample)

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    absence_cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )
    standard_cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_frequency,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers = []
    if num_cols:
        transformers.append(("num", num_pipeline, num_cols))
    if absence_cols:
        transformers.append(("absence_cat", absence_cat_pipeline, absence_cols))
    if standard_cat_cols:
        transformers.append(("standard_cat", standard_cat_pipeline, standard_cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_default_feature_record(X_train: pd.DataFrame) -> dict[str, object]:
    """Compute representative training medians/modes for populating unspecified input fields."""
    num_cols, absence_cols, standard_cat_cols = classify_feature_columns(X_train)
    defaults: dict[str, object] = {}

    for col in num_cols:
        med = X_train[col].median()
        if pd.isna(med):
            defaults[col] = 0.0
        elif pd.api.types.is_integer_dtype(X_train[col]):
            defaults[col] = int(round(float(med)))
        else:
            defaults[col] = round(float(med), 2)

    for col in absence_cols:
        defaults[col] = "None"

    for col in standard_cat_cols:
        mode_vals = X_train[col].dropna().mode()
        defaults[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else "Missing"

    return defaults
