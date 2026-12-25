"""Dataset loading, delimiter auto-detection, schema auditing, and EDA helpers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_TARGET_COL,
    EXCLUDED_FEATURE_COLUMNS,
    NOMINAL_NUMERIC_AS_CATEGORY,
    TARGET_CANDIDATES,
    TRAIN_CSV_PATH,
)


def detect_csv_delimiter(file_path: Path | str) -> str:
    """Detect whether a CSV file is comma-separated or semicolon-separated."""
    path = Path(file_path)
    with path.open("r", encoding="utf-8", errors="replace") as f:
        sample = "".join([f.readline() for _ in range(10)])

    if not sample.strip():
        return ","

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        if dialect.delimiter in (",", ";"):
            return dialect.delimiter
    except csv.Error:
        pass

    first_line = sample.splitlines()[0]
    return ";" if first_line.count(";") > first_line.count(",") else ","


def load_housing_dataset(file_path: Path | str = TRAIN_CSV_PATH) -> tuple[pd.DataFrame, str]:
    """Load the housing CSV dataset using automatic delimiter detection."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Housing dataset not found at '{path}'. Please place the CSV file in data/."
        )
    delimiter = detect_csv_delimiter(path)
    df = pd.read_csv(path, sep=delimiter)
    if df.empty:
        raise ValueError(f"Housing dataset at '{path}' is empty.")
    return df, delimiter


def identify_target_column(df: pd.DataFrame) -> str:
    """Identify the selling price target column from the actual dataframe columns."""
    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns:
            return candidate
    lowered = {col.lower(): col for col in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    raise ValueError(
        f"No target price column found. Expected one of {TARGET_CANDIDATES}, got {list(df.columns)}."
    )


def clean_raw_dataframe(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL,
    drop_excluded: bool = True,
) -> pd.DataFrame:
    """Standardize nominal categorical codes and optionally remove ID/post-sale columns."""
    cleaned = df.copy()
    for col in NOMINAL_NUMERIC_AS_CATEGORY:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str)

    if drop_excluded:
        cols_to_drop = [c for c in EXCLUDED_FEATURE_COLUMNS if c in cleaned.columns and c != target_col]
        if cols_to_drop:
            cleaned = cleaned.drop(columns=cols_to_drop)
    return cleaned


def detect_price_outliers(df: pd.DataFrame, target_col: str = DEFAULT_TARGET_COL) -> dict[str, Any]:
    """Detect statistical IQR outliers and known large-area low-price anomalies without deleting rows."""
    prices = df[target_col].dropna()
    q1 = float(prices.quantile(0.25))
    q3 = float(prices.quantile(0.75))
    iqr = q3 - q1
    lower_fence = max(0.0, q1 - 1.5 * iqr)
    upper_fence = q3 + 1.5 * iqr

    iqr_high_mask = df[target_col] > upper_fence
    iqr_low_mask = df[target_col] < lower_fence

    suspicious_records = []
    if "GrLivArea" in df.columns:
        anomaly_mask = (df["GrLivArea"] > 4000) & (df[target_col] < 300000)
        for _, row in df[anomaly_mask].iterrows():
            suspicious_records.append(
                {
                    "Id": int(row["Id"]) if "Id" in df.columns else None,
                    "GrLivArea": float(row["GrLivArea"]),
                    "OverallQual": int(row["OverallQual"]) if "OverallQual" in df.columns else None,
                    "SalePrice": float(row[target_col]),
                    "SaleCondition": str(row["SaleCondition"]) if "SaleCondition" in df.columns else None,
                    "Reason": "Very large living area (>4,000 sq ft) with unusually low partial-sale price",
                }
            )

    return {
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "lower_fence": float(lower_fence),
        "upper_fence": float(upper_fence),
        "iqr_high_count": int(iqr_high_mask.sum()),
        "iqr_low_count": int(iqr_low_mask.sum()),
        "max_valid_high_price": float(prices.max()),
        "suspicious_area_price_anomalies": suspicious_records,
    }


def compute_dataset_summary(
    df: pd.DataFrame,
    target_col: str = DEFAULT_TARGET_COL,
    delimiter: str = ",",
) -> dict[str, Any]:
    """Compute comprehensive exploratory statistics from the actual dataset."""
    feature_df = clean_raw_dataframe(df, target_col=target_col, drop_excluded=True)
    if target_col in feature_df.columns:
        feature_only = feature_df.drop(columns=[target_col])
    else:
        feature_only = feature_df

    num_feature_cols = feature_only.select_dtypes(include=[np.number]).columns.tolist()
    cat_feature_cols = [c for c in feature_only.columns if c not in num_feature_cols]

    missing_series = df.isna().sum()
    missing_nonzero = missing_series[missing_series > 0].sort_values(ascending=False)
    missing_table = [
        {
            "column": col,
            "missing_count": int(cnt),
            "missing_pct": round(float(cnt) / len(df) * 100.0, 2),
        }
        for col, cnt in missing_nonzero.items()
    ]

    non_id_cols = [c for c in df.columns if c != "Id"]
    exact_dups = int(df.duplicated().sum())
    feature_dups = int(df[non_id_cols].duplicated().sum())

    prices = df[target_col].dropna()
    numeric_all = df.select_dtypes(include=[np.number])
    target_corrs = (
        numeric_all.corr(numeric_only=True)[target_col]
        .drop(labels=[c for c in [target_col, "Id"] if c in numeric_all.columns])
        .dropna()
        .sort_values(ascending=False)
    )

    invalid_price_count = int((df[target_col] <= 0).sum())
    invalid_area_count = int((df["GrLivArea"] <= 0).sum()) if "GrLivArea" in df.columns else 0

    return {
        "delimiter": delimiter,
        "raw_rows": int(df.shape[0]),
        "raw_columns": int(df.shape[1]),
        "raw_column_names": list(df.columns),
        "target_column": target_col,
        "excluded_columns": [c for c in EXCLUDED_FEATURE_COLUMNS if c in df.columns],
        "modeling_feature_count": int(feature_only.shape[1]),
        "numerical_feature_count": int(len(num_feature_cols)),
        "categorical_feature_count": int(len(cat_feature_cols)),
        "numerical_features": num_feature_cols,
        "categorical_features": cat_feature_cols,
        "exact_duplicates": exact_dups,
        "non_id_duplicates": feature_dups,
        "invalid_price_count": invalid_price_count,
        "invalid_area_count": invalid_area_count,
        "columns_with_missing_count": int(len(missing_table)),
        "total_missing_cells": int(missing_series.sum()),
        "missing_summary": missing_table,
        "price_stats": {
            "count": int(prices.count()),
            "mean": float(prices.mean()),
            "median": float(prices.median()),
            "std": float(prices.std()),
            "min": float(prices.min()),
            "q25": float(prices.quantile(0.25)),
            "q75": float(prices.quantile(0.75)),
            "p95": float(prices.quantile(0.95)),
            "max": float(prices.max()),
            "skewness": float(prices.skew()),
            "log1p_skewness": float(np.log1p(prices).skew()),
        },
        "outliers": detect_price_outliers(df, target_col=target_col),
        "top_positive_correlations": [
            {"feature": feat, "correlation": round(float(val), 4)}
            for feat, val in target_corrs.head(12).items()
        ],
        "top_negative_correlations": [
            {"feature": feat, "correlation": round(float(val), 4)}
            for feat, val in target_corrs.tail(5).items()
        ],
    }
