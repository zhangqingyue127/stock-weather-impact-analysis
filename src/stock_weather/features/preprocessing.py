from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


DEFAULT_EXCLUDE_COLUMNS = {
    "stock_code",
    "stock_name",
    "industry",
    "date",
    "daily_return",
    "is_up",
    "label",
    "is_vol_high",
    "daily_volatility",
    "30d_avg_volatility",
}


def build_binary_label(df: pd.DataFrame, return_col: str = "daily_return", label_col: str = "is_up") -> pd.DataFrame:
    output = df.copy()
    if return_col not in output.columns:
        raise KeyError(f"Missing required return column: {return_col}")
    output[label_col] = (output[return_col] > 0).astype(int)
    return output


def drop_invalid_columns(df: pd.DataFrame, protected_cols: Iterable[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    protected = set(protected_cols or [])
    valid_columns: list[str] = []
    dropped_columns: list[str] = []

    for column in df.columns:
        if column in protected:
            valid_columns.append(column)
            continue
        if df[column].isna().all():
            dropped_columns.append(column)
            continue
        if df[column].nunique(dropna=False) <= 1:
            dropped_columns.append(column)
            continue
        valid_columns.append(column)

    return df[valid_columns].copy(), dropped_columns


def replace_infinite_values(df: pd.DataFrame, numeric_cols: list[str] | None = None) -> pd.DataFrame:
    output = df.copy()
    numeric_columns = numeric_cols or output.select_dtypes(include=[np.number]).columns.tolist()
    for column in numeric_columns:
        if np.isinf(output[column]).any():
            median = output[column].replace([np.inf, -np.inf], np.nan).median()
            output[column] = output[column].replace([np.inf, -np.inf], median)
    return output


def impute_missing_values(
    df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    strategy: str = "median",
) -> pd.DataFrame:
    output = df.copy()
    numeric_columns = numeric_cols or output.select_dtypes(include=[np.number]).columns.tolist()
    columns_with_na = [column for column in numeric_columns if output[column].isna().any()]
    if not columns_with_na:
        return output

    imputer = SimpleImputer(strategy=strategy)
    output[columns_with_na] = imputer.fit_transform(output[columns_with_na])
    return output


def filter_numeric_features(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    return [column for column in feature_cols if pd.api.types.is_numeric_dtype(df[column])]


def infer_feature_columns(
    df: pd.DataFrame,
    exclude_cols: Iterable[str] | None = None,
    exclude_prefixes: Iterable[str] | None = None,
) -> list[str]:
    exclude = set(exclude_cols or DEFAULT_EXCLUDE_COLUMNS)
    prefixes = tuple(exclude_prefixes or [])
    columns = [column for column in df.columns if column not in exclude]
    if prefixes:
        columns = [column for column in columns if not column.startswith(prefixes)]
    return filter_numeric_features(df, columns)


def get_common_columns(frames: list[pd.DataFrame]) -> list[str]:
    if not frames:
        return []
    common = set(frames[0].columns)
    for frame in frames[1:]:
        common &= set(frame.columns)
    return sorted(common)
