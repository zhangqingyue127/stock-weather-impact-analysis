from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stock_weather.features.preprocessing import (
    build_binary_label,
    drop_invalid_columns,
    impute_missing_values,
    replace_infinite_values,
)
from stock_weather.data.splitting import export_rolling_splits, rolling_index_split
from stock_weather.utils.io import ensure_dir, read_csv_flexible, save_dataframe


DATE_CANDIDATES = ["date", "trade_date", "trading_date", "日期", "交易日期"]
TEMP_CANDIDATES = ["tmax", "temp_max", "最高温", "日最高温", "temperature_max"]
RAIN_CANDIDATES = ["rain_mm", "precip", "prcp", "降水量", "日降水量"]
WIND_CANDIDATES = ["wind_speed", "wind_mean", "平均风速", "日均风速"]
CLOSE_PRICE_CANDIDATES = ["close_price", "close", "收盘价"]


def pick_first(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def standardize_date_column(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    date_col = pick_first(output, DATE_CANDIDATES)
    if date_col is None:
        raise KeyError("No date column was found in the input data.")
    if date_col != "date":
        output = output.rename(columns={date_col: "date"})
    output["date"] = pd.to_datetime(output["date"], errors="coerce")
    return output


def merge_stock_and_weather(stock_df: pd.DataFrame, weather_df: pd.DataFrame) -> pd.DataFrame:
    stock = standardize_date_column(stock_df)
    weather = standardize_date_column(weather_df)
    merged = pd.merge(stock, weather, on="date", how="left", suffixes=("", "_weather"))
    return merged.sort_values("date").reset_index(drop=True)


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    close_col = pick_first(output, CLOSE_PRICE_CANDIDATES)
    if close_col is None:
        raise KeyError("A closing price column is required to compute return-based features.")

    if close_col != "close_price":
        output = output.rename(columns={close_col: "close_price"})

    if "stock_code" in output.columns:
        grouped_close = output.groupby("stock_code")["close_price"]
    else:
        grouped_close = output["close_price"]

    output["daily_return"] = grouped_close.pct_change() if hasattr(grouped_close, "pct_change") else output["close_price"].pct_change()
    output["intra_day_vol"] = output["daily_return"].abs()
    output["5d_return_std"] = (
        output.groupby("stock_code")["daily_return"].rolling(window=5, min_periods=1).std().reset_index(level=0, drop=True)
        if "stock_code" in output.columns else output["daily_return"].rolling(window=5, min_periods=1).std()
    )
    output["ma5"] = (
        output.groupby("stock_code")["close_price"].rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
        if "stock_code" in output.columns else output["close_price"].rolling(window=5, min_periods=1).mean()
    )
    output["ma5_trend"] = (output["close_price"] - output["ma5"]) / output["ma5"].replace(0, np.nan)
    output["price_momentum"] = (
        output.groupby("stock_code")["close_price"].pct_change(periods=5)
        if "stock_code" in output.columns else output["close_price"].pct_change(periods=5)
    )
    output["daily_volatility"] = output["daily_return"].abs()
    output["30d_avg_volatility"] = (
        output.groupby("stock_code")["daily_volatility"].rolling(window=30, min_periods=10).mean().reset_index(level=0, drop=True)
        if "stock_code" in output.columns else output["daily_volatility"].rolling(window=30, min_periods=10).mean()
    )
    output["is_vol_high"] = (output["daily_volatility"] > output["30d_avg_volatility"]).astype(int)
    return output


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    temp_col = pick_first(output, TEMP_CANDIDATES)
    rain_col = pick_first(output, RAIN_CANDIDATES)
    wind_col = pick_first(output, WIND_CANDIDATES)

    if temp_col:
        if temp_col != "tmax":
            output = output.rename(columns={temp_col: "tmax"})
        output["temp_deviation"] = output["tmax"] - output["tmax"].median()
        output["extreme_high_temp"] = (output["tmax"] >= output["tmax"].quantile(0.9)).astype(int)
    if rain_col:
        if rain_col != "rain_mm":
            output = output.rename(columns={rain_col: "rain_mm"})
        output["rain_intensity_index"] = output["rain_mm"].fillna(0)
        output["extreme_rain"] = (output["rain_mm"] >= output["rain_mm"].quantile(0.9)).astype(int)
        output["continuous_rain_days"] = (
            output["rain_mm"].fillna(0).gt(0).astype(int).groupby(output["rain_mm"].fillna(0).eq(0).cumsum()).cumsum()
        )
    if wind_col:
        if wind_col != "wind_speed":
            output = output.rename(columns={wind_col: "wind_speed"})
        output["extreme_wind"] = (output["wind_speed"] >= output["wind_speed"].quantile(0.9)).astype(int)

    if {"extreme_rain", "extreme_high_temp", "extreme_wind"} & set(output.columns):
        weather_flags = [column for column in ["extreme_rain", "extreme_high_temp", "extreme_wind"] if column in output.columns]
        output["bad_weather"] = output[weather_flags].max(axis=1)

    return output


def prepare_dataset(stock_path: str | Path, weather_path: str | Path) -> pd.DataFrame:
    stock_df = read_csv_flexible(stock_path)
    weather_df = read_csv_flexible(weather_path)
    merged = merge_stock_and_weather(stock_df, weather_df)
    feature_df = add_market_features(merged)
    feature_df = add_weather_features(feature_df)
    feature_df = replace_infinite_values(feature_df)
    feature_df = impute_missing_values(feature_df)
    feature_df = build_binary_label(feature_df, return_col="daily_return", label_col="is_up")
    feature_df, _ = drop_invalid_columns(feature_df, protected_cols=["stock_code", "stock_name", "industry", "date"])
    return feature_df


def run_data_preparation(
    stock_path: str | Path,
    weather_path: str | Path,
    output_dir: str | Path,
    train_window: int = 90,
    test_window: int = 10,
) -> dict[str, str]:
    output_root = ensure_dir(output_dir)
    dataset = prepare_dataset(stock_path, weather_path)
    merged_path = save_dataframe(dataset, output_root / "merged_feature_dataset.csv")
    split_pairs = rolling_index_split(dataset, stock_code_col="stock_code", train_window=train_window, test_window=test_window)
    summary = export_rolling_splits(split_pairs, output_root)
    return {
        "merged_dataset": str(merged_path),
        "split_summary": str(output_root / "rolling_split_summary.csv"),
        "split_count": str(len(summary)),
    }
