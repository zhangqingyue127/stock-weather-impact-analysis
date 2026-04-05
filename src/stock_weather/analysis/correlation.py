from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from stock_weather.utils.io import ensure_dir, read_csv_flexible


META_COLUMNS = {
    "date": ["date", "交易日期", "日期", "dt"],
    "tmax": ["tmax", "temp_max", "最高温", "日最高温", "temperature_max"],
    "wind": ["wind_speed", "wind_mean", "平均风速", "日均风速"],
    "rain": ["rain_mm", "precip", "降水量", "日降水量", "prcp"],
    "ret": ["daily_return", "Dretwd", "ret", "收益率", "日度收益率", "return"],
}


@dataclass
class CorrelationColumns:
    date: str | None
    tmax: str | None
    wind: str | None
    rain: str | None
    ret: str | None


def pick_first(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def infer_columns(df: pd.DataFrame) -> CorrelationColumns:
    return CorrelationColumns(
        date=pick_first(df, META_COLUMNS["date"]),
        tmax=pick_first(df, META_COLUMNS["tmax"]),
        wind=pick_first(df, META_COLUMNS["wind"]),
        rain=pick_first(df, META_COLUMNS["rain"]),
        ret=pick_first(df, META_COLUMNS["ret"]),
    )


def ensure_datetime_column(df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
    output = df.copy()
    if date_col is None:
        return output
    output[date_col] = pd.to_datetime(output[date_col], errors="coerce")
    output["year_month"] = output[date_col].dt.to_period("M").astype(str)
    return output


def plot_monthly_weather_trend(df: pd.DataFrame, columns: CorrelationColumns, output_dir: str | Path) -> Path | None:
    weather_columns = [column for column in [columns.tmax, columns.wind, columns.rain] if column is not None]
    if not weather_columns or "year_month" not in df.columns:
        return None

    monthly = df.groupby("year_month")[weather_columns].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    for column in weather_columns:
        ax.plot(monthly["year_month"], monthly[column], label=column)
    ax.set_title("Monthly Weather Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Value")
    ax.tick_params(axis="x", rotation=45)
    ax.legend()
    fig.tight_layout()

    output_path = ensure_dir(output_dir) / "monthly_weather_trend.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_weather_return_correlation(df: pd.DataFrame, columns: CorrelationColumns, output_dir: str | Path) -> Path | None:
    selected = [column for column in [columns.tmax, columns.wind, columns.rain, columns.ret] if column is not None]
    if len(selected) < 2:
        return None

    corr_df = df[selected].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr_df, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Weather and Return Correlation")
    fig.tight_layout()

    output_path = ensure_dir(output_dir) / "weather_return_correlation.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def run_correlation_analysis(train_path: str | Path, test_path: str | Path, output_dir: str | Path) -> dict[str, str]:
    train_df = read_csv_flexible(train_path)
    test_df = read_csv_flexible(test_path)

    train_columns = infer_columns(train_df)
    test_columns = infer_columns(test_df)

    train_df = ensure_datetime_column(train_df, train_columns.date)
    test_df = ensure_datetime_column(test_df, test_columns.date)

    output = ensure_dir(output_dir)
    train_trend = plot_monthly_weather_trend(train_df, train_columns, output)
    test_trend = plot_monthly_weather_trend(test_df, test_columns, output / "test")
    train_corr = plot_weather_return_correlation(train_df, train_columns, output)
    test_corr = plot_weather_return_correlation(test_df, test_columns, output / "test")

    return {
        "train_trend": str(train_trend) if train_trend else "",
        "test_trend": str(test_trend) if test_trend else "",
        "train_corr": str(train_corr) if train_corr else "",
        "test_corr": str(test_corr) if test_corr else "",
    }
