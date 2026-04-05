from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from stock_weather.utils.io import ensure_dir


DEFAULT_LEAKY_KEYWORDS = [
    "next",
    "future",
    "pred",
    "label",
    "is_up",
    "return",
    "gain",
    "loss",
]


def keyword_leakage_scan(feature_names: list[str], keywords: list[str] | None = None) -> list[str]:
    terms = [term.lower() for term in (keywords or DEFAULT_LEAKY_KEYWORDS)]
    return [feature for feature in feature_names if any(term in feature.lower() for term in terms)]


def feature_label_correlation_report(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    threshold: float = 0.8,
) -> pd.DataFrame:
    rows = []
    for index, feature in enumerate(feature_names):
        corr, p_value = pearsonr(X[:, index], y)
        rows.append(
            {
                "feature": feature,
                "pearson_corr": corr,
                "abs_corr": abs(corr),
                "p_value": p_value,
                "is_suspect": abs(corr) >= threshold,
            }
        )
    return pd.DataFrame(rows).sort_values("abs_corr", ascending=False).reset_index(drop=True)


def save_leakage_report(
    report_df: pd.DataFrame,
    output_dir: str | Path,
    filename: str = "leakage_report.csv",
) -> Path:
    output = ensure_dir(output_dir)
    path = output / filename
    report_df.to_csv(path, index=False)
    return path
