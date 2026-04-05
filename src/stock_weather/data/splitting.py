from __future__ import annotations

from pathlib import Path

import pandas as pd


def rolling_index_split(
    df: pd.DataFrame,
    stock_code_col: str = "stock_code",
    train_window: int = 9,
    test_window: int = 1,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if stock_code_col not in df.columns:
        raise KeyError(f"Missing required column: {stock_code_col}")

    split_results: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for _, stock_df in df.groupby(stock_code_col):
        stock_df = stock_df.sort_values("date").reset_index(drop=True) if "date" in stock_df.columns else stock_df.reset_index(drop=True)
        total = len(stock_df)
        start = 0
        while start + train_window + test_window <= total:
            train_df = stock_df.iloc[start:start + train_window].copy()
            test_df = stock_df.iloc[start + train_window:start + train_window + test_window].copy()
            split_results.append((train_df, test_df))
            start += test_window
    return split_results


def export_rolling_splits(
    split_pairs: list[tuple[pd.DataFrame, pd.DataFrame]],
    output_dir: str | Path,
) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    for index, (train_df, test_df) in enumerate(split_pairs, start=1):
        train_path = output / f"train_set_{index:03d}.csv"
        test_path = output / f"test_set_{index:03d}.csv"
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        summary_rows.append(
            {
                "split_id": index,
                "train_path": str(train_path),
                "test_path": str(test_path),
                "train_rows": len(train_df),
                "test_rows": len(test_df),
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output / "rolling_split_summary.csv", index=False)
    return summary
