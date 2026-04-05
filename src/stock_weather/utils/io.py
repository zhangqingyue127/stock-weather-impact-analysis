from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_csv_flexible(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    for encoding in ("utf-8", "gbk", "gb18030"):
        try:
            return pd.read_csv(csv_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path)


def list_csv_files(directory: str | Path, prefix: str | None = None) -> list[Path]:
    base = Path(directory)
    files = sorted(base.glob("*.csv"))
    if prefix is None:
        return files
    return [file for file in files if file.name.startswith(prefix)]


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    df.to_csv(output_path, index=index)
    return output_path


def pair_train_test_files(processed_dir: str | Path) -> list[tuple[Path, Path]]:
    processed = Path(processed_dir)
    train_files = list_csv_files(processed, prefix="train_set")
    test_files = list_csv_files(processed, prefix="test_set")
    pair_count = min(len(train_files), len(test_files))
    return list(zip(train_files[:pair_count], test_files[:pair_count]))


def save_text(text: str, path: str | Path) -> Path:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    output_path.write_text(text, encoding="utf-8")
    return output_path
