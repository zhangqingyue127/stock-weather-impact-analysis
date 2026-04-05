from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from stock_weather.config import (
    DEFAULT_HF_REPO_ID,
    DEFAULT_HF_REPO_TYPE,
    HF_DATA_PREPROCESSING_DIR,
    HF_RAW_DATA_DIR,
    HF_ROLLING_SPLITS_DIR,
)
from stock_weather.utils.io import ensure_dir


@dataclass(frozen=True)
class HuggingFaceDownloadConfig:
    repo_id: str = DEFAULT_HF_REPO_ID
    repo_type: str = DEFAULT_HF_REPO_TYPE
    revision: str | None = None
    include_data_preprocessing: bool = True
    include_raw_data: bool = True
    include_rolling_splits: bool = True


def _build_allow_patterns(config: HuggingFaceDownloadConfig) -> list[str]:
    patterns: list[str] = []
    if config.include_data_preprocessing:
        patterns.append(f"{HF_DATA_PREPROCESSING_DIR}/*")
    if config.include_raw_data:
        patterns.append(f"{HF_RAW_DATA_DIR}/*")
    if config.include_rolling_splits:
        patterns.append(f"{HF_ROLLING_SPLITS_DIR}/*")
    if not patterns:
        raise ValueError("At least one dataset section must be selected for download.")
    return patterns


def download_snapshot(local_dir: str | Path, config: HuggingFaceDownloadConfig | None = None) -> Path:
    download_config = config or HuggingFaceDownloadConfig()
    target_dir = ensure_dir(local_dir)
    snapshot_path = snapshot_download(
        repo_id=download_config.repo_id,
        repo_type=download_config.repo_type,
        revision=download_config.revision,
        local_dir=str(target_dir),
        allow_patterns=_build_allow_patterns(download_config),
        local_dir_use_symlinks=False,
    )
    return Path(snapshot_path)


def sync_project_data(snapshot_dir: str | Path, project_root: str | Path) -> dict[str, list[str]]:
    snapshot_path = Path(snapshot_dir)
    root = Path(project_root)
    raw_dir = ensure_dir(root / "data" / "raw")
    processed_dir = ensure_dir(root / "data" / "processed")

    copied: dict[str, list[str]] = {"raw": [], "processed": []}

    folder_to_target = {
        HF_RAW_DATA_DIR: raw_dir,
        HF_DATA_PREPROCESSING_DIR: processed_dir,
        HF_ROLLING_SPLITS_DIR: processed_dir,
    }

    for folder_name, target_dir in folder_to_target.items():
        source_dir = snapshot_path / folder_name
        if not source_dir.exists():
            continue
        for item in sorted(source_dir.iterdir()):
            if not item.is_file():
                continue
            destination = target_dir / item.name
            shutil.copy2(item, destination)
            key = "raw" if target_dir == raw_dir else "processed"
            copied[key].append(destination.name)

    return copied


def download_and_sync_project_data(
    project_root: str | Path,
    snapshot_dir: str | Path | None = None,
    config: HuggingFaceDownloadConfig | None = None,
) -> dict[str, object]:
    root = Path(project_root)
    snapshot_target = Path(snapshot_dir) if snapshot_dir is not None else root / "data" / "external" / "hf_dataset"
    snapshot_path = download_snapshot(snapshot_target, config=config)
    copied = sync_project_data(snapshot_path, root)
    return {
        "snapshot_dir": str(snapshot_path),
        "raw_files": copied["raw"],
        "processed_files": copied["processed"],
    }
