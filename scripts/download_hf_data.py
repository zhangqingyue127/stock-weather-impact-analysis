from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_weather.config import DEFAULT_HF_REPO_ID
from stock_weather.data.hf_hub import HuggingFaceDownloadConfig, download_and_sync_project_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download the project dataset from Hugging Face and sync it into the local repository.")
    parser.add_argument("--repo-id", default=DEFAULT_HF_REPO_ID, help="Hugging Face dataset repository ID.")
    parser.add_argument("--revision", default=None, help="Optional repository revision, tag, or commit hash.")
    parser.add_argument("--snapshot-dir", type=Path, default=PROJECT_ROOT / "data" / "external" / "hf_dataset", help="Directory for the downloaded Hugging Face snapshot.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT, help="Local project root where data/raw and data/processed will be populated.")
    parser.add_argument("--skip-data-preprocessing", action="store_true", help="Skip files from the Data Preprocessing folder.")
    parser.add_argument("--skip-raw-data", action="store_true", help="Skip files from the Raw Crawled Data folder.")
    parser.add_argument("--skip-rolling-splits", action="store_true", help="Skip files from the Sliding Window Segmented Train & Test Datasets folder.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = HuggingFaceDownloadConfig(
        repo_id=args.repo_id,
        revision=args.revision,
        include_data_preprocessing=not args.skip_data_preprocessing,
        include_raw_data=not args.skip_raw_data,
        include_rolling_splits=not args.skip_rolling_splits,
    )
    result = download_and_sync_project_data(
        project_root=args.project_root,
        snapshot_dir=args.snapshot_dir,
        config=config,
    )
    print("Hugging Face dataset download finished.")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
