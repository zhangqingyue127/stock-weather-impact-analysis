from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_weather.data.prepare import run_data_preparation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare merged stock-weather data and export rolling train/test splits.")
    parser.add_argument("--stock", required=True, type=Path, help="Path to the raw stock CSV file.")
    parser.add_argument("--weather", required=True, type=Path, help="Path to the raw weather CSV file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to save processed outputs.")
    parser.add_argument("--train-window", default=90, type=int, help="Rolling training window length.")
    parser.add_argument("--test-window", default=10, type=int, help="Rolling test window length.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_data_preparation(
        stock_path=args.stock,
        weather_path=args.weather,
        output_dir=args.output_dir,
        train_window=args.train_window,
        test_window=args.test_window,
    )
    print("Data preparation finished.")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
