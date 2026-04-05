from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_weather.pipelines.correlation_pipeline import CorrelationPipelineConfig, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run weather-return correlation analysis.")
    parser.add_argument("--train", required=True, type=Path, help="Path to the processed training CSV file.")
    parser.add_argument("--test", required=True, type=Path, help="Path to the processed test CSV file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for saved correlation figures.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CorrelationPipelineConfig(train_path=args.train, test_path=args.test, output_dir=args.output_dir)
    outputs = run_pipeline(config)
    print("Correlation analysis finished.")
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
