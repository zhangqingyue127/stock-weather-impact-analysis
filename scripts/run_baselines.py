from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_weather.pipelines.baseline_pipeline import BaselinePipelineConfig, run_baseline_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline machine-learning models on processed PCA datasets.")
    parser.add_argument("--processed-dir", required=True, type=Path, help="Directory containing train_set*.csv and test_set*.csv files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for metrics, figures, and saved models.")
    parser.add_argument("--use-gpu-for-xgboost", action="store_true", help="Enable CUDA mode for XGBoost when available.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BaselinePipelineConfig(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        use_gpu_for_xgboost=args.use_gpu_for_xgboost,
    )
    results = run_baseline_pipeline(config)
    print("Baseline training finished.")
    print(results.groupby("model_name")[["accuracy", "f1_score"]].mean().round(4))


if __name__ == "__main__":
    main()
