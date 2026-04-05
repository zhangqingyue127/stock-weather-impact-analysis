from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stock_weather.pipelines.lstm_pipeline import LSTMPipelineConfig, run_lstm_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LSTM sequence model on processed rolling datasets.")
    parser.add_argument("--processed-dir", required=True, type=Path, help="Directory containing processed rolling train/test CSV files.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for LSTM metrics, figures, and saved models.")
    parser.add_argument("--time-step", default=30, type=int, help="Sequence length used for the LSTM model.")
    parser.add_argument("--batch-size", default=64, type=int, help="Training batch size.")
    parser.add_argument("--epochs", default=50, type=int, help="Maximum number of training epochs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = LSTMPipelineConfig(
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        time_step=args.time_step,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    metrics = run_lstm_pipeline(config)
    print("LSTM pipeline finished.")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
