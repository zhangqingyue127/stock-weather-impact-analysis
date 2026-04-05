from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stock_weather.analysis.correlation import run_correlation_analysis


@dataclass
class CorrelationPipelineConfig:
    train_path: Path
    test_path: Path
    output_dir: Path


def run_pipeline(config: CorrelationPipelineConfig) -> dict[str, str]:
    return run_correlation_analysis(config.train_path, config.test_path, config.output_dir)
