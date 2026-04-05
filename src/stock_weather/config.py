from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def resolve_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "src").exists() and (candidate / "scripts").exists():
            return candidate
    return current


DEFAULT_HF_REPO_ID = "Zhangqingyue127/weather-stock-prediction-data"
DEFAULT_HF_REPO_TYPE = "dataset"
HF_DATA_PREPROCESSING_DIR = "Data Preprocessing"
HF_RAW_DATA_DIR = "Raw Crawled Data"
HF_ROLLING_SPLITS_DIR = "Sliding Window Segmented Train & Test Datasets"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_raw: Path
    data_processed: Path
    outputs: Path
    models: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> "ProjectPaths":
        project_root = resolve_project_root(root)
        return cls(
            root=project_root,
            data_raw=project_root / "data" / "raw",
            data_processed=project_root / "data" / "processed",
            outputs=project_root / "outputs",
            models=project_root / "models",
        )

    def ensure(self) -> None:
        for path in [self.data_raw, self.data_processed, self.outputs, self.models]:
            path.mkdir(parents=True, exist_ok=True)
