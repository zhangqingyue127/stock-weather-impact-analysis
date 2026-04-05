from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from stock_weather.utils.io import ensure_dir


def save_figure(fig: plt.Figure, path: str | Path, dpi: int = 200) -> Path:
    output_path = Path(path)
    ensure_dir(output_path.parent)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_confusion_matrix_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
) -> plt.Figure:
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    return fig


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str,
    top_k: int = 20,
) -> plt.Figure:
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_k)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=df, x="importance", y="feature", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Importance")
    ax.set_ylabel("Feature")
    return fig


def plot_metric_comparison(metrics_df: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=metrics_df, x="model_name", y=metric, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1)
    for patch in ax.patches:
        height = patch.get_height()
        ax.annotate(f"{height:.3f}", (patch.get_x() + patch.get_width() / 2, height), ha="center", va="bottom")
    return fig


def plot_pr_curve(recall: np.ndarray, precision: np.ndarray, title: str, label: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, linewidth=2, label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    return fig


def plot_multi_model_pr_curves(curves: dict[str, list[dict[str, np.ndarray | float]]], title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 6))
    recall_grid = np.linspace(0, 1, 500)

    for model_name, items in curves.items():
        if not items:
            continue
        interpolated = []
        average_precision = []
        for item in items:
            recall = item["recall"]
            precision = item["precision"]
            interpolated.append(np.interp(recall_grid, recall[::-1], precision[::-1]))
            if item.get("ap") is not None:
                average_precision.append(float(item["ap"]))
        if interpolated:
            mean_precision = np.mean(interpolated, axis=0)
            mean_ap = np.mean(average_precision) if average_precision else float("nan")
            ax.plot(recall_grid, mean_precision, linewidth=2.5, label=f"{model_name} (Mean AP={mean_ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    return fig


def plot_training_history(history) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Validation Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="Train Accuracy")
    axes[1].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    return fig
