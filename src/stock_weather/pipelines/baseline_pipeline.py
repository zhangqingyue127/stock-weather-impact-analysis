from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from stock_weather.analysis.leakage import feature_label_correlation_report, keyword_leakage_scan, save_leakage_report
from stock_weather.features.preprocessing import build_binary_label
from stock_weather.features.selection import align_features_to_reference, get_common_pca_features
from stock_weather.models.baselines import (
    build_lightgbm,
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
    evaluate_binary_classifier,
    get_feature_importance,
)
from stock_weather.utils.io import ensure_dir, pair_train_test_files
from stock_weather.visualization.plots import (
    plot_confusion_matrix_figure,
    plot_feature_importance,
    plot_metric_comparison,
    plot_multi_model_pr_curves,
    plot_pr_curve,
    save_figure,
)


@dataclass
class BaselinePipelineConfig:
    processed_dir: Path
    output_dir: Path
    random_state: int = 42
    use_gpu_for_xgboost: bool = False


def run_baseline_pipeline(config: BaselinePipelineConfig) -> pd.DataFrame:
    pairs = pair_train_test_files(config.processed_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching train_set/test_set CSV files were found in {config.processed_dir}")

    output_dir = ensure_dir(config.output_dir)
    model_dir = ensure_dir(output_dir / "saved_models")
    metric_dir = ensure_dir(output_dir / "metrics")
    figure_dir = ensure_dir(output_dir / "figures")
    leakage_dir = ensure_dir(output_dir / "leakage")

    all_results: list[dict] = []
    pr_curves: dict[str, list[dict]] = {
        "LogisticRegression": [],
        "RandomForest": [],
        "XGBoost": [],
        "LightGBM": [],
    }

    model_builders = {
        "LogisticRegression": lambda: build_logistic_regression(random_state=config.random_state),
        "RandomForest": lambda: build_random_forest(random_state=config.random_state),
        "XGBoost": lambda: build_xgboost(random_state=config.random_state, use_gpu=config.use_gpu_for_xgboost),
        "LightGBM": lambda: build_lightgbm(random_state=config.random_state),
    }

    for split_idx, (train_path, test_path) in enumerate(pairs, start=1):
        train_df = build_binary_label(pd.read_csv(train_path))
        test_df = build_binary_label(pd.read_csv(test_path))

        pca_features = get_common_pca_features(train_df, test_df)
        suspected_keywords = keyword_leakage_scan(pca_features)
        valid_features = [feature for feature in pca_features if feature not in suspected_keywords]
        if not valid_features:
            raise ValueError(f"Split {split_idx} has no valid PCA features after leakage keyword filtering.")

        X_train = train_df[valid_features].fillna(train_df[valid_features].mean()).values
        X_test = align_features_to_reference(train_df, test_df, valid_features).fillna(train_df[valid_features].mean()).values
        y_train = train_df["is_up"].values
        y_test = test_df["is_up"].values

        leakage_report = feature_label_correlation_report(X_train, y_train, valid_features, threshold=0.9)
        save_leakage_report(leakage_report, leakage_dir, filename=f"split_{split_idx:03d}_leakage_report.csv")

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        joblib.dump(scaler, model_dir / f"split_{split_idx:03d}_scaler.pkl")

        for model_name, builder in model_builders.items():
            model = builder()
            model.fit(X_train_scaled, y_train)
            evaluation = evaluate_binary_classifier(model, X_test_scaled, y_test)

            row = {
                "split_id": split_idx,
                "model_name": model_name,
                "train_file": train_path.name,
                "test_file": test_path.name,
                "feature_count": len(valid_features),
                "accuracy": evaluation["accuracy"],
                "precision": evaluation["precision"],
                "recall": evaluation["recall"],
                "f1_score": evaluation["f1_score"],
                "roc_auc": evaluation["roc_auc"],
            }
            all_results.append(row)

            joblib.dump(model, model_dir / f"{model_name.lower()}_split_{split_idx:03d}.pkl")

            report_df = pd.DataFrame(evaluation["classification_report"]).T
            report_df.to_csv(metric_dir / f"{model_name.lower()}_split_{split_idx:03d}_classification_report.csv", index=True)

            confusion_fig = plot_confusion_matrix_figure(
                y_test,
                evaluation["y_pred"],
                labels=["Down", "Up"],
                title=f"{model_name} Confusion Matrix | Split {split_idx:03d}",
            )
            save_figure(confusion_fig, figure_dir / f"{model_name.lower()}_split_{split_idx:03d}_confusion_matrix.png")

            importance = get_feature_importance(model, valid_features)
            if importance is not None:
                names, values = importance
                importance_fig = plot_feature_importance(
                    feature_names=names,
                    importances=values,
                    title=f"{model_name} Feature Importance | Split {split_idx:03d}",
                )
                save_figure(importance_fig, figure_dir / f"{model_name.lower()}_split_{split_idx:03d}_feature_importance.png")

            if evaluation["pr_curve"] is not None:
                precision = evaluation["pr_curve"]["precision"]
                recall = evaluation["pr_curve"]["recall"]
                ap = evaluation["pr_curve"]["ap"]
                pr_curves[model_name].append({"precision": precision, "recall": recall, "ap": ap})
                pr_fig = plot_pr_curve(
                    recall=recall,
                    precision=precision,
                    title=f"{model_name} Precision-Recall Curve | Split {split_idx:03d}",
                    label=f"{model_name} (AP={ap:.3f})",
                )
                save_figure(pr_fig, figure_dir / f"{model_name.lower()}_split_{split_idx:03d}_pr_curve.png")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(metric_dir / "all_baseline_metrics.csv", index=False)

    average_metrics = (
        results_df.groupby("model_name")[["accuracy", "precision", "recall", "f1_score"]]
        .mean()
        .round(4)
        .reset_index()
    )
    average_metrics.to_csv(metric_dir / "average_baseline_metrics.csv", index=False)

    f1_fig = plot_metric_comparison(
        average_metrics,
        metric="f1_score",
        title="Average F1 Score Comparison Across Baseline Models",
    )
    save_figure(f1_fig, figure_dir / "average_f1_comparison.png")

    pr_compare_fig = plot_multi_model_pr_curves(pr_curves, title="Average Precision-Recall Curve Comparison")
    save_figure(pr_compare_fig, figure_dir / "average_pr_curve_comparison.png")

    return results_df
