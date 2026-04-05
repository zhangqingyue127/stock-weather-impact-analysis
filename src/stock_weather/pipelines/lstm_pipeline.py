from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from stock_weather.analysis.leakage import feature_label_correlation_report, keyword_leakage_scan, save_leakage_report
from stock_weather.features.preprocessing import build_binary_label, get_common_columns, infer_feature_columns
from stock_weather.features.sequences import create_sequences
from stock_weather.models.lstm_classifier import build_lstm_model, configure_tensorflow_gpu
from stock_weather.utils.io import ensure_dir, pair_train_test_files
from stock_weather.visualization.plots import plot_confusion_matrix_figure, plot_training_history, save_figure


@dataclass
class LSTMPipelineConfig:
    processed_dir: Path
    output_dir: Path
    time_step: int = 30
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 0.001
    hidden_units: int = 128
    random_state: int = 42


def load_merged_train_test(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pair_train_test_files(processed_dir)
    if not pairs:
        raise FileNotFoundError(f"No matching train_set/test_set CSV files were found in {processed_dir}")

    train_frames = [pd.read_csv(train_path) for train_path, _ in pairs]
    test_frames = [pd.read_csv(test_path) for _, test_path in pairs]
    common_columns = get_common_columns(train_frames + test_frames)

    train_df = pd.concat([frame[common_columns] for frame in train_frames], ignore_index=True)
    test_df = pd.concat([frame[common_columns] for frame in test_frames], ignore_index=True)
    return train_df, test_df


def run_lstm_pipeline(config: LSTMPipelineConfig) -> dict[str, float | str]:
    np.random.seed(config.random_state)
    tf.random.set_seed(config.random_state)

    output_dir = ensure_dir(config.output_dir)
    model_dir = ensure_dir(output_dir / "saved_models")
    metric_dir = ensure_dir(output_dir / "metrics")
    figure_dir = ensure_dir(output_dir / "figures")
    leakage_dir = ensure_dir(output_dir / "leakage")

    train_df, test_df = load_merged_train_test(config.processed_dir)
    train_df = build_binary_label(train_df, return_col="daily_return", label_col="label")
    test_df = build_binary_label(test_df, return_col="daily_return", label_col="label")

    feature_cols = infer_feature_columns(train_df, exclude_prefixes=["PC"])
    suspected_keywords = keyword_leakage_scan(feature_cols)
    clean_feature_cols = [feature for feature in feature_cols if feature not in suspected_keywords]
    if not clean_feature_cols:
        raise ValueError("No clean feature columns remained for the LSTM pipeline.")

    X_train_raw = train_df[clean_feature_cols].fillna(0).values
    y_train_raw = train_df["label"].values
    X_test_raw = test_df[clean_feature_cols].fillna(0).values
    y_test_raw = test_df["label"].values

    leakage_report = feature_label_correlation_report(X_train_raw, y_train_raw, clean_feature_cols, threshold=0.8)
    save_leakage_report(leakage_report, leakage_dir)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    joblib.dump(scaler, model_dir / "lstm_feature_scaler.pkl")

    X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_raw, config.time_step)
    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test_raw, config.time_step)

    configure_tensorflow_gpu()
    model = build_lstm_model(
        input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]),
        hidden_units=config.hidden_units,
        learning_rate=config.learning_rate,
    )

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint(filepath=model_dir / "best_lstm_model.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        X_train_seq,
        y_train_seq,
        batch_size=config.batch_size,
        epochs=config.epochs,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    best_model = tf.keras.models.load_model(model_dir / "best_lstm_model.keras")

    train_prob = best_model.predict(X_train_seq, batch_size=config.batch_size, verbose=0).reshape(-1)
    test_prob = best_model.predict(X_test_seq, batch_size=config.batch_size, verbose=0).reshape(-1)
    train_pred = (train_prob > 0.5).astype(int)
    test_pred = (test_prob > 0.5).astype(int)

    metrics = {
        "train_accuracy": accuracy_score(y_train_seq, train_pred),
        "train_precision": precision_score(y_train_seq, train_pred, zero_division=0),
        "train_recall": recall_score(y_train_seq, train_pred, zero_division=0),
        "train_f1_score": f1_score(y_train_seq, train_pred, zero_division=0),
        "train_roc_auc": roc_auc_score(y_train_seq, train_prob) if len(np.unique(y_train_seq)) > 1 else np.nan,
        "test_accuracy": accuracy_score(y_test_seq, test_pred),
        "test_precision": precision_score(y_test_seq, test_pred, zero_division=0),
        "test_recall": recall_score(y_test_seq, test_pred, zero_division=0),
        "test_f1_score": f1_score(y_test_seq, test_pred, zero_division=0),
        "test_roc_auc": roc_auc_score(y_test_seq, test_prob) if len(np.unique(y_test_seq)) > 1 else np.nan,
        "feature_count": len(clean_feature_cols),
    }

    pd.DataFrame([metrics]).to_csv(metric_dir / "lstm_metrics.csv", index=False)

    report_df = pd.DataFrame(
        classification_report(y_test_seq, test_pred, target_names=["Down", "Up"], zero_division=0, output_dict=True)
    ).T
    report_df.to_csv(metric_dir / "lstm_classification_report.csv", index=True)

    history_fig = plot_training_history(history)
    save_figure(history_fig, figure_dir / "lstm_training_history.png")

    confusion_fig = plot_confusion_matrix_figure(
        y_test_seq,
        test_pred,
        labels=["Down", "Up"],
        title="LSTM Confusion Matrix",
    )
    save_figure(confusion_fig, figure_dir / "lstm_confusion_matrix.png")

    return metrics
