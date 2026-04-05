from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def configure_tensorflow_gpu() -> bool:
    physical_devices = tf.config.list_physical_devices("GPU")
    if physical_devices:
        tf.config.experimental.set_memory_growth(physical_devices[0], True)
        return True
    return False


def build_lstm_model(
    input_shape: tuple[int, int],
    hidden_units: int = 128,
    learning_rate: float = 0.001,
) -> Sequential:
    model = Sequential(
        [
            LSTM(hidden_units, return_sequences=True, input_shape=input_shape, kernel_initializer="he_normal"),
            BatchNormalization(),
            Dropout(0.2),
            LSTM(hidden_units // 2, return_sequences=False, kernel_initializer="he_normal"),
            BatchNormalization(),
            Dropout(0.2),
            Dense(64, activation="relu", kernel_initializer="he_normal"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model
