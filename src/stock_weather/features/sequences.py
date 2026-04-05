from __future__ import annotations

import numpy as np


def create_sequences(data: np.ndarray, labels: np.ndarray, time_step: int) -> tuple[np.ndarray, np.ndarray]:
    X_seq, y_seq = [], []
    for index in range(time_step, len(data)):
        X_seq.append(data[index - time_step:index, :])
        y_seq.append(labels[index])
    return np.asarray(X_seq), np.asarray(y_seq)
