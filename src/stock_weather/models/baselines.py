from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


def build_logistic_regression(random_state: int = 42) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)


def build_random_forest(random_state: int = 42, n_jobs: int = -1) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=random_state,
        n_jobs=n_jobs,
    )


def build_xgboost(random_state: int = 42, use_gpu: bool = False) -> XGBClassifier:
    kwargs = {
        "n_estimators": 150,
        "learning_rate": 0.1,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": random_state,
        "eval_metric": "logloss",
    }
    if use_gpu:
        kwargs["tree_method"] = "hist"
        kwargs["device"] = "cuda"
    return XGBClassifier(**kwargs)


def build_lightgbm(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=150,
        learning_rate=0.1,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        verbose=-1,
    )


def get_feature_importance(model, feature_names: list[str]) -> tuple[list[str], np.ndarray] | None:
    if hasattr(model, "feature_importances_"):
        return feature_names, np.asarray(model.feature_importances_)
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_[0])
        return feature_names, np.abs(coef)
    return None


def evaluate_binary_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, target_names=["Down", "Up"], zero_division=0, output_dict=True),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "roc_auc": roc_auc_score(y_test, y_prob) if y_prob is not None and len(np.unique(y_test)) > 1 else np.nan,
    }

    if y_prob is not None and len(np.unique(y_test)) > 1:
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        metrics["pr_curve"] = {
            "precision": precision,
            "recall": recall,
            "ap": average_precision_score(y_test, y_prob),
        }
    else:
        metrics["pr_curve"] = None

    return metrics
