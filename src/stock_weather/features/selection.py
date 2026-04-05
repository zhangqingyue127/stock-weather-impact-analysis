from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def calculate_vif(X: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    vif_df = pd.DataFrame({"feature": feature_names})
    vif_df["vif"] = [variance_inflation_factor(X, idx) for idx in range(X.shape[1])]
    vif_df["vif"] = vif_df["vif"].replace([np.inf, -np.inf], np.nan)
    return vif_df.sort_values("vif", ascending=False).reset_index(drop=True)


def remove_collinear_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    vif_threshold: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    train_df = pd.DataFrame(X_train, columns=feature_names)
    test_df = pd.DataFrame(X_test, columns=feature_names)

    while train_df.shape[1] > 1:
        vif_df = calculate_vif(train_df.values, train_df.columns.tolist())
        max_vif = vif_df["vif"].max()
        if pd.isna(max_vif) or max_vif <= vif_threshold:
            break
        feature_to_drop = vif_df.loc[vif_df["vif"].idxmax(), "feature"]
        train_df = train_df.drop(columns=[feature_to_drop])
        test_df = test_df.drop(columns=[feature_to_drop])

    final_vif = calculate_vif(train_df.values, train_df.columns.tolist())
    return train_df.values.astype("float32"), test_df.values.astype("float32"), train_df.columns.tolist(), final_vif


def get_pca_columns(df: pd.DataFrame, prefix: str = "PC") -> list[str]:
    valid_columns = []
    for column in df.columns:
        if column.startswith(prefix) and df[column].notna().any() and df[column].nunique() > 1:
            valid_columns.append(column)
    return sorted(valid_columns)


def get_common_pca_features(train_df: pd.DataFrame, test_df: pd.DataFrame, prefix: str = "PC") -> list[str]:
    train_pca = set(get_pca_columns(train_df, prefix=prefix))
    test_pca = set(get_pca_columns(test_df, prefix=prefix))
    common = sorted(train_pca & test_pca)
    if not common:
        raise ValueError("No common PCA features were found between train and test datasets.")
    return common


def align_features_to_reference(
    reference_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    aligned = target_df.copy()
    for feature in feature_names:
        if feature not in aligned.columns:
            fill_value = reference_df[feature].mean() if feature in reference_df.columns else 0.0
            aligned[feature] = fill_value
    return aligned[feature_names].copy()
