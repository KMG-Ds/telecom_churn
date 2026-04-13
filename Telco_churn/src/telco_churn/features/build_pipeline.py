"""Sklearn preprocessing ColumnTransformer: impute, scale numerics, encode categoricals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_churn.data.split import feature_column_names


@dataclass(frozen=True)
class PreprocessResult:
    """Outputs after fitting preprocessing on training X only."""

    preprocessor: ColumnTransformer
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names_out: np.ndarray


def prepare_X(df: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Feature matrix columns only (leakage-safe); preserves row order."""
    cols = feature_column_names(df, settings)
    return df.loc[:, cols].copy()


def extract_y(df: pd.DataFrame, settings: dict[str, Any]) -> pd.Series:
    """Binary target series."""
    col = settings["target"]["column"]
    return df[col].copy()


def _preprocess_section(settings: dict[str, Any]) -> dict[str, Any]:
    return settings.get("preprocessing", {})


def infer_numeric_and_categorical_columns(
    X: pd.DataFrame,
    settings: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Split feature columns into numeric vs categorical pipelines."""
    cfg = _preprocess_section(settings)
    force_cat = set(cfg.get("force_categorical", []))
    explicit_num = [c for c in cfg.get("numeric_columns", []) if c in X.columns]
    explicit_cat = [c for c in cfg.get("categorical_columns", []) if c in X.columns]

    if explicit_num or explicit_cat:
        num_set = set(explicit_num) if explicit_num else set()
        cat_set = set(explicit_cat) if explicit_cat else set()
        if explicit_num and explicit_cat and (num_set & cat_set):
            raise ValueError("numeric_columns and categorical_columns overlap.")
        remaining = [c for c in X.columns if c not in num_set and c not in cat_set]
        if remaining:
            raise ValueError(
                "When using explicit column lists, all feature columns must be listed. "
                f"Unassigned: {remaining!r}"
            )
        return sorted(num_set), sorted(cat_set)

    numeric: list[str] = []
    categorical: list[str] = []
    for col in X.columns:
        if col in force_cat:
            categorical.append(col)
            continue
        s = X[col]
        if pd.api.types.is_numeric_dtype(s):
            numeric.append(col)
        else:
            categorical.append(col)
    return numeric, categorical


def _coerce_categorical_values(X: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Ensure categorical columns are string-like for OneHotEncoder."""
    if not categorical_cols:
        return X
    out = X.copy()
    for c in categorical_cols:
        out[c] = out[c].astype(str)
    return out


def prepare_X_for_preprocessing(df: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Feature matrix with categorical columns stringified (matches training-time preprocessing)."""
    X = prepare_X(df, settings)
    _, categorical_cols = infer_numeric_and_categorical_columns(X, settings)
    return _coerce_categorical_values(X, categorical_cols)


def build_preprocessing_pipeline(
    X_train: pd.DataFrame,
    settings: dict[str, Any],
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer from training feature frame schema."""
    cfg = _preprocess_section(settings)
    numeric_cols, categorical_cols = infer_numeric_and_categorical_columns(X_train, settings)
    scale_numeric = bool(cfg.get("scale_numeric", True))
    num_strategy = str(cfg.get("numeric_imputer_strategy", "median"))
    cat_strategy = str(cfg.get("categorical_imputer_strategy", "most_frequent"))
    ohe_cfg = cfg.get("ohe", {})
    handle_unknown = str(ohe_cfg.get("handle_unknown", "ignore"))
    sparse_output = bool(ohe_cfg.get("sparse_output", False))

    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy=num_strategy)),
    ]
    if scale_numeric and numeric_cols:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_cols:
        transformers.append(("numeric", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy=cat_strategy)),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown=handle_unknown,
                        sparse_output=sparse_output,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No feature columns to preprocess.")

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def fit_transform_train_val_test(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    settings: dict[str, Any],
) -> PreprocessResult:
    """
    Fit preprocessing on train X only, then transform val/test.

    Categorical missing values are imputed inside the sklearn pipeline.
    """
    X_train = prepare_X_for_preprocessing(train_df, settings)
    X_val = prepare_X_for_preprocessing(val_df, settings)
    X_test = prepare_X_for_preprocessing(test_df, settings)

    y_train = extract_y(train_df, settings)
    y_val = extract_y(val_df, settings)
    y_test = extract_y(test_df, settings)

    preprocessor = build_preprocessing_pipeline(X_train, settings)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    names = preprocessor.get_feature_names_out()
    return PreprocessResult(
        preprocessor=preprocessor,
        X_train=np.asarray(X_train_t),
        X_val=np.asarray(X_val_t),
        X_test=np.asarray(X_test_t),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names_out=names,
    )


def transform_features(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    settings: dict[str, Any],
) -> np.ndarray:
    """Apply a fitted preprocessor to a dataframe (same feature columns as training)."""
    X = prepare_X_for_preprocessing(df, settings)
    return np.asarray(preprocessor.transform(X))
