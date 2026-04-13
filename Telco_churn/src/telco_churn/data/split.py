"""Stratified train / validation / test splits."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def make_splits(
    df: pd.DataFrame,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split using fractions from config (train + val + test = 1)."""
    target = settings["target"]["column"]
    seed = int(settings["random_seed"])
    fr = settings["splits"]
    train_f = float(fr["train"])
    val_f = float(fr["validation"])
    test_f = float(fr["test"])
    if abs(train_f + val_f + test_f - 1.0) > 1e-6:
        raise ValueError("splits.train + splits.validation + splits.test must sum to 1.0")

    y = df[target]
    if y.isna().any():
        raise ValueError(f"Target column {target!r} contains nulls.")

    df_train_val, df_test = train_test_split(
        df,
        test_size=test_f,
        stratify=y,
        random_state=seed,
    )
    val_ratio = val_f / (train_f + val_f)
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=val_ratio,
        stratify=df_train_val[target],
        random_state=seed,
    )
    return df_train.reset_index(drop=True), df_val.reset_index(drop=True), df_test.reset_index(drop=True)


def feature_column_names(df: pd.DataFrame, settings: dict[str, Any]) -> list[str]:
    """Column names suitable for X (excludes leakage / ID / target per config)."""
    excluded = set(settings.get("excluded_from_features", []))
    return [c for c in df.columns if c not in excluded]
