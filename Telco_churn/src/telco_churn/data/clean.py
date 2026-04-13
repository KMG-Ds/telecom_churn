"""Type fixes and missing-value handling after rename."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def clean(df: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Return a cleaned copy; does not mutate the input frame."""
    out = df.copy()
    pipe = settings.get("data_pipeline", {})
    drop_redundant = list(pipe.get("drop_redundant_columns", []))
    drop_constant = bool(pipe.get("drop_constant_columns", False))

    out = _coerce_senior_citizen(out)
    out = _coerce_numeric_charges(out)
    out = _fill_churn_reason(out)
    out = _drop_columns(out, drop_redundant)
    if drop_constant:
        out = _drop_nunique_one(out, protected=_protected_columns(settings))
    return out


def _protected_columns(settings: dict[str, Any]) -> set[str]:
    t = settings.get("target", {}).get("column")
    excl = set(settings.get("excluded_from_features", []))
    s = set(excl)
    if t:
        s.add(t)
    return s


def _coerce_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    if "senior_citizen" not in df.columns:
        return df
    s = df["senior_citizen"]
    if pd.api.types.is_numeric_dtype(s):
        df["senior_citizen"] = s.astype(int)
        return df
    low = s.astype(str).str.strip().str.lower()
    mapped = low.map({"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0})
    if mapped.isna().any():
        mapped = mapped.fillna(pd.to_numeric(s, errors="coerce"))
    if mapped.isna().any():
        bad = s[mapped.isna()].unique()[:10]
        raise ValueError(f"senior_citizen: could not coerce values {bad!r}")
    df["senior_citizen"] = mapped.astype(int)
    return df


def _coerce_numeric_charges(df: pd.DataFrame) -> pd.DataFrame:
    for col in ("monthly_charges", "total_charges"):
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "total_charges" in df.columns and "monthly_charges" in df.columns:
        mask = df["total_charges"].isna()
        if mask.any() and "tenure_months" in df.columns:
            tenure = df["tenure_months"].clip(lower=0)
            fill = df.loc[mask, "monthly_charges"] * np.where(
                tenure[mask] == 0, 1, tenure[mask]
            )
            df.loc[mask, "total_charges"] = fill.values
        df["total_charges"] = df["total_charges"].fillna(0.0)

    return df


def _fill_churn_reason(df: pd.DataFrame) -> pd.DataFrame:
    if "churn_reason" not in df.columns:
        return df
    df["churn_reason"] = df["churn_reason"].fillna("").astype(str)
    return df


def _drop_columns(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    keep = [c for c in df.columns if c not in names]
    return df[keep]


def _drop_nunique_one(df: pd.DataFrame, protected: set[str]) -> pd.DataFrame:
    drop: list[str] = []
    for c in df.columns:
        if c in protected:
            continue
        if df[c].nunique(dropna=False) <= 1:
            drop.append(c)
    return df.drop(columns=drop, errors="ignore")
