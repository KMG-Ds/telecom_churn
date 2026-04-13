"""Row-safe feature engineering (no target or leakage columns used)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Optional service flags (internal names) — "Yes" counts as an add-on.
_ADDON_SERVICE_COLS = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


def _eng_cfg(settings: dict[str, Any]) -> dict[str, Any]:
    return settings.get("feature_engineering", {})


def engineering_enabled(settings: dict[str, Any]) -> bool:
    return bool(_eng_cfg(settings).get("enabled", True))


def add_engineered_features(df: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """
    Add deterministic, row-level features derived only from allowed raw fields.

    Must run before train/val/test split or on the full cleaned table with stable row order.
    """
    if not engineering_enabled(settings):
        return df

    out = df.copy()
    if "tenure_months" in out.columns:
        t = out["tenure_months"].clip(lower=0).astype(float)
        t_safe = np.maximum(t, 1.0)
        if "total_charges" in out.columns:
            out["total_charges_per_tenure_month"] = (
                pd.to_numeric(out["total_charges"], errors="coerce").fillna(0.0) / t_safe
            )
        if "monthly_charges" in out.columns:
            out["monthly_charges_per_tenure_month"] = (
                pd.to_numeric(out["monthly_charges"], errors="coerce").fillna(0.0) / t_safe
            )
        out["log_tenure_months"] = np.log1p(t)

    if "monthly_charges" in out.columns:
        mc = pd.to_numeric(out["monthly_charges"], errors="coerce").fillna(0.0)
        out["log_monthly_charges"] = np.log1p(mc.clip(lower=0.0))

    if "total_charges" in out.columns:
        tc = pd.to_numeric(out["total_charges"], errors="coerce").fillna(0.0)
        out["log_total_charges"] = np.log1p(tc.clip(lower=0.0))

    present_addons = [c for c in _ADDON_SERVICE_COLS if c in out.columns]
    if present_addons:
        yes = (
            out[present_addons]
            .astype(str)
            .apply(lambda col: col.str.strip().str.lower().eq("yes"))
        )
        out["addon_service_yes_count"] = yes.sum(axis=1).astype(int)

    return out
