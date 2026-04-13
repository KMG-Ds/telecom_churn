"""Load raw Excel and rename columns to internal snake_case."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from telco_churn.config.settings import load_settings, resolve_repo_root
from telco_churn.data.columns import RAW_TO_INTERNAL


def load_raw(
    repo_root: Path | None = None,
    settings: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read `Telco_customer_churn.xlsx` and normalize column names."""
    cfg = settings if settings is not None else load_settings(repo_root)
    root = resolve_repo_root(repo_root)
    rel = cfg["paths"]["raw_data"]
    path = (root / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Raw data not found: {path}")

    df = pd.read_excel(path, engine="openpyxl")
    _validate_raw_columns(df.columns)
    df = df.rename(columns=RAW_TO_INTERNAL.copy())
    return df


def _validate_raw_columns(columns: pd.Index) -> None:
    raw = set(RAW_TO_INTERNAL.keys())
    seen = set(columns.astype(str))
    missing = raw - seen
    extra = seen - raw
    if missing or extra:
        msg = []
        if missing:
            msg.append(f"missing columns: {sorted(missing)}")
        if extra:
            msg.append(f"unexpected columns: {sorted(extra)}")
        raise ValueError("Raw data schema mismatch: " + "; ".join(msg))
