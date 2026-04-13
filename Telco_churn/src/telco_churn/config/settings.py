"""Load `configs/default.yaml` relative to repository root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_DEFAULT_CONFIG_NAME = "default.yaml"


def resolve_repo_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.resolve()
    env = os.environ.get("TELCO_CHURN_ROOT")
    if env:
        return Path(env).resolve()
    # src/telco_churn/config/settings.py -> parents[3] == repo root
    return Path(__file__).resolve().parents[3]


def load_settings(
    repo_root: Path | None = None,
    config_name: str = _DEFAULT_CONFIG_NAME,
) -> dict[str, Any]:
    """Return merged settings dict from `configs/<config_name>`."""
    root = resolve_repo_root(repo_root)
    config_path = root / "configs" / config_name
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)
