"""Configuration loading (paths, target, exclusions, splits)."""

from telco_churn.config.settings import load_settings, resolve_repo_root

__all__ = ["load_settings", "resolve_repo_root"]
