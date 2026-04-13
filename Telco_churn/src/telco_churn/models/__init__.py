"""Training, evaluation, and artifact I/O."""

from __future__ import annotations

from typing import Any

from telco_churn.models.metrics_eval import binary_metrics_at_threshold, to_jsonable
from telco_churn.models.threshold import tune_threshold_max_f1

__all__ = [
    "binary_metrics_at_threshold",
    "to_jsonable",
    "train_and_evaluate",
    "tune_threshold_max_f1",
]


def __getattr__(name: str) -> Any:
    if name == "train_and_evaluate":
        from telco_churn.models.train import train_and_evaluate as train_fn

        return train_fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
