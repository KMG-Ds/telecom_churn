"""Binary classification metrics at a fixed probability threshold."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob_positive: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """ROC-AUC / PR-AUC on scores; precision / recall / F1 on hard labels at threshold."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob_positive = np.asarray(y_prob_positive, dtype=float).ravel()
    y_pred = (y_prob_positive >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob_positive)),
        "pr_auc": float(average_precision_score(y_true, y_prob_positive)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy types for json.dump."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj
