"""Threshold search on validation probabilities (churn = positive class)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def tune_threshold_max_f1(
    y_true: np.ndarray,
    y_prob_positive: np.ndarray,
    *,
    min_threshold: float = 0.01,
    max_threshold: float = 0.99,
    steps: int = 99,
) -> float:
    """Return the threshold that maximizes F1 for the positive class."""
    y_true = np.asarray(y_true).ravel()
    y_prob_positive = np.asarray(y_prob_positive).ravel()
    if len(y_true) != len(y_prob_positive):
        raise ValueError("y_true and y_prob_positive length mismatch.")
    thresholds = np.linspace(min_threshold, max_threshold, int(steps))
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        y_pred = (y_prob_positive >= t).astype(int)
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t
