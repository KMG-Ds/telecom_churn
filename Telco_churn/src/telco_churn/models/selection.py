"""Model selection helpers (validation metrics, no test leakage)."""

from __future__ import annotations

from typing import Any


def composite_validation_score(metrics: dict[str, Any]) -> float:
    """
    Single scalar for ranking candidates on validation after threshold tuning.

    Weights emphasize ranking (ROC-AUC, PR-AUC) and balanced classification quality.
    """
    return float(
        0.22 * metrics["roc_auc"]
        + 0.28 * metrics["pr_auc"]
        + 0.22 * metrics["f1"]
        + 0.14 * metrics["precision"]
        + 0.14 * metrics["recall"]
    )
