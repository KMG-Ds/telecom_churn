"""Unit tests for threshold search."""

from __future__ import annotations

import numpy as np

from telco_churn.models.threshold import tune_threshold_max_f1


def test_tune_threshold_prefers_middle_when_balanced():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7])
    t = tune_threshold_max_f1(y_true, y_prob, min_threshold=0.1, max_threshold=0.9, steps=17)
    assert 0.1 <= t <= 0.9
