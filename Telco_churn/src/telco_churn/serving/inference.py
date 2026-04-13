"""Inference helpers that keep online path aligned with trained artifact expectations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from telco_churn.data import clean
from telco_churn.features import add_engineered_features, prepare_X_for_preprocessing
from telco_churn.serving.errors import InferenceRuntimeError
from telco_churn.serving.schemas import PredictRequest, PredictionResult


def requests_to_dataframe(rows: list[PredictRequest]) -> pd.DataFrame:
    """Convert request rows to a DataFrame using internal feature names."""
    return pd.DataFrame([r.model_dump() for r in rows])


def build_inference_frame(
    raw_rows: pd.DataFrame,
    settings: dict[str, Any],
    expected_feature_columns: list[str],
) -> pd.DataFrame:
    """
    Apply the same prep path used before training: clean -> feature engineering -> X selection.

    Final DataFrame is ordered to exactly match artifact preprocess `feature_names_in_`.
    """
    # Disable constant-column dropping for online requests (single rows would collapse schema).
    infer_settings = dict(settings)
    infer_dp = dict(infer_settings.get("data_pipeline", {}))
    infer_dp["drop_constant_columns"] = False
    infer_settings["data_pipeline"] = infer_dp

    cleaned = clean(raw_rows, infer_settings)
    engineered = add_engineered_features(cleaned, settings)
    X = prepare_X_for_preprocessing(engineered, settings)

    missing = [c for c in expected_feature_columns if c not in X.columns]
    extra = [c for c in X.columns if c not in expected_feature_columns]
    if missing:
        raise InferenceRuntimeError(f"Missing features for artifact schema: {missing}")
    if extra:
        # Keep strict to avoid accidental train/serve skew.
        raise InferenceRuntimeError(f"Unexpected extra features for artifact schema: {extra}")
    return X.loc[:, expected_feature_columns].copy()


def predict_rows(
    rows: list[PredictRequest],
    *,
    pipeline: Any,
    settings: dict[str, Any],
    expected_feature_columns: list[str],
    threshold: float,
    model_name: str,
    model_version: str | None,
) -> list[PredictionResult]:
    if not rows:
        return []

    raw_df = requests_to_dataframe(rows)
    X = build_inference_frame(raw_df, settings, expected_feature_columns)

    try:
        probs = pipeline.predict_proba(X)[:, 1]
    except Exception as exc:  # noqa: BLE001
        raise InferenceRuntimeError(f"Pipeline prediction failed: {exc}") from exc

    out: list[PredictionResult] = []
    for p in np.asarray(probs).tolist():
        prob = float(p)
        out.append(
            PredictionResult(
                churn_probability=prob,
                predicted_label=int(prob >= threshold),
                threshold_used=float(threshold),
                model_name=model_name,
                model_version=model_version,
            )
        )
    return out
