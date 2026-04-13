"""Feature definitions and sklearn preprocessing pipelines (Phase 2)."""

from telco_churn.features.build_pipeline import (
    PreprocessResult,
    build_preprocessing_pipeline,
    extract_y,
    fit_transform_train_val_test,
    infer_numeric_and_categorical_columns,
    prepare_X,
    prepare_X_for_preprocessing,
    transform_features,
)
from telco_churn.features.engineering import add_engineered_features, engineering_enabled

__all__ = [
    "PreprocessResult",
    "add_engineered_features",
    "build_preprocessing_pipeline",
    "engineering_enabled",
    "extract_y",
    "fit_transform_train_val_test",
    "infer_numeric_and_categorical_columns",
    "prepare_X",
    "prepare_X_for_preprocessing",
    "transform_features",
]
