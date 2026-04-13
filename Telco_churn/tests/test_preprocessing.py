"""Tests for sklearn preprocessing (Phase 2, no estimator)."""

from __future__ import annotations

import numpy as np

from telco_churn.config import load_settings
from telco_churn.data import clean, load_raw, make_splits
from telco_churn.features import (
    build_preprocessing_pipeline,
    fit_transform_train_val_test,
    infer_numeric_and_categorical_columns,
    prepare_X,
    transform_features,
)


def _frames():
    settings = load_settings()
    df = clean(load_raw(settings=settings), settings)
    return make_splits(df, settings), settings


def test_infer_columns_respects_force_categorical():
    settings = load_settings()
    train_df, _, _ = _frames()[0]
    X = prepare_X(train_df, settings)
    num, cat = infer_numeric_and_categorical_columns(X, settings)
    assert "zip_code" not in cat
    assert "zip_code" not in num
    assert "city" not in cat
    assert "monthly_charges" in num
    assert "gender" in cat


def test_fit_transform_shapes_and_no_nan():
    (train_df, val_df, test_df), settings = _frames()
    out = fit_transform_train_val_test(train_df, val_df, test_df, settings)
    assert out.X_train.shape[0] == len(train_df)
    assert out.X_val.shape[0] == len(val_df)
    assert out.X_test.shape[0] == len(test_df)
    assert not np.isnan(out.X_train).any()
    assert not np.isnan(out.X_val).any()
    assert not np.isnan(out.X_test).any()
    assert len(out.feature_names_out) == out.X_train.shape[1]


def test_transform_features_matches_val():
    (train_df, val_df, _), settings = _frames()
    out = fit_transform_train_val_test(train_df, val_df, val_df, settings)
    alt = transform_features(out.preprocessor, val_df, settings)
    assert alt.shape == out.X_val.shape


def test_build_preprocessing_pipeline_fits():
    (train_df, _, _), settings = _frames()
    X = prepare_X(train_df, settings)
    _, cat_cols = infer_numeric_and_categorical_columns(X, settings)
    X_str = X.copy()
    for c in cat_cols:
        X_str[c] = X_str[c].astype(str)
    prep = build_preprocessing_pipeline(X_str, settings)
    Xt = prep.fit_transform(X_str)
    assert Xt.shape[0] == len(train_df)
