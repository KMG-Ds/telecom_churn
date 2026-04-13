"""Smoke tests for Phase 1 data pipeline."""

from __future__ import annotations

from telco_churn.config import load_settings
from telco_churn.data import clean, feature_column_names, load_raw, make_splits


def test_load_raw_shape_and_rename():
    settings = load_settings()
    df = load_raw(settings=settings)
    assert df.shape == (7043, 33)
    assert "churn_value" in df.columns
    assert "CustomerID" not in df.columns


def test_clean_drops_redundant_and_fills_total_charges():
    settings = load_settings()
    raw = load_raw(settings=settings)
    out = clean(raw, settings)
    assert "lat_long" not in out.columns
    assert out["total_charges"].isna().sum() == 0
    assert "churn_reason" in out.columns
    assert out["churn_reason"].isna().sum() == 0


def test_make_splits_stratified_and_reproducible():
    settings = load_settings()
    df = clean(load_raw(settings=settings), settings)
    t1, v1, s1 = make_splits(df, settings)
    t2, v2, s2 = make_splits(df, settings)
    assert len(t1) == len(t2) == 4929
    assert len(v1) == len(v2) == 1057
    assert len(s1) == len(s2) == 1057
    assert t1["churn_value"].mean() == t2["churn_value"].mean()
    assert tuple(sorted(t1["customer_id"])) == tuple(sorted(t2["customer_id"]))


def test_feature_columns_respect_exclusions():
    settings = load_settings()
    df = clean(load_raw(settings=settings), settings)
    feats = feature_column_names(df, settings)
    excluded = set(settings["excluded_from_features"])
    assert not excluded.intersection(feats)
