"""Integration test: training writes artifact + metrics to a temp directory."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib

from telco_churn.config import load_settings, resolve_repo_root
from telco_churn.models.train import train_and_evaluate


def test_train_and_evaluate_writes_files(tmp_path: Path) -> None:
    settings = copy.deepcopy(load_settings(resolve_repo_root()))
    settings["paths"]["model_artifact"] = str(tmp_path / "model.joblib")
    settings["paths"]["metrics_file"] = str(tmp_path / "metrics.json")
    settings["feature_engineering"]["enabled"] = False
    settings["modeling"]["hyperparam_search"]["n_iter"] = 2
    settings["modeling"]["hyperparam_search"]["cv_splits"] = 2
    settings["baseline_reference"]["random_forest"]["n_estimators"] = 30

    report = train_and_evaluate(settings=settings, repo_root=resolve_repo_root())

    assert (tmp_path / "model.joblib").is_file()
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "model_improvement_summary.md").is_file()
    data = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert data["selected_model"] in (
        "logistic_regression_tuned",
        "random_forest_tuned",
        "hist_gradient_boosting_tuned",
    )
    assert "baseline_random_forest_legacy" in data["models"]
    assert "logistic_regression_tuned" in data["models"]
    for split in ("validation", "test"):
        m = data["models"]["logistic_regression_tuned"][split]
        assert set(m.keys()) >= {"roc_auc", "precision", "recall", "f1", "threshold"}

    bundle = joblib.load(tmp_path / "model.joblib")
    assert "pipeline" in bundle and "threshold" in bundle
    assert report["artifact"]["threshold"] == bundle["threshold"]
