"""Train and compare tuned models; save best artifact, metrics, and improvement summary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from telco_churn.config.settings import load_settings, resolve_repo_root
from telco_churn.data import clean, load_raw, make_splits
from telco_churn.features import (
    add_engineered_features,
    build_preprocessing_pipeline,
    engineering_enabled,
    extract_y,
    prepare_X_for_preprocessing,
)
from telco_churn.models.metrics_eval import binary_metrics_at_threshold, to_jsonable
from telco_churn.models.selection import composite_validation_score
from telco_churn.models.threshold import tune_threshold_max_f1
from telco_churn.models.tuning import (
    hist_gradient_boosting_search_space,
    logistic_regression_search_space,
    make_hist_gradient_boosting,
    make_logistic_regression,
    make_random_forest,
    random_forest_search_space,
    randomized_search_train_only,
)

PRUNED_BUSINESS_COLUMNS = [
    "zip_code",
    "latitude",
    "longitude",
    "lat_long",
    "city",
    "state",
    "country",
    "count",
]


def _modeling_section(settings: dict[str, Any]) -> dict[str, Any]:
    return settings.get("modeling", {})


def _estimator_random_state(settings: dict[str, Any]) -> int:
    m = _modeling_section(settings)
    if m.get("random_seed") is not None:
        return int(m["random_seed"])
    return int(settings["random_seed"])


def _threshold_grid(settings: dict[str, Any]) -> tuple[float, float, int]:
    t = _modeling_section(settings).get("threshold_tuning", {})
    return (
        float(t.get("min", 0.01)),
        float(t.get("max", 0.99)),
        int(t.get("steps", 99)),
    )


def _hyperparam_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return _modeling_section(settings).get("hyperparam_search", {})


def _evaluate_with_val_threshold(
    pipe: Pipeline,
    X_val: Any,
    y_val: Any,
    X_test: Any,
    y_test: Any,
    t_min: float,
    t_max: float,
    t_steps: int,
) -> tuple[float, dict[str, float], dict[str, float]]:
    val_prob = pipe.predict_proba(X_val)[:, 1]
    threshold = tune_threshold_max_f1(
        np.asarray(y_val),
        val_prob,
        min_threshold=t_min,
        max_threshold=t_max,
        steps=t_steps,
    )
    val_m = binary_metrics_at_threshold(np.asarray(y_val), val_prob, threshold)
    test_prob = pipe.predict_proba(X_test)[:, 1]
    test_m = binary_metrics_at_threshold(np.asarray(y_test), test_prob, threshold)
    return threshold, val_m, test_m


def _fit_baseline_random_forest(
    train_df: Any,
    val_df: Any,
    test_df: Any,
    settings: dict[str, Any],
    t_min: float,
    t_max: float,
    t_steps: int,
) -> tuple[dict[str, Any], Pipeline]:
    """Pre-improvement reference: no engineered columns, fixed RF hyperparameters."""
    ref = settings.get("baseline_reference", {})
    rf_cfg = ref.get("random_forest", {})
    seed = _estimator_random_state(settings)
    n_est = int(rf_cfg.get("n_estimators", 300))
    md = rf_cfg.get("max_depth")
    clf = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=(None if md is None else int(md)),
        class_weight="balanced",
        n_jobs=int(_modeling_section(settings).get("random_forest", {}).get("n_jobs", -1)),
        random_state=seed,
    )
    X_train = prepare_X_for_preprocessing(train_df, settings)
    X_val = prepare_X_for_preprocessing(val_df, settings)
    X_test = prepare_X_for_preprocessing(test_df, settings)
    y_train = extract_y(train_df, settings)
    y_val = extract_y(val_df, settings)
    y_test = extract_y(test_df, settings)

    pipe = Pipeline(
        [
            ("preprocess", build_preprocessing_pipeline(X_train, settings)),
            ("classifier", clf),
        ]
    )
    pipe.fit(X_train, y_train)
    thr, val_m, test_m = _evaluate_with_val_threshold(
        pipe, X_val, y_val, X_test, y_test, t_min, t_max, t_steps
    )
    desc = ref.get("description")
    if not desc:
        desc = "RandomForest fixed hyperparameters, no engineered features."
    record = {
        "description": desc,
        "validation": val_m,
        "test": test_m,
        "threshold": thr,
    }
    return record, pipe


def _write_model_improvement_summary(
    path: Path,
    report: dict[str, Any],
    baseline_val: dict[str, float],
    baseline_test: dict[str, float],
    selected_val: dict[str, float],
    selected_test: dict[str, float],
    selected_name: str,
) -> None:
    def line(m: dict[str, float]) -> str:
        return (
            f"ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, "
            f"P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}"
        )

    better = composite_validation_score(selected_val) > composite_validation_score(
        baseline_val
    )
    lines = [
        "# Model improvement summary",
        "",
        "## What changed",
        "- **Feature engineering (leakage-safe):** tenure-normalized charges, log transforms for skewed numerics, and a count of add-on services marked `Yes`.",
        "- **Models compared:** tuned `LogisticRegression`, tuned `RandomForestClassifier`, and tuned `HistGradientBoostingClassifier` (sklearn — no extra boosting libraries).",
        "- **Hyperparameters:** `RandomizedSearchCV` with stratified folds on **training data only**; CV scoring = average precision (suited to imbalance).",
        "- **Threshold:** chosen on **validation** only to maximize F1 for the positive (churn) class; test reported with that fixed threshold.",
        "- **Selection:** winner chosen by a **validation composite** balancing ROC-AUC, PR-AUC, F1, precision, and recall (not accuracy alone).",
        "",
        "## Baseline reference (pre-improvement)",
        f"- **Definition:** {report.get('baseline_reference', {}).get('description', '')}",
        f"- **Validation:** {line(baseline_val)}",
        f"- **Test:** {line(baseline_test)}",
        "",
        "## Selected model",
        f"- **Name:** `{selected_name}`",
        f"- **Validation:** {line(selected_val)}",
        f"- **Test:** {line(selected_test)}",
        f"- **Composite (validation):** {composite_validation_score(selected_val):.4f} vs baseline {composite_validation_score(baseline_val):.4f}",
        "",
        "## Verdict",
        (
            "- The new selected model **improves** the validation composite vs the legacy RandomForest baseline."
            if better
            else "- The new selected model **does not** beat the legacy RandomForest baseline on the validation composite; metrics below show the tradeoff."
        ),
        "",
        "## Why this model was selected",
        "- Among tuned candidates, it achieved the highest **composite validation score** after threshold tuning, reflecting a deliberate balance across ROC-AUC, PR-AUC, precision, recall, and F1.",
        "- **Tradeoff:** maximizing PR-AUC/F1 often nudges precision and recall in opposite directions; the composite and explicit metric table highlight that balance versus the old RF baseline.",
        "",
        "## Metric table (validation | test)",
        "See `artifacts/metrics.json` (and this file as `artifacts/model_improvement_summary.md`) for the full breakdown for **every** candidate, including `baseline_random_forest_legacy` and all tuned models.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_previous_selected_snapshot(metrics_path: Path) -> dict[str, Any] | None:
    if not metrics_path.is_file():
        return None
    try:
        old = json.loads(metrics_path.read_text(encoding="utf-8"))
        selected = old.get("selected_model")
        if not selected:
            return None
        models = old.get("models", {})
        selected_block = models.get(selected)
        if not isinstance(selected_block, dict):
            return None
        return {
            "selected_model": selected,
            "validation": selected_block.get("validation"),
            "test": selected_block.get("test"),
            "threshold": selected_block.get("threshold", old.get("artifact", {}).get("threshold")),
        }
    except Exception:
        return None


def _write_feature_pruning_summary(
    path: Path,
    *,
    removed_columns: list[str],
    previous_snapshot: dict[str, Any] | None,
    selected_model: str,
    selected_threshold: float,
    selected_val: dict[str, float],
    selected_test: dict[str, float],
) -> None:
    def _fmt(m: dict[str, float] | None) -> str:
        if not m:
            return "N/A"
        return (
            f"ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}, "
            f"P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}"
        )

    prev_name = "N/A"
    prev_val = None
    prev_test = None
    prev_thr = None
    outcome = "held steady"
    tradeoff = (
        "No prior metrics snapshot found in `artifacts/metrics.json`; "
        "tradeoff versus previous version cannot be computed automatically."
    )
    if previous_snapshot:
        prev_name = str(previous_snapshot.get("selected_model", "N/A"))
        prev_val = previous_snapshot.get("validation")
        prev_test = previous_snapshot.get("test")
        prev_thr = previous_snapshot.get("threshold")
        if isinstance(prev_val, dict):
            new_score = composite_validation_score(selected_val)
            old_score = composite_validation_score(prev_val)
            if new_score > old_score + 1e-6:
                outcome = "improved"
            elif new_score < old_score - 1e-6:
                outcome = "dropped"
            else:
                outcome = "held steady"
            tradeoff = (
                f"Validation composite moved from {old_score:.4f} ({prev_name}) "
                f"to {new_score:.4f} ({selected_model})."
            )

    lines = [
        "# Feature pruning summary",
        "",
        "## What was removed",
        f"- Removed from final model and user-facing schema: {', '.join(removed_columns)}.",
        "",
        "## Why removed",
        "- These are location-heavy or low-business-value inputs for frontline retention workflows.",
        "- Pruning improves business usability and reduces unnecessary data requirements at prediction time.",
        "",
        "## Performance outcome",
        f"- Overall performance vs previous selected model: **{outcome}** (based on validation composite balance across ROC-AUC, PR-AUC, precision, recall, F1).",
        f"- {tradeoff}",
        "",
        "## Final selected model",
        f"- Model: `{selected_model}`",
        f"- Threshold: `{selected_threshold:.2f}`",
        f"- Validation metrics: {_fmt(selected_val)}",
        f"- Test metrics: {_fmt(selected_test)}",
        "",
        "## Tradeoff vs previous version",
        f"- Previous selected model: `{prev_name}`",
        f"- Previous threshold: `{prev_thr}`",
        f"- Previous validation metrics: {_fmt(prev_val)}",
        f"- Previous test metrics: {_fmt(prev_test)}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def train_and_evaluate(
    settings: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    cfg = settings if settings is not None else load_settings(repo_root)
    root = resolve_repo_root(repo_root)

    df_clean = clean(load_raw(repo_root=root, settings=cfg), cfg)
    train_base, val_base, test_base = make_splits(df_clean, cfg)

    t_min, t_max, t_steps = _threshold_grid(cfg)
    hp = _hyperparam_settings(cfg)
    n_iter = int(hp.get("n_iter", 18))
    cv_splits = int(hp.get("cv_splits", 3))
    cv_scoring = str(hp.get("scoring", "average_precision"))
    seed = _estimator_random_state(cfg)

    baseline_record, _baseline_pipe = _fit_baseline_random_forest(
        train_base,
        val_base,
        test_base,
        cfg,
        t_min,
        t_max,
        t_steps,
    )
    baseline_val = dict(baseline_record["validation"])
    baseline_test = dict(baseline_record["test"])

    df_eng = add_engineered_features(df_clean.copy(), cfg)
    train_df, val_df, test_df = make_splits(df_eng, cfg)

    X_train = prepare_X_for_preprocessing(train_df, cfg)
    X_val = prepare_X_for_preprocessing(val_df, cfg)
    X_test = prepare_X_for_preprocessing(test_df, cfg)
    y_train = extract_y(train_df, cfg)
    y_val = extract_y(val_df, cfg)
    y_test = extract_y(test_df, cfg)

    def _candidate_pipe(classifier: Any) -> Pipeline:
        """Fresh preprocessor per estimator so RandomizedSearchCV fits do not share state."""
        return Pipeline(
            [
                ("preprocess", build_preprocessing_pipeline(X_train, cfg)),
                ("classifier", classifier),
            ]
        )

    lr_max_iter = int(
        _modeling_section(cfg).get("logistic_regression", {}).get("max_iter", 2000)
    )
    rf_n_jobs = int(_modeling_section(cfg).get("random_forest", {}).get("n_jobs", -1))

    candidates: list[tuple[str, Pipeline, dict[str, Any]]] = [
        (
            "logistic_regression_tuned",
            _candidate_pipe(make_logistic_regression(seed, lr_max_iter)),
            logistic_regression_search_space(),
        ),
        (
            "random_forest_tuned",
            _candidate_pipe(make_random_forest(seed, rf_n_jobs)),
            random_forest_search_space(),
        ),
        (
            "hist_gradient_boosting_tuned",
            _candidate_pipe(make_hist_gradient_boosting(seed)),
            hist_gradient_boosting_search_space(),
        ),
    ]

    per_model: dict[str, Any] = {
        "baseline_random_forest_legacy": {
            "validation": baseline_record["validation"],
            "test": baseline_record["test"],
            "threshold": baseline_record["threshold"],
        }
    }

    best_name: str | None = None
    best_score = -1.0
    best_artifact: dict[str, Any] | None = None
    best_val_metrics: dict[str, float] | None = None
    best_test_metrics: dict[str, float] | None = None

    for name, base_pipe, space in candidates:
        tuned = randomized_search_train_only(
            base_pipe,
            space,
            X_train,
            y_train,
            seed=seed,
            n_iter=n_iter,
            cv_splits=cv_splits,
            scoring=cv_scoring,
            n_jobs=-1,
        )
        thr, val_m, test_m = _evaluate_with_val_threshold(
            tuned, X_val, y_val, X_test, y_test, t_min, t_max, t_steps
        )
        per_model[name] = {
            "validation": val_m,
            "test": test_m,
            "threshold": thr,
        }
        score = composite_validation_score(val_m)
        if score > best_score:
            best_score = score
            best_name = name
            best_artifact = {
                "pipeline": tuned,
                "threshold": thr,
                "model_name": name,
                "positive_class_index": 1,
                "feature_engineering_enabled": engineering_enabled(cfg),
            }
            best_val_metrics = val_m
            best_test_metrics = test_m

    assert best_name is not None and best_artifact is not None
    assert best_val_metrics is not None and best_test_metrics is not None

    artifact_path = (root / cfg["paths"]["model_artifact"]).resolve()
    metrics_path = (root / cfg["paths"]["metrics_file"]).resolve()
    summary_path = metrics_path.with_name("model_improvement_summary.md")
    feature_pruning_summary_path = metrics_path.with_name("feature_pruning_summary.md")
    previous_snapshot = _load_previous_selected_snapshot(metrics_path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_artifact, artifact_path)

    report: dict[str, Any] = {
        "random_seed": int(cfg["random_seed"]),
        "feature_engineering": {
            "enabled": engineering_enabled(cfg),
        },
        "hyperparam_search": {
            "n_iter": n_iter,
            "cv_splits": cv_splits,
            "scoring": cv_scoring,
        },
        "baseline_reference": {
            "description": baseline_record["description"],
            "model": "random_forest_legacy",
        },
        "selected_model": best_name,
        "selection": {
            "metric": "validation_composite",
            "value": float(best_score),
            "weights": {
                "roc_auc": 0.22,
                "pr_auc": 0.28,
                "f1": 0.22,
                "precision": 0.14,
                "recall": 0.14,
            },
        },
        "models": per_model,
        "artifact": {
            "path": str(cfg["paths"]["model_artifact"]),
            "model_name": best_name,
            "threshold": float(best_artifact["threshold"]),
        },
        "feature_pruning": {
            "removed_columns": PRUNED_BUSINESS_COLUMNS,
            "previous_selected_snapshot": previous_snapshot,
        },
    }
    metrics_path.write_text(
        json.dumps(to_jsonable(report), indent=2),
        encoding="utf-8",
    )

    _write_model_improvement_summary(
        summary_path,
        report,
        baseline_val,
        baseline_test,
        best_val_metrics,
        best_test_metrics,
        best_name,
    )
    _write_feature_pruning_summary(
        feature_pruning_summary_path,
        removed_columns=PRUNED_BUSINESS_COLUMNS,
        previous_snapshot=previous_snapshot,
        selected_model=best_name,
        selected_threshold=float(best_artifact["threshold"]),
        selected_val=best_val_metrics,
        selected_test=best_test_metrics,
    )
    return report


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()
