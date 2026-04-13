"""Randomized hyperparameter search on training folds only."""

from __future__ import annotations

from typing import Any

from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def _cv(seed: int, splits: int = 3) -> StratifiedKFold:
    return StratifiedKFold(n_splits=splits, shuffle=True, random_state=seed)


def randomized_search_train_only(
    base_pipeline: Pipeline,
    param_distributions: dict[str, Any],
    X_train: Any,
    y_train: Any,
    *,
    seed: int,
    n_iter: int,
    cv_splits: int = 3,
    scoring: str = "average_precision",
    n_jobs: int = -1,
) -> Pipeline:
    """
    Fit RandomizedSearchCV on (X_train, y_train) only; refit best on full train.

    `base_pipeline` must be an unfitted Pipeline ending with the classifier step
    named ``classifier``.
    """
    search = RandomizedSearchCV(
        estimator=clone(base_pipeline),
        param_distributions=param_distributions,
        n_iter=int(n_iter),
        scoring=scoring,
        cv=_cv(seed, cv_splits),
        n_jobs=n_jobs,
        random_state=seed,
        refit=True,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def logistic_regression_search_space() -> dict[str, Any]:
    return {
        "classifier__C": loguniform(1e-3, 10.0),
        "classifier__solver": ["lbfgs", "saga"],
    }


def random_forest_search_space() -> dict[str, Any]:
    return {
        "classifier__n_estimators": randint(200, 500),
        "classifier__max_depth": [6, 8, 10, 12, 16, 24, None],
        "classifier__min_samples_leaf": randint(1, 6),
        "classifier__max_features": ["sqrt", 0.4, 0.6, 0.8],
    }


def hist_gradient_boosting_search_space() -> dict[str, Any]:
    return {
        "classifier__learning_rate": loguniform(0.02, 0.2),
        "classifier__max_iter": randint(150, 400),
        "classifier__max_depth": randint(3, 12),
        "classifier__max_leaf_nodes": randint(31, 127),
        "classifier__min_samples_leaf": randint(10, 80),
        "classifier__l2_regularization": uniform(0.0, 2.0),
    }


def make_logistic_regression(seed: int, max_iter: int) -> LogisticRegression:
    return LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        random_state=seed,
    )


def make_random_forest(seed: int, n_jobs: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        class_weight="balanced",
        random_state=seed,
        n_jobs=n_jobs,
    )


def make_hist_gradient_boosting(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        random_state=seed,
        class_weight="balanced",
        early_stopping=False,
    )
