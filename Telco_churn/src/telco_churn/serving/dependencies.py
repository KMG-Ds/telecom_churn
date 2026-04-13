"""Startup-time dependency wiring for serving runtime."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from fastapi import Request

from telco_churn import __version__ as package_version
from telco_churn.config import load_settings, resolve_repo_root


@dataclass(frozen=True)
class ServingRuntime:
    settings: dict[str, Any]
    artifact: dict[str, Any]
    pipeline: Any
    threshold: float
    model_name: str
    model_version: str | None
    expected_feature_columns: list[str]


def load_runtime(repo_root: Path | None = None) -> ServingRuntime:
    """Load settings + trained artifact once; extract expected feature schema."""
    settings = load_settings(repo_root)
    root = resolve_repo_root(repo_root)
    artifact_path = (root / settings["paths"]["model_artifact"]).resolve()
    artifact = joblib.load(artifact_path)

    pipeline = artifact["pipeline"]
    threshold = float(artifact.get("threshold", 0.5))
    model_name = str(artifact.get("model_name", "unknown_model"))
    model_version = artifact.get("model_version")
    if model_version is None:
        model_version = package_version

    preprocess = pipeline.named_steps["preprocess"]
    expected = list(getattr(preprocess, "feature_names_in_", []))
    if not expected:
        raise RuntimeError("Artifact preprocess step has no feature_names_in_.")

    return ServingRuntime(
        settings=settings,
        artifact=artifact,
        pipeline=pipeline,
        threshold=threshold,
        model_name=model_name,
        model_version=model_version,
        expected_feature_columns=expected,
    )


def get_runtime(request: Request) -> ServingRuntime:
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None:
        # Fallback for environments/tests that don't run ASGI lifespan.
        runtime = load_runtime()
        request.app.state.runtime = runtime
    return runtime
