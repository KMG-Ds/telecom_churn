"""FastAPI app for churn inference.

Endpoints:
- GET /health
- GET /ready
- POST /predict
- POST /predict_batch
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from telco_churn.serving.dependencies import ServingRuntime, get_runtime, load_runtime
from telco_churn.serving.errors import register_exception_handlers
from telco_churn.serving.inference import predict_rows
from telco_churn.serving.schemas import (
    HealthResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictionResult,
    ReadyResponse,
)

logger = logging.getLogger("telco_churn.serving")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifact once at startup and keep it in app state."""
    app.state.runtime = load_runtime()
    logger.info(
        "model_runtime_loaded",
        extra={
            "model_name": app.state.runtime.model_name,
            "threshold": app.state.runtime.threshold,
            "n_features": len(app.state.runtime.expected_feature_columns),
        },
    )
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Telco Churn Serving API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse, tags=["system"])
    def ready(runtime: ServingRuntime = Depends(get_runtime)) -> ReadyResponse:
        if runtime.pipeline is None:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="model not loaded")
        return ReadyResponse(
            status="ready",
            model_loaded=True,
            model_name=runtime.model_name,
        )

    @app.post("/predict", response_model=PredictionResult, tags=["inference"])
    def predict_one(
        row: PredictRequest,
        runtime: ServingRuntime = Depends(get_runtime),
    ) -> PredictionResult:
        """Single-row inference using artifact pipeline + saved threshold."""
        t0 = time.perf_counter()
        preds = predict_rows(
            [row],
            pipeline=runtime.pipeline,
            settings=runtime.settings,
            expected_feature_columns=runtime.expected_feature_columns,
            threshold=runtime.threshold,
            model_name=runtime.model_name,
            model_version=runtime.model_version,
        )
        dt_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("predict_one", extra={"latency_ms": dt_ms, "rows": 1})
        return preds[0]

    @app.post("/predict_batch", response_model=PredictBatchResponse, tags=["inference"])
    def predict_batch(
        payload: PredictBatchRequest,
        runtime: ServingRuntime = Depends(get_runtime),
    ) -> PredictBatchResponse:
        """Batch inference. Response order matches request order."""
        t0 = time.perf_counter()
        preds = predict_rows(
            payload.rows,
            pipeline=runtime.pipeline,
            settings=runtime.settings,
            expected_feature_columns=runtime.expected_feature_columns,
            threshold=runtime.threshold,
            model_name=runtime.model_name,
            model_version=runtime.model_version,
        )
        dt_ms = int((time.perf_counter() - t0) * 1000)
        logger.info("predict_batch", extra={"latency_ms": dt_ms, "rows": len(payload.rows)})
        return PredictBatchResponse(predictions=preds)

    return app


app = create_app()
