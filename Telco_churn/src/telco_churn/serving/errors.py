"""Serving-layer exceptions and FastAPI exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger("telco_churn.serving")


class ServingError(Exception):
    """Base serving-layer exception."""


class InferenceRuntimeError(ServingError):
    """Raised when prediction cannot be computed at runtime."""


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured 422 / 500 handlers."""

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(  # type: ignore[unused-ignore]
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        payload: dict[str, Any] = {
            "error": "validation_error",
            "message": "Request payload failed validation.",
            "detail": exc.errors(),
            "path": str(request.url.path),
        }
        return JSONResponse(status_code=422, content=payload)

    @app.exception_handler(InferenceRuntimeError)
    async def inference_exception_handler(  # type: ignore[unused-ignore]
        request: Request,
        exc: InferenceRuntimeError,
    ) -> JSONResponse:
        logger.exception(
            "inference_runtime_error",
            extra={"path": str(request.url.path), "error": str(exc)},
        )
        payload = {
            "error": "inference_error",
            "message": "Prediction failed during runtime inference.",
            "path": str(request.url.path),
        }
        return JSONResponse(status_code=500, content=payload)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(  # type: ignore[unused-ignore]
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            extra={"path": str(request.url.path), "error": str(exc)},
        )
        payload = {
            "error": "internal_server_error",
            "message": "Unexpected server error.",
            "path": str(request.url.path),
        }
        return JSONResponse(status_code=500, content=payload)
