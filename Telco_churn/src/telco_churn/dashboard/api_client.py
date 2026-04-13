"""HTTP client helpers for calling the FastAPI serving layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ApiStatus:
    base_url: str
    health_ok: bool
    ready_ok: bool
    ready_payload: dict[str, Any] | None
    error: str | None = None


class ServingApiClient:
    """Thin sync client for Streamlit interactions."""

    def __init__(self, base_url: str, timeout_seconds: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def status(self) -> ApiStatus:
        try:
            with httpx.Client(timeout=self.timeout_seconds) as c:
                health = c.get(self._url("/health"))
                ready = c.get(self._url("/ready"))
            health_ok = health.status_code == 200
            ready_ok = ready.status_code == 200 and ready.json().get("model_loaded") is True
            return ApiStatus(
                base_url=self.base_url,
                health_ok=health_ok,
                ready_ok=ready_ok,
                ready_payload=(ready.json() if ready_ok else None),
            )
        except Exception as exc:  # noqa: BLE001
            return ApiStatus(
                base_url=self.base_url,
                health_ok=False,
                ready_ok=False,
                ready_payload=None,
                error=str(exc),
            )

    def predict_one(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout_seconds) as c:
            r = c.post(self._url("/predict"), json=payload)
        if r.status_code >= 400:
            raise RuntimeError(f"/predict failed ({r.status_code}): {r.text}")
        return r.json()

    def predict_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with httpx.Client(timeout=max(self.timeout_seconds, 60.0)) as c:
            r = c.post(self._url("/predict_batch"), json={"rows": rows})
        if r.status_code >= 400:
            raise RuntimeError(f"/predict_batch failed ({r.status_code}): {r.text}")
        body = r.json()
        return list(body.get("predictions", []))
