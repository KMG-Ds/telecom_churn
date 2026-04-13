"""Serving API smoke tests using httpx.ASGITransport."""

from __future__ import annotations

import anyio
import httpx

from telco_churn.serving.app import create_app


def _sample_row() -> dict:
    return {
        "gender": "Male",
        "senior_citizen": 0,
        "partner": "No",
        "dependents": "No",
        "tenure_months": 2,
        "phone_service": "Yes",
        "multiple_lines": "No",
        "internet_service": "DSL",
        "online_security": "Yes",
        "online_backup": "No",
        "device_protection": "No",
        "tech_support": "No",
        "streaming_tv": "No",
        "streaming_movies": "No",
        "contract": "Month-to-month",
        "paperless_billing": "Yes",
        "payment_method": "Electronic check",
        "monthly_charges": 53.85,
        "total_charges": 108.15,
    }


def test_serving_health_ready_predict_and_batch() -> None:
    async def _run() -> None:
        app = create_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/health")
            assert r.status_code == 200
            assert r.json()["status"] == "ok"

            r = await client.get("/ready")
            assert r.status_code == 200
            ready = r.json()
            assert ready["model_loaded"] is True

            payload = _sample_row()
            r = await client.post("/predict", json=payload)
            assert r.status_code == 200
            body = r.json()
            assert 0.0 <= body["churn_probability"] <= 1.0
            assert body["predicted_label"] in (0, 1)
            assert body["threshold_used"] > 0
            assert isinstance(body["model_name"], str)

            r = await client.post("/predict_batch", json={"rows": [payload, payload]})
            assert r.status_code == 200
            batch = r.json()
            assert len(batch["predictions"]) == 2

            bad = dict(payload)
            bad["unknown_feature"] = 1
            r = await client.post("/predict", json=bad)
            assert r.status_code == 422

    anyio.run(_run)
