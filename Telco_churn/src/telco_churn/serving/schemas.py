"""Pydantic request/response models with internal feature names.

Example predict request payload:
{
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
  "total_charges": 108.15
}
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gender: str
    senior_citizen: int = Field(ge=0, le=1)
    partner: str
    dependents: str
    tenure_months: int = Field(ge=0)
    phone_service: str
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    contract: str
    paperless_billing: str
    payment_method: str
    monthly_charges: float = Field(ge=0)
    total_charges: float = Field(ge=0)


class PredictBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[PredictRequest] = Field(min_length=1)


class PredictionResult(BaseModel):
    churn_probability: float
    predicted_label: int
    threshold_used: float
    model_name: str
    model_version: str | None = None


class PredictBatchResponse(BaseModel):
    predictions: list[PredictionResult]


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
