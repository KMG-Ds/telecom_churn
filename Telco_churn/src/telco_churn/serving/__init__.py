"""FastAPI serving package for churn inference."""

from telco_churn.serving.app import app, create_app

__all__ = ["app", "create_app"]
