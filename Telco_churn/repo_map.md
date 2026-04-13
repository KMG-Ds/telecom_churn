# Repository map (target layout)

## Root
- `Telco_customer_churn.xlsx` — source data (read-only in pipeline).
- `project_brief.md`, `phase_plan.md`, `repo_map.md`, `acceptance_criteria.md`, `repo_rules.md` — planning and standards.
- `README.md` — how to install, train, serve, and launch UI.
- `pyproject.toml` / `requirements.txt` — dependencies.
- `configs/default.yaml` — paths, target, exclusions, seeds, split ratios.

## `src/telco_churn/`
- `config/` — load YAML/env; typed settings object optional.
- `data/` — load, clean, split; no training logic.
- `features/` — column lists, preprocessing, sklearn ColumnTransformer / Pipeline assembly.
- `models/` — train, evaluate, save/load artifact helpers.
- `serving/` — FastAPI app, Pydantic schemas, dependency injection for model.
- `monitoring/` — logging format, metric counters, stubs for future Prometheus.

## Generated / local (gitignored)
- `models/` or `artifacts/` — `artifact.joblib`, `metrics.json`, preprocessor if separate.
- `data/processed/` — optional parquet/csv caches.
- `.venv/` — virtual environment.

## Optional
- `notebooks/` — EDA only; no exclusive logic.
- `scripts/` — one-off train/predict/smoke-test shell entrypoints.
- `tests/` — smoke tests for data schema, API health, one golden prediction.

## Streamlit
- Single file at root (e.g. `streamlit_app.py`) **or** thin wrapper under `src/.../dashboard/` importing shared predict utilities.
