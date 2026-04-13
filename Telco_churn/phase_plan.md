# Phase plan

Follow this order: **structure → data pipeline → modeling → serving → monitoring → polish**.

---

## Phase 0 — Structure
**Goal:** Runnable skeleton with `src/`, dependencies, and config entry points.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 0.1 | Add `pyproject.toml` or `requirements.txt` with pinned ranges for pandas, scikit-learn, fastapi, uvicorn, streamlit, pydantic, PyYAML (or similar). | Dependency files |
| 0.2 | Create `src/telco_churn/` package with `__init__.py` and subpackages: `config`, `data`, `features`, `models`, `serving`, `monitoring` (empty modules OK). | Package layout |
| 0.3 | Add `configs/default.yaml` (paths, target column name, excluded columns, random seed, split ratios). | Config file |
| 0.4 | Add `.gitignore` (venv, `__pycache__`, artifacts, `.env`). | Hygiene |

---

## Phase 1 — Data pipeline
**Goal:** Load Excel, clean types, enforce column policy, reproducible splits.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 1.1 | Implement `load_raw()` reading `Telco_customer_churn.xlsx` and normalizing column names. | `src/.../data/load.py` |
| 1.2 | Implement `clean()` (numeric coercion, missing handling for charges/tenure). | `src/.../data/clean.py` |
| 1.3 | Centralize `EXCLUDED_COLUMNS` + target name from config. | Config-driven exclusions |
| 1.4 | `make_splits()` stratified train/val/test with fixed seed; optional save split indices. | `src/.../data/split.py` |
| 1.5 | EDA notebook **optional**; any reusable plot/stats code moves to `src/` or scripts. | Notebook is exploratory only |

---

## Phase 2 — Modeling
**Goal:** Baseline + one strong linear or tree model; metrics and saved artifact.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 2.1 | Build sklearn `Pipeline` (preprocess: OHE / scaling as needed + classifier). | `src/.../features/build_pipeline.py` |
| 2.2 | Train script CLI or `python -m` entry reading config; write `models/artifact.joblib` (or pickle) + `metrics.json`. | Train path |
| 2.3 | Report ROC-AUC, PR-AUC, precision/recall/F1 at a chosen threshold; note class balance. | `metrics.json` + short log |
| 2.4 | Optional: threshold tuned on validation set; save alongside artifact. | Config or sidecar JSON |

---

## Phase 3 — Serving (FastAPI)
**Goal:** REST API loads artifact once, validates input, returns probability.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 3.1 | Pydantic request/response models aligned with training feature names (after renaming). | `src/.../serving/schemas.py` |
| 3.2 | FastAPI app: `POST /predict`, health endpoint, load model at startup. | `src/.../serving/app.py` |
| 3.3 | `uvicorn` run instructions in README. | Docs |

---

## Phase 4 — Monitoring hooks
**Goal:** Minimal observability, easy to extend.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 4.1 | Structured log line per prediction (timestamp, optional request id, latency ms—no raw PII if avoidable). | Logging helper |
| 4.2 | In-memory or Prometheus-style counter placeholder (e.g. `/metrics` stub or comment hook). | `src/.../monitoring/metrics.py` |
| 4.3 | Optional batch `predict` script writing predictions + timestamp for drift demos later. | Script under `scripts/` |

---

## Phase 5 — Polish (Streamlit + docs)
**Goal:** Demo UI and portfolio readability.

| Task | Description | Deliverable |
|------|-------------|-------------|
| 5.1 | Streamlit app: upload or sample rows, call local API or load model directly (pick one pattern; prefer shared `src` predict function). | `streamlit_app.py` or `src/.../dashboard/` |
| 5.2 | README: setup, train, run API, run Streamlit, config overview. | `README.md` |
| 5.3 | Short “decisions” section: target, excluded columns, metrics. | README or `docs/` one-pager optional |

---

## Dependency diagram (high level)

```mermaid
flowchart LR
  config[config_yaml] --> data[data_pipeline]
  data --> train[modeling]
  train --> artifact[model_artifact]
  artifact --> api[fastapi]
  artifact --> ui[streamlit]
  api --> mon[monitoring_hooks]
```
