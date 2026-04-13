# Telco Churn Prediction (Production-Style Portfolio Project)

End-to-end churn prediction project on IBM Telco data with a production-style stack:
- reusable `src/` ML/data code
- model training + artifact generation
- FastAPI serving (`/health`, `/ready`, `/predict`, `/predict_batch`)
- premium Next.js frontend (Tailwind + shadcn-style components)

## Architecture

- **Backend**: Python package in `src/telco_churn/`
- **Model serving**: FastAPI app in `src/telco_churn/serving/app.py`
- **Frontend (primary UI)**: Next.js app in `frontend/`
- **Artifacts**: `artifacts/churn_model.joblib`, `artifacts/metrics.json`

## How to run locally

### 1) Backend setup

```bash
pip install -e .
```

### 2) Train / refresh model artifact

```bash
python -m telco_churn.models.train
```

### 3) Start FastAPI

```bash
uvicorn telco_churn.serving.app:app --host 0.0.0.0 --port 8000
```

### 4) Start frontend (new terminal)

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:3000` and calls FastAPI at `http://localhost:8000`.

If needed, override API URL:

```bash
set NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

## Demo flow

1) Open `http://localhost:3000`
2) Use **Single Prediction** to score one customer
3) Use **Batch Analysis** to upload CSV/XLSX
4) Review KPI cards + charts (distribution, risk, segments)
5) Download enriched predictions

## Project highlights

- **Business-friendly final schema** (no geo/location input burden)
- **Leakage-safe training policy** enforced centrally in config
- **Train/serve alignment** through a shared artifact pipeline
- **Balanced model selection** across ROC-AUC, PR-AUC, precision, recall, F1
- **Portfolio-grade product UI** on top of existing ML API

## API quick check

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender":"Male",
    "senior_citizen":0,
    "partner":"No",
    "dependents":"No",
    "tenure_months":2,
    "phone_service":"Yes",
    "multiple_lines":"No",
    "internet_service":"DSL",
    "online_security":"Yes",
    "online_backup":"No",
    "device_protection":"No",
    "tech_support":"No",
    "streaming_tv":"No",
    "streaming_movies":"No",
    "contract":"Month-to-month",
    "paperless_billing":"Yes",
    "payment_method":"Electronic check",
    "monthly_charges":53.85,
    "total_charges":108.15
  }'
```
