# Frontend (Next.js)

Premium portfolio UI for churn prediction, connected to FastAPI.

## Run

```bash
npm install
npm run dev
```

Default API base URL:

- `http://localhost:8000`

Override with:

```bash
set NEXT_PUBLIC_API_BASE_URL=http://localhost:8000
```

## Backend dependency

The frontend expects these endpoints to be available:

- `GET /health`
- `GET /ready`
- `POST /predict`
- `POST /predict_batch`
