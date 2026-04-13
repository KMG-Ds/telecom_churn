# Project brief: Telco customer churn

## Purpose
Build a small, production-style portfolio project: train a churn classifier on the in-repo IBM Telco–style dataset, expose predictions via **FastAPI**, explore results in **Streamlit**, and add **lightweight monitoring hooks** (logging/metrics placeholders)—without overengineering.

## Data
- **Primary file:** `Telco_customer_churn.xlsx` (repository root).
- **Unit of analysis:** One row per customer (`CustomerID`).
- **Target:** `Churn Value` (binary). Use `Churn Label` only for display, not as a model feature.

## Modeling goal
Binary classification: estimate probability of churn from pre-churn customer attributes. Favor interpretability and a clear train/serve contract over chasing leaderboard scores.

## Non-goals
- Multi-tenant SaaS, Kubernetes, or full MLOps platform.
- Heavy feature stores or online training loops.
- Notebooks as the only home for training or inference logic.

## Leakage and column policy
**Exclude from features** (document in README and config): `Churn Label`, `Churn Value`, `Churn Score`, `Churn Reason`. **Exclude by default** unless validated: `CLTV`. **Drop** `CustomerID` from features. **Review** `Count`, `Country` for constants; **avoid** redundant `Lat Long` if `Latitude`/`Longitude` are kept.

## Success criteria (summary)
Reproducible training, held-out metrics (including imbalance-aware scores), versioned artifact, REST API + Streamlit that consume the same `src/` inference path, and documented run instructions.

## Implementation order
1. Repository structure and config  
2. Data loading, cleaning, and feature pipeline  
3. Modeling, evaluation, artifact export  
4. FastAPI serving  
5. Monitoring hooks  
6. Streamlit dashboard and polish  
