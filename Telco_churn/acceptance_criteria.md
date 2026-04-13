# Acceptance criteria

## Global
- [ ] All phases in `phase_plan.md` have a clear owner artifact (file or command).
- [ ] **Implementation order** respected: structure → data → modeling → serving → monitoring → polish.
- [ ] Reusable logic lives under `src/`; notebooks do not hold exclusive training or inference code.
- [ ] Important behavior is **config-driven** (paths, target name, excluded columns, seeds, split ratios).

## Phase 0 — Structure
- [ ] `src/telco_churn` importable; `configs/default.yaml` exists and is loaded by at least one module.
- [ ] Fresh clone + venv + `pip install` runs without manual path hacks.

## Phase 1 — Data pipeline
- [ ] Loading the in-repo xlsx reproduces expected row count (~7k) and 33 columns after rename mapping documented.
- [ ] Target column is `Churn Value`; excluded columns include leakage fields listed in `project_brief.md`.
- [ ] Stratified splits yield stable churn rate across splits (within sampling noise).

## Phase 2 — Modeling
- [ ] Training command produces a persisted artifact and `metrics.json` with ROC-AUC and PR-AUC (and primary threshold metrics).
- [ ] Random seed in config fixes repeatable metrics on the same data revision.

## Phase 3 — Serving
- [ ] `GET /health` returns OK when model loaded.
- [ ] `POST /predict` accepts a JSON payload matching documented schema and returns a churn probability in [0, 1].
- [ ] Invalid/missing features return 422 with readable validation errors.

## Phase 4 — Monitoring
- [ ] Each prediction request emits a structured log line (level INFO) with latency.
- [ ] Code includes a documented extension point for metrics (e.g. counter increment or `/metrics` placeholder).

## Phase 5 — Polish
- [ ] Streamlit app runs and shows prediction for at least one sample row without manual notebook steps.
- [ ] README documents end-to-end flow in fewer than ~15 command lines total.
