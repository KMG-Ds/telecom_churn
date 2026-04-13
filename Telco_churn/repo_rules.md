# Repository rules

## Code organization
- **`src/` is canonical.** Training, preprocessing, evaluation, and inference helpers live in `src/telco_churn/`, not only in notebooks.
- **Notebooks** are for exploration and communication; copy finalized logic into `src/` before counting a feature “done.”
- **Scripts** at repo root or `scripts/` should be thin CLIs that call `src/` functions.

## Configuration
- **Config-driven defaults:** data path, artifact path, target column, excluded feature columns, random seed, and split ratios belong in `configs/default.yaml` (or env overrides for secrets only—this project should need no secrets for local demo).
- Avoid hard-coded absolute paths; use paths relative to repo root or configurable base directory.

## Naming and style
- **Python:** PEP 8, `snake_case` for functions and modules; package name `telco_churn` or agreed single name consistently.
- **Data columns:** define an explicit mapping from raw Excel headers (with spaces) to internal snake_case once; use internal names in Pydantic and API.
- **Artifacts:** clear filenames (`churn_model.joblib`, `metrics.json`); version via git commit hash in metrics or README, not duplicate copies.

## API and types
- **Pydantic** (or equivalent) validates all served inputs; training feature order matches inference.
- Breaking API or schema changes require updating README and acceptance checks.

## Quality bar (practical)
- At least **smoke tests** for: column set after clean, API health, one fixed-input prediction.
- No silent fallback that masks missing columns in production predict path (fail loud).

## Git
- Ignore `venv`, caches, large generated data, and model binaries if policy prefers Git LFS; otherwise small joblib is acceptable for a portfolio repo—document choice in README.

## Scope discipline
- Prefer one solid pipeline and one served model over multiple unfinished experiments.
- Add complexity (Docker, drift detectors, experiment tracking) only when a phase deliverable explicitly calls for it.
