# ML Prediction Platform

A full-stack **Machine Learning Prediction Platform** built with **FastAPI**, **scikit-learn**, **PostgreSQL**, and **React + TypeScript + Recharts**. It provides end-to-end tabular ML lifecycle management—training, cross-validation comparison, model registry promotion, real-time & batch inference with per-prediction local explanations, and statistical data drift monitoring (PSI & KS-test)—for two production-style use cases:

1. **Customer Churn Prediction** (*Binary Classification*): Predicts 90-day SaaS account churn probability from subscription, engagement, billing, and support signals.
2. **Quarterly Revenue Forecasting** (*Regression*): Forecasts next-quarter account revenue (USD) from historical MRR, active users, expansion intent, marketing spend, and seasonality.

---

## Architecture

```mermaid
flowchart LR
    UI["React + TypeScript + Recharts UI"] -->|/api/v1| API["FastAPI REST API"]
    API --> SVC["Registry & Inference Service"]
    SVC --> ML["scikit-learn ML Engine<br/>(CV, Calibration, Explainability, PSI/KS Drift)"]
    SVC --> PG[("PostgreSQL 17<br/>model_runs, model_versions,<br/>prediction_logs, drift_reports")]
    ML --> ART[("Joblib Model Artifacts<br/>& Reference Distributions")]
```

---

## Key Capabilities

- **Reproducible Training & Model Comparison**: Trains `scikit-learn` `Pipeline`s (`ColumnTransformer` with `StandardScaler` + `OneHotEncoder`) using stratified k-fold / k-fold cross-validation and holdout evaluation:
  - *Classification*: `LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier` evaluated on ROC-AUC, PR-AUC, F1, Precision, Recall, Brier Score, ROC curve, and probability calibration curve.
  - *Regression*: `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor` evaluated on R², RMSE, MAE, MAPE, and predicted-vs-actual diagnostics.
- **Model Registry & Stage Promotion**: Stores runs, metrics, permutation feature importances, and serialized `joblib` artifacts in PostgreSQL with one-click `staging` → `production` promotion (automatically archiving the previous production model).
- **Explainable Single & Batch Inference**: Computes per-prediction local feature contributions relative to the training baseline alongside latency logging, JSON/CSV batch scoring, and CSV history export.
- **Statistical Data Drift Monitoring**: Computes per-feature **Population Stability Index (PSI)** and **two-sample Kolmogorov–Smirnov (KS)** tests (numeric) / Total Variation Distance (categorical) with configurable warning (`≥ 0.10`) and critical (`≥ 0.25`) thresholds.

---

## Measured Benchmark Results (Seeded Run, n = 1,000, 5-Fold CV)

### Customer Churn Prediction (Classification)

| Version | Algorithm | Stage | Holdout ROC-AUC | 5-Fold CV ROC-AUC | PR-AUC | F1 | Brier Score |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v1-gradient-boosting` | Gradient Boosting | **Production** | **0.8229** | 0.8211 ± 0.020 | 0.5704 | 0.4058 | 0.1327 |
| `v1-logistic-regression` | Logistic Regression | Staging | 0.8160 | 0.8487 ± 0.038 | 0.6131 | 0.4928 | 0.1246 |
| `v1-random-forest` | Random Forest | Staging | 0.7990 | 0.8135 ± 0.022 | 0.5506 | 0.4483 | 0.1290 |

### Quarterly Revenue Forecasting (Regression)

| Version | Algorithm | Stage | Holdout R² | 5-Fold CV R² | RMSE (USD) | MAE (USD) | MAPE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v2-gradient-boosting` | Gradient Boosting | **Production** | **0.9584** | 0.9543 ± 0.005 | $11,054.24 | $8,461.73 | 6.95% |
| `v2-ridge` | Ridge Regression | Staging | 0.9498 | 0.9540 ± 0.007 | $12,141.76 | $8,805.39 | 10.75% |
| `v2-random-forest` | Random Forest | Staging | 0.9078 | 0.8928 ± 0.011 | $16,453.36 | $13,049.81 | 11.76% |

---

## Screenshots

### Overview & Model Registry
![Overview & Model Registry](docs/screenshots/01-overview-registry.png)

### Interactive Live Predictor & Local Explanations
![Live Predictor](docs/screenshots/02-live-predictor.png)

### Batch Scoring & CSV Export
![Batch Scoring](docs/screenshots/03-batch-scoring.png)

### Data Drift Monitor (PSI & KS-Test)
![Data Drift Monitor](docs/screenshots/04-drift-monitor.png)

---

## REST API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Database connectivity & health check |
| `GET` | `/api/v1/tasks` | Task specifications & feature schemas |
| `GET` | `/api/v1/overview` | Registry KPIs, production models, latest drift summary |
| `POST` | `/api/v1/models/train` | Train & cross-validate model candidates for a task |
| `GET` | `/api/v1/models` | List registered model versions (filter by task/stage) |
| `GET` | `/api/v1/models/{id}` | Full metrics, diagnostics, and feature importances |
| `POST` | `/api/v1/models/{id}/promote` | Promote model version to `production` |
| `POST` | `/api/v1/predictions/single` | Real-time prediction with local feature explanations |
| `POST` | `/api/v1/predictions/batch` | Batch JSON scoring |
| `POST` | `/api/v1/predictions/batch-csv` | Batch CSV upload scoring |
| `GET` | `/api/v1/predictions/export.csv` | Export logged predictions to CSV |
| `POST` | `/api/v1/drift/check` | Run PSI + KS-test drift analysis |
| `GET` | `/api/v1/drift/reports` | List historical drift reports |

---

## Quickstart (Local Development)

### 1. Backend & Database
```bash
cd backend
python3 -m venv ../.venv
../.venv/bin/pip install -r requirements-dev.txt

export DATABASE_URL="postgresql+psycopg://mlpred:mlpred_local_dev@localhost:5433/mlpred"
../.venv/bin/alembic upgrade head
../.venv/bin/python -m app.seed
../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8102
```

### 2. Frontend
```bash
cd frontend
npm ci
npm run dev
# Opens on http://127.0.0.1:5202 (proxies /api -> http://127.0.0.1:8102)
```

### 3. Tests & Quality Checks
```bash
# Backend unit & API tests (13 tests, 98.77% coverage)
cd backend
../.venv/bin/ruff check app tests
../.venv/bin/pytest --cov=app --cov-report=term-missing --cov-fail-under=90

# Frontend typecheck & production build
cd frontend
npm run lint && npm run build

# Playwright end-to-end tests (6 specs)
cd tests/e2e
npm ci
npx playwright test
```

---

## Honest Limitations

- **Synthetic Benchmark Data**: Training and drift-simulation datasets are generated deterministically with controlled feature interactions and noise rather than sourced from proprietary enterprise databases.
- **Container Packaging**: `Dockerfile.backend` and `Dockerfile.frontend` are provided as reference packaging templates and were not executed locally in this environment because Docker was not installed on the build host.
- **Single-Instance Artifact Store**: Serialized `joblib` model artifacts are written to local disk (`ARTIFACTS_DIR`) rather than an external object store (e.g., S3/GCS), and inference runs in-process on a single FastAPI instance.
