# Student Performance Prediction — End-to-End MLOps

An end-to-end MLOps pipeline built with **Scikit-learn**, **MLflow**, **FastAPI**, **Docker**, and **GitHub Actions CI/CD**.

## MLOps Workflow

```text
Data Generation / Ingestion (src/data.py)
        │
        ▼
Model Training & Comparison (Ridge, RandomForest, GradientBoosting)
        │
        ▼
MLflow Experiment Tracking (Parameters, RMSE, MAE, R², Model Artifacts)
        │
        ▼
FastAPI Serving (/health, /api/v1/predict, /api/v1/model/info)
        │
        ▼
Docker Containerization + GitHub Actions CI/CD (.github/workflows/ci-cd.yml)
```

## Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt

# 1. Train & log experiments to MLflow
python -m src.train

# 2. Run automated tests
pytest -v

# 3. Start FastAPI server
uvicorn app.main:app --reload
```

View MLflow UI locally:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Docker

```bash
docker compose up --build
```

## API Example

`POST /api/v1/predict`

```json
{
  "hours_studied": 7.5,
  "attendance_pct": 92.0,
  "previous_scores": 84.0,
  "sleep_hours": 7.5,
  "extracurricular": "Yes",
  "tutoring_sessions": 2
}
```
