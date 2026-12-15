from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd

from .schemas import PredictionResponse, StudentFeatures

MODEL_PATH = Path("artifacts/model.joblib")
METRICS_PATH = Path("artifacts/metrics.json")

_model = None
_metrics: Dict[str, object] = {}


def load_artifacts() -> None:
    global _model, _metrics
    if MODEL_PATH.exists():
        _model = joblib.load(MODEL_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            _metrics = json.load(f)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Student Performance Prediction — MLOps API",
    description="Scikit-learn + MLflow + FastAPI + Docker + GitHub Actions CI/CD",
    version="1.0.0",
    lifespan=lifespan,
)


def _classify_band(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Average"
    return "Needs Support"


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": _model is not None,
        "model_version": _metrics.get("version", "untrained"),
    }


@app.get("/api/v1/model/info")
def model_info():
    if not _metrics:
        raise HTTPException(status_code=404, detail="Model metrics not found. Run training first.")
    return _metrics


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_performance(payload: StudentFeatures):
    if _model is None:
        load_artifacts()
    if _model is None:
        raise HTTPException(status_code=503, detail="Model artifact not loaded. Run `python -m src.train`.")

    row = pd.DataFrame([payload.model_dump()])
    raw_pred = float(_model.predict(row)[0])
    clipped = round(float(np.clip(raw_pred, 0.0, 100.0)), 2)

    return PredictionResponse(
        predicted_performance_index=clipped,
        performance_band=_classify_band(clipped),
        model_name=str(_metrics.get("model_name", "sklearn-pipeline")),
        model_version=str(_metrics.get("version", "1.0.0")),
    )
