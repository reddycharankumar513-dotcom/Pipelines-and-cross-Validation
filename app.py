"""FastAPI deployment service for the leak-free customer churn pipeline."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    train_and_evaluate,
)


def _get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def _get_metrics_path() -> Path:
    return Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH)))


def _load_or_train_artifacts() -> tuple[Any, dict[str, Any] | None]:
    model_path = _get_model_path()
    metrics_path = _get_metrics_path()

    if model_path.exists():
        model = joblib.load(model_path)
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else None
        )
        return model, metrics

    result = train_and_evaluate(csv_path=DEFAULT_DATA_PATH)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipeline, model_path)
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")
    return result.pipeline, result.metrics


@asynccontextmanager
async def lifespan(application: FastAPI):
    model, metrics = _load_or_train_artifacts()
    application.state.model = model
    application.state.metrics = metrics
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Leak-free scikit-learn preprocessing and classification pipeline service.",
    version="1.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    """Input features matching the training schema."""

    age: int = Field(..., ge=0, le=120, examples=[40])
    income: float = Field(..., ge=0, examples=[57746.0])
    tenure_years: int = Field(..., ge=0, le=100, examples=[4])
    monthly_spend: float = Field(..., ge=0, examples=[64.77])
    support_calls: int = Field(..., ge=0, examples=[2])
    gender: str = Field(..., min_length=1, examples=["Female"])
    plan: str = Field(..., min_length=1, examples=["Basic"])
    contract: str = Field(..., min_length=1, examples=["Month-to-month"])


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    churn_label: str


class BatchPredictionRequest(BaseModel):
    records: list[CustomerFeatures] = Field(..., min_length=1)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


def _predict_records(records: list[CustomerFeatures]) -> list[PredictionResponse]:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    frame = pd.DataFrame([record.model_dump() for record in records], columns=list(FEATURE_COLUMNS))
    preds = model.predict(frame)
    probas = model.predict_proba(frame)[:, 1]

    return [
        PredictionResponse(
            churn_prediction=int(pred),
            churn_probability=round(float(prob), 6),
            churn_label="churn" if int(pred) == 1 else "no_churn",
        )
        for pred, prob in zip(preds, probas)
    ]


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and readiness check."""
    model_loaded = getattr(app.state, "model", None) is not None
    return {"status": "ok" if model_loaded else "loading", "model_loaded": model_loaded}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return cross-validation and held-out test metrics for the loaded model."""
    metrics = getattr(app.state, "metrics", None)
    if metrics is None:
        raise HTTPException(status_code=404, detail="Metrics artifact not available.")
    return metrics


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    """Predict churn probability and binary class for a single customer."""
    return _predict_records([customer])[0]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Predict churn probabilities and classes for a batch of customers."""
    return BatchPredictionResponse(predictions=_predict_records(payload.records))
