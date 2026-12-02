"""FastAPI deployment service for the leak-free customer churn pipeline."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    train_and_evaluate,
)

_MODEL_LOCK = threading.Lock()


def _get_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def _get_metrics_path() -> Path:
    return Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH)))


def _tmp_cache_paths() -> tuple[Path, Path]:
    tmp_dir = Path(tempfile.gettempdir()) / "churn_artifacts"
    return tmp_dir / "churn_pipeline.joblib", tmp_dir / "metrics.json"


def _try_load_existing(model_path: Path, metrics_path: Path) -> tuple[Any, dict[str, Any] | None] | None:
    if not model_path.exists():
        return None
    try:
        model = joblib.load(model_path)
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else None
        )
        return model, metrics
    except Exception:
        return None


def _try_persist_artifacts(model: Any, metrics: dict[str, Any], model_path: Path, metrics_path: Path) -> None:
    tmp_model_path, tmp_metrics_path = _tmp_cache_paths()
    candidates = [(model_path, metrics_path)]
    if model_path != tmp_model_path:
        candidates.append((tmp_model_path, tmp_metrics_path))

    for target_model, target_metrics in candidates:
        try:
            target_model.parent.mkdir(parents=True, exist_ok=True)
            target_metrics.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, target_model)
            target_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            return
        except OSError:
            continue


def _load_or_train_artifacts() -> tuple[Any, dict[str, Any]]:
    model_path = _get_model_path()
    metrics_path = _get_metrics_path()
    tmp_model_path, tmp_metrics_path = _tmp_cache_paths()

    for candidate_model, candidate_metrics in (
        (model_path, metrics_path),
        (tmp_model_path, tmp_metrics_path),
    ):
        loaded = _try_load_existing(candidate_model, candidate_metrics)
        if loaded is not None and loaded[1] is not None:
            return loaded[0], loaded[1]

    result = train_and_evaluate(csv_path=DEFAULT_DATA_PATH)
    _try_persist_artifacts(result.pipeline, result.metrics, model_path, metrics_path)
    return result.pipeline, result.metrics


def _ensure_artifacts(application: FastAPI) -> tuple[Any, dict[str, Any]]:
    model = getattr(application.state, "model", None)
    metrics = getattr(application.state, "metrics", None)
    if model is not None and metrics is not None:
        return model, metrics

    with _MODEL_LOCK:
        model = getattr(application.state, "model", None)
        metrics = getattr(application.state, "metrics", None)
        if model is None or metrics is None:
            model, metrics = _load_or_train_artifacts()
            application.state.model = model
            application.state.metrics = metrics
        return model, metrics


@asynccontextmanager
async def lifespan(application: FastAPI):
    _ensure_artifacts(application)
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
    model, _ = _ensure_artifacts(app)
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


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    """Interactive browser UI and deployment summary."""
    _, metrics = _ensure_artifacts(app)
    cv_acc = f"{metrics['cv_mean_accuracy']:.4f}"
    cv_auc = f"{metrics['cv_mean_roc_auc']:.4f}"
    test_acc = f"{metrics['test_accuracy']:.4f}"
    test_auc = f"{metrics['test_roc_auc']:.4f}"

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Customer Churn Prediction — Leak-Free ML Pipeline</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
    body {{ max-width: 780px; margin: 2rem auto; padding: 0 1rem; line-height: 1.5; }}
    h1 {{ margin-bottom: 0.25rem; }}
    .sub {{ color: #666; margin-top: 0; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 1.25rem 0; }}
    .card {{ border: 1px solid #d0d7de; border-radius: 8px; padding: 0.75rem 1rem; }}
    .card small {{ display: block; color: #666; }}
    .card strong {{ font-size: 1.35rem; }}
    form {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.75rem; border: 1px solid #d0d7de; border-radius: 8px; padding: 1rem; }}
    label {{ display: flex; flex-direction: column; font-size: 0.9rem; gap: 0.25rem; }}
    input, select {{ padding: 0.45rem; border: 1px solid #bbb; border-radius: 6px; font-size: 0.95rem; }}
    button {{ grid-column: 1 / -1; padding: 0.65rem 1rem; border: 0; border-radius: 6px; background: #2563eb; color: #fff; font-size: 1rem; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
    pre {{ background: rgba(127,127,127,0.12); padding: 0.85rem; border-radius: 8px; overflow-x: auto; }}
    .links {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
  </style>
</head>
<body>
  <h1>Leak-Free Customer Churn Pipeline</h1>
  <p class="sub">ColumnTransformer + LogisticRegression with 5-Fold Stratified Cross-Validation</p>

  <div class="links">
    <a href="/docs">Swagger API Docs (/docs)</a>
    <a href="/health">Health (/health)</a>
    <a href="/metrics">Metrics (/metrics)</a>
  </div>

  <div class="cards">
    <div class="card"><small>Mean CV Accuracy</small><strong>{cv_acc}</strong></div>
    <div class="card"><small>Mean CV ROC-AUC</small><strong>{cv_auc}</strong></div>
    <div class="card"><small>Test Accuracy</small><strong>{test_acc}</strong></div>
    <div class="card"><small>Test ROC-AUC</small><strong>{test_auc}</strong></div>
  </div>

  <h2>Try a Prediction</h2>
  <form id="predict-form">
    <label>Age <input type="number" name="age" value="52" min="0" max="120" required /></label>
    <label>Income <input type="number" name="income" value="50464" min="0" step="0.01" required /></label>
    <label>Tenure (years) <input type="number" name="tenure_years" value="8" min="0" max="100" required /></label>
    <label>Monthly Spend <input type="number" name="monthly_spend" value="58.04" min="0" step="0.01" required /></label>
    <label>Support Calls <input type="number" name="support_calls" value="1" min="0" required /></label>
    <label>Gender
      <select name="gender">
        <option value="Male" selected>Male</option>
        <option value="Female">Female</option>
      </select>
    </label>
    <label>Plan
      <select name="plan">
        <option value="Basic">Basic</option>
        <option value="Standard" selected>Standard</option>
        <option value="Premium">Premium</option>
      </select>
    </label>
    <label>Contract
      <select name="contract">
        <option value="Month-to-month" selected>Month-to-month</option>
        <option value="One year">One year</option>
        <option value="Two year">Two year</option>
      </select>
    </label>
    <button type="submit">Predict Churn</button>
  </form>

  <h3>Prediction Result</h3>
  <pre id="result">Submit the form to call POST /predict</pre>

  <script>
    document.getElementById("predict-form").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const fd = new FormData(e.target);
      const payload = {{
        age: Number(fd.get("age")),
        income: Number(fd.get("income")),
        tenure_years: Number(fd.get("tenure_years")),
        monthly_spend: Number(fd.get("monthly_spend")),
        support_calls: Number(fd.get("support_calls")),
        gender: fd.get("gender"),
        plan: fd.get("plan"),
        contract: fd.get("contract")
      }};
      const res = await fetch("/predict", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify(payload)
      }});
      const data = await res.json();
      document.getElementById("result").textContent = JSON.stringify(data, null, 2);
    }});
  </script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and readiness check."""
    model, _ = _ensure_artifacts(app)
    model_loaded = model is not None
    return {"status": "ok" if model_loaded else "loading", "model_loaded": model_loaded}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return cross-validation and held-out test metrics for the loaded model."""
    _, metrics = _ensure_artifacts(app)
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
