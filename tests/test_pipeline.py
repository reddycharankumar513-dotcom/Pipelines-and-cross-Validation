"""Tests for the leak-free ML pipeline, training CLI, and FastAPI deployment."""

from __future__ import annotations

import errno
import json
from pathlib import Path

from fastapi.testclient import TestClient

import app as app_module
from app import app
from src.pipeline import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    NUMERIC_FEATURES,
    build_pipeline,
    train_and_evaluate,
)
from train import save_training_outputs


def test_pipeline_structure() -> None:
    pipeline = build_pipeline()
    assert list(pipeline.named_steps.keys()) == ["preprocessing", "classifier"]
    preprocessor = pipeline.named_steps["preprocessing"]
    transformer_names = [name for name, _, _ in preprocessor.transformers]
    assert transformer_names == ["numeric", "categorical"]
    assert preprocessor.transformers[0][2] == list(NUMERIC_FEATURES)
    assert preprocessor.transformers[1][2] == list(CATEGORICAL_FEATURES)


def test_train_and_evaluate_reproducible() -> None:
    res1 = train_and_evaluate(csv_path=DEFAULT_DATA_PATH)
    res2 = train_and_evaluate(csv_path=DEFAULT_DATA_PATH)

    assert res1.metrics["dataset_rows"] == 600
    assert res1.metrics["train_rows"] == 480
    assert res1.metrics["test_rows"] == 120
    assert len(res1.metrics["cv_folds"]) == 5
    assert res1.metrics["cv_mean_accuracy"] == res2.metrics["cv_mean_accuracy"]
    assert res1.metrics["test_accuracy"] == res2.metrics["test_accuracy"]
    assert 0.5 < res1.metrics["test_roc_auc"] <= 1.0


def test_save_training_outputs(tmp_path: Path) -> None:
    model_path = tmp_path / "churn_pipeline.joblib"
    metrics_path = tmp_path / "metrics.json"

    metrics = save_training_outputs(
        data_path=DEFAULT_DATA_PATH,
        model_path=model_path,
        metrics_path=metrics_path,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    loaded_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded_metrics["test_accuracy"] == metrics["test_accuracy"]


def test_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    model_path = tmp_path / "churn_pipeline.joblib"
    metrics_path = tmp_path / "metrics.json"
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METRICS_PATH", str(metrics_path))
    app.state.model = None
    app.state.metrics = None

    sample_customer = {
        "age": 52,
        "income": 50464.0,
        "tenure_years": 8,
        "monthly_spend": 58.04,
        "support_calls": 1,
        "gender": "Male",
        "plan": "Standard",
        "contract": "Month-to-month",
    }

    with TestClient(app) as client:
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert "Leak-Free Customer Churn Pipeline" in home_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "ok", "model_loaded": True}

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "test_accuracy" in metrics_resp.json()

        pred_resp = client.post("/predict", json=sample_customer)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["churn_prediction"] in (0, 1)
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["churn_label"] in ("churn", "no_churn")

        batch_resp = client.post(
            "/predict/batch",
            json={"records": [sample_customer, {**sample_customer, "plan": "UnseenTier"}]},
        )
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()["predictions"]) == 2

        bad_resp = client.post("/predict", json={**sample_customer, "age": -5})
        assert bad_resp.status_code == 422


def test_readonly_filesystem_and_lazy_load(tmp_path: Path, monkeypatch) -> None:
    """Ensure serverless cold starts never crash if disk writes fail or lifespan is skipped."""
    ro_dir = tmp_path / "readonly"
    monkeypatch.setenv("MODEL_PATH", str(ro_dir / "churn_pipeline.joblib"))
    monkeypatch.setenv("METRICS_PATH", str(ro_dir / "metrics.json"))
    monkeypatch.setattr(
        app_module,
        "_tmp_cache_paths",
        lambda: (ro_dir / "tmp_model.joblib", ro_dir / "tmp_metrics.json"),
    )

    def fail_mkdir(self, *args, **kwargs):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(Path, "mkdir", fail_mkdir)
    app.state.model = None
    app.state.metrics = None

    # TestClient without `with` skips lifespan, simulating serverless adapters without lifespan.
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert "test_accuracy" in client.get("/metrics").json()
