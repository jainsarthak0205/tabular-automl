"""FastAPI tests for the tabular AutoML."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from automl import api as api_module


@pytest.fixture
def client(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(api_module, "_model", None)
    monkeypatch.setattr(api_module, "_DEFAULT_MODEL_PATH", str(tmp_path / "m.pkl"))
    return TestClient(api_module.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_info_before_training(client):
    body = client.get("/info").json()
    assert body["loaded"] is False


def test_predict_without_model_returns_409(client):
    r = client.post("/predict", json={"row": {"a": 1}})
    assert r.status_code == 409


def test_train_classification_then_predict(client):
    r = client.post("/train", json={"dataset": "classification", "seed": 0})
    assert r.status_code == 200
    body = r.json()
    assert body["task"] == "classification"
    assert body["metrics"]["accuracy"] > 0.85

    r = client.post(
        "/predict",
        json={
            "row": {
                "age": 40,
                "income": 65000,
                "city": "boston",
                "education": "masters",
                "owns_car": "yes",
            }
        },
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["prediction"] == 1
    assert payload["probabilities"] is not None
    assert set(payload["probabilities"].keys()) == {"0", "1"}


def test_train_regression_then_predict(client):
    r = client.post(
        "/train",
        json={"dataset": "regression", "seed": 0, "n_estimators": 50},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["task"] == "regression"
    assert body["metrics"]["r2"] > 0.8

    r = client.post(
        "/predict",
        json={
            "row": {
                "square_feet": 2000,
                "bedrooms": 3,
                "bathrooms": 2,
                "age_years": 5,
                "neighborhood": "suburb",
                "has_garage": "yes",
            }
        },
    )
    assert r.status_code == 200
    payload = r.json()
    assert isinstance(payload["prediction"], (int, float))
    assert payload["probabilities"] is None


def test_predict_batch_classification(client):
    client.post("/train", json={"dataset": "classification", "seed": 0})
    r = client.post(
        "/predict/batch",
        json={
            "rows": [
                {
                    "age": 40,
                    "income": 65000,
                    "city": "boston",
                    "education": "masters",
                    "owns_car": "yes",
                },
                {
                    "age": 22,
                    "income": 28000,
                    "city": "seattle",
                    "education": "highschool",
                    "owns_car": "no",
                },
            ]
        },
    )
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 2
    assert results[0]["prediction"] == 1
    assert results[1]["prediction"] == 0


def test_info_after_train_classification(client):
    client.post("/train", json={"dataset": "classification", "seed": 0})
    body = client.get("/info").json()
    assert body["loaded"] is True
    assert body["task"] == "classification"
    assert "city" in body["categorical"]
    assert "age" in body["numeric"]


def test_info_after_train_regression(client):
    client.post("/train", json={"dataset": "regression", "seed": 0, "n_estimators": 50})
    body = client.get("/info").json()
    assert body["task"] == "regression"
    assert "classes" not in body or body.get("classes") is None
