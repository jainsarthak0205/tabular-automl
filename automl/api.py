"""FastAPI service for the tabular AutoML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .dataset import (
    load_bundled_classification,
    load_bundled_regression,
)
from .model import ModelConfig, TabularModel
from .training import train

_DEFAULT_MODEL_PATH = os.environ.get("AUTOML_MODEL_PATH", "model.pkl")

app = FastAPI(
    title="tabular-automl",
    version="0.1.0",
    description="Generic tabular AutoML: auto-detected feature types + gradient boosting.",
)

_model: Optional[TabularModel] = None


def _get_model() -> TabularModel:
    global _model
    if _model is None:
        path = Path(_DEFAULT_MODEL_PATH)
        if not path.exists():
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Model not found at {path}. Call POST /train first or set "
                    "AUTOML_MODEL_PATH and mount a pre-trained model."
                ),
            )
        _model = TabularModel.load(path)
    return _model


class TrainRequest(BaseModel):
    dataset: Literal["classification", "regression"] = "classification"
    test_size: float = Field(default=0.25, ge=0.05, le=0.5)
    n_estimators: int = Field(default=200, ge=10, le=1000)
    max_depth: int = Field(default=3, ge=1, le=10)
    learning_rate: float = Field(default=0.05, gt=0, le=1.0)
    seed: int = Field(default=0)
    save_to: Optional[str] = None


class PredictRequest(BaseModel):
    row: dict[str, Any] = Field(..., description="map of feature name to value")


class BatchPredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(..., min_length=1, max_length=512)


class PredictResponse(BaseModel):
    input: dict[str, Any]
    prediction: Any
    probabilities: Optional[dict[str, float]] = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> dict[str, object]:
    path = Path(_DEFAULT_MODEL_PATH)
    body: dict[str, object] = {"model_path": str(path)}
    if not path.exists():
        body["loaded"] = False
        return body
    model = _get_model()
    body["loaded"] = True
    body["task"] = model.task_
    body["columns"] = model.column_order
    if model.feature_types is not None:
        body["numeric"] = model.feature_types.numeric
        body["categorical"] = model.feature_types.categorical
    if model.classes_ is not None:
        body["classes"] = [str(c) for c in model.classes_]
    return body


@app.post("/train")
def train_endpoint(body: TrainRequest) -> dict[str, object]:
    global _model
    if body.dataset == "classification":
        X, y = load_bundled_classification()
    else:
        X, y = load_bundled_regression()
    config = ModelConfig(
        n_estimators=body.n_estimators,
        max_depth=body.max_depth,
        learning_rate=body.learning_rate,
        random_state=body.seed,
    )
    model, result = train(
        X, y, test_size=body.test_size, random_state=body.seed, config=config
    )
    path = Path(body.save_to) if body.save_to else Path(_DEFAULT_MODEL_PATH)
    model.save(path)
    _model = model
    return {
        "saved_to": str(path),
        "task": result.task,
        "metrics": result.metrics,
        "columns": model.column_order,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> PredictResponse:
    model = _get_model()
    pred = model.predict([body.row])[0]
    probs: Optional[dict[str, float]] = None
    if model.task_ == "classification":
        probs = model.predict_proba([body.row])[0]
    return PredictResponse(input=body.row, prediction=pred, probabilities=probs)


@app.post("/predict/batch")
def predict_batch(body: BatchPredictRequest) -> dict[str, list[PredictResponse]]:
    model = _get_model()
    preds = model.predict(body.rows)
    probas: list[Optional[dict[str, float]]]
    if model.task_ == "classification":
        probas = list(model.predict_proba(body.rows))
    else:
        probas = [None] * len(body.rows)
    results = [
        PredictResponse(input=row, prediction=pred, probabilities=proba)
        for row, pred, proba in zip(body.rows, preds, probas)
    ]
    return {"results": results}
