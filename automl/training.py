"""Training + evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .model import ModelConfig, TabularModel


@dataclass
class TrainResult:
    task: str
    metrics: dict[str, float]
    report: str
    feature_importance: dict[str, float] | None = None


def evaluate(model: TabularModel, X: pd.DataFrame, y: pd.Series) -> TrainResult:
    if model.task_ == "classification":
        preds = model.predict(X)
        metrics: dict[str, float] = {"accuracy": float(accuracy_score(y, preds))}
        if model.classes_ is not None and len(model.classes_) == 2:
            # binary AUC if predict_proba available
            try:
                proba_rows = model.predict_proba(X)
                positive = str(model.classes_[1])
                positive_scores = [r[positive] for r in proba_rows]
                metrics["roc_auc"] = float(roc_auc_score(y, positive_scores))
            except Exception:
                pass
        report = classification_report(y, preds, digits=3, zero_division=0)
        return TrainResult(task="classification", metrics=metrics, report=report)
    # regression
    preds = model.predict(X)
    preds_arr = np.asarray(preds, dtype=float)
    metrics = {
        "mae": float(mean_absolute_error(y, preds_arr)),
        "rmse": float(np.sqrt(mean_squared_error(y, preds_arr))),
        "r2": float(r2_score(y, preds_arr)),
    }
    report = f"  MAE = {metrics['mae']:.4f}\n  RMSE = {metrics['rmse']:.4f}\n  R^2 = {metrics['r2']:.4f}"
    return TrainResult(task="regression", metrics=metrics, report=report)


def train(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float = 0.25,
    random_state: int = 0,
    config: ModelConfig | None = None,
    verbose: bool = False,
) -> tuple[TabularModel, TrainResult]:
    """Train a fresh TabularModel and return ``(model, eval_on_test)``."""
    stratify = None
    if config is None:
        config = ModelConfig(random_state=random_state)
    # Stratify on classification when possible.
    try:
        candidate_model = TabularModel(config)
        task_guess = candidate_model._resolve_task(config, y)
        if task_guess == "classification":
            stratify = y
    except Exception:
        pass
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    model = TabularModel(config).fit(X_tr, y_tr)
    result = evaluate(model, X_te, y_te)
    if verbose:
        print(f"task: {result.task}")
        for k, v in result.metrics.items():
            print(f"  {k}: {v:.4f}")
        print("\n" + result.report)
    return model, result
