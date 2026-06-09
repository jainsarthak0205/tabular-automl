"""Generic tabular model: ColumnTransformer + gradient boosting, persisted as one file."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .dataset import FeatureTypes, detect_feature_types


@dataclass
class ModelConfig:
    task: Literal["auto", "classification", "regression"] = "auto"
    n_estimators: int = 200
    max_depth: int = 3
    learning_rate: float = 0.05
    random_state: int = 0
    max_unique_for_categorical: int = 20


class TabularModel:
    """A reusable wrapper that builds a preprocessor + GBM pipeline from any DataFrame.

    The preprocessor is built dynamically from the **training** data's
    column types, then persisted along with the fitted model so
    inference uses exactly the same transform.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self.feature_types: FeatureTypes | None = None
        self.column_order: list[str] = []
        self.task_: Literal["classification", "regression"] | None = None
        self.pipeline: Pipeline | None = None
        self.classes_: list | None = None

    @staticmethod
    def _resolve_task(
        config: ModelConfig, y: pd.Series
    ) -> Literal["classification", "regression"]:
        if config.task != "auto":
            return config.task  # type: ignore[return-value]
        # Heuristic: a small number of distinct integer/string values → classification
        unique = y.dropna().unique()
        if y.dtype == object or pd.api.types.is_bool_dtype(y):
            return "classification"
        if pd.api.types.is_integer_dtype(y) and len(unique) <= max(10, int(len(y) * 0.05)):
            return "classification"
        if pd.api.types.is_float_dtype(y) and len(unique) > 10:
            return "regression"
        # Conservative default
        return "regression" if len(unique) > 10 else "classification"

    def _build_preprocessor(self) -> ColumnTransformer:
        assert self.feature_types is not None
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        return ColumnTransformer(
            [
                ("num", numeric, self.feature_types.numeric),
                ("cat", categorical, self.feature_types.categorical),
            ]
        )

    def _build_estimator(self):
        if self.task_ == "classification":
            return GradientBoostingClassifier(
                n_estimators=self.config.n_estimators,
                max_depth=self.config.max_depth,
                learning_rate=self.config.learning_rate,
                random_state=self.config.random_state,
            )
        return GradientBoostingRegressor(
            n_estimators=self.config.n_estimators,
            max_depth=self.config.max_depth,
            learning_rate=self.config.learning_rate,
            random_state=self.config.random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TabularModel":
        if X.empty:
            raise ValueError("X must not be empty")
        self.task_ = self._resolve_task(self.config, y)
        self.column_order = list(X.columns)
        self.feature_types = detect_feature_types(
            X, max_unique_for_categorical=self.config.max_unique_for_categorical
        )
        self.pipeline = Pipeline(
            [("pre", self._build_preprocessor()), ("clf", self._build_estimator())]
        )
        self.pipeline.fit(X, y)
        if self.task_ == "classification":
            self.classes_ = list(self.pipeline.named_steps["clf"].classes_)
        return self

    def _coerce(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(list(X))
        missing = [c for c in self.column_order if c not in df.columns]
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        return df[self.column_order]

    def predict(self, X) -> list:
        if self.pipeline is None:
            raise RuntimeError("fit the model first")
        preds = self.pipeline.predict(self._coerce(X))
        return [p.item() if hasattr(p, "item") else p for p in np.asarray(preds)]

    def predict_proba(self, X) -> list[dict]:
        if self.pipeline is None or self.task_ != "classification":
            raise RuntimeError("predict_proba is only available after fitting a classifier")
        probs = self.pipeline.predict_proba(self._coerce(X))
        out: list[dict] = []
        for row in probs:
            out.append({str(c): float(row[i]) for i, c in enumerate(self.classes_ or [])})
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(
                {
                    "pipeline": self.pipeline,
                    "config": self.config.__dict__,
                    "feature_types": self.feature_types,
                    "column_order": self.column_order,
                    "task": self.task_,
                    "classes": self.classes_,
                },
                f,
            )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "TabularModel":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        config = ModelConfig(**payload["config"])
        model = cls(config)
        model.pipeline = payload["pipeline"]
        model.feature_types = payload["feature_types"]
        model.column_order = list(payload["column_order"])
        model.task_ = payload["task"]
        model.classes_ = payload["classes"]
        return model
