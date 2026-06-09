"""Library tests for the tabular AutoML."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from automl import (
    ModelConfig,
    TabularModel,
    detect_feature_types,
    load_bundled_classification,
    load_bundled_regression,
    load_csv,
    train,
)
from automl.cli import main as cli_main


def test_bundled_classification_loads():
    X, y = load_bundled_classification()
    assert len(X) == 50
    assert y.nunique() == 2
    assert "age" in X.columns
    assert "education" in X.columns


def test_bundled_regression_loads():
    X, y = load_bundled_regression()
    assert len(X) == 50
    assert y.dtype.kind in {"i", "f"}
    assert "square_feet" in X.columns
    assert "neighborhood" in X.columns


def test_detect_feature_types_classification():
    X, _ = load_bundled_classification()
    types = detect_feature_types(X)
    # categorical (strings + low-cardinality)
    assert "city" in types.categorical
    assert "education" in types.categorical
    assert "owns_car" in types.categorical
    # numeric
    assert "age" in types.numeric
    assert "income" in types.numeric


def test_detect_feature_types_excludes_columns():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "ignore": [0, 0, 1]})
    types = detect_feature_types(df, exclude_columns=["ignore"])
    assert "ignore" not in types.numeric + types.categorical


def test_train_classification_reaches_high_accuracy():
    X, y = load_bundled_classification()
    _, result = train(X, y, test_size=0.25, random_state=0)
    assert result.task == "classification"
    assert result.metrics["accuracy"] > 0.85


def test_train_regression_reaches_reasonable_r2():
    X, y = load_bundled_regression()
    _, result = train(X, y, test_size=0.25, random_state=0)
    assert result.task == "regression"
    # the data is highly correlated so R^2 should be very high
    assert result.metrics["r2"] > 0.8


def test_model_predicts_correct_label():
    X, y = load_bundled_classification()
    model, _ = train(X, y, test_size=0.25, random_state=0)
    # boston masters with car should be a high-income predicted=1 buyer
    pred = model.predict(
        [{"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"}]
    )
    assert pred[0] == 1


def test_predict_proba_returns_distribution():
    X, y = load_bundled_classification()
    model, _ = train(X, y, test_size=0.25, random_state=0)
    probs = model.predict_proba(
        [{"age": 25, "income": 30000, "city": "seattle", "education": "highschool", "owns_car": "no"}]
    )[0]
    assert set(probs.keys()) == {"0", "1"}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)


def test_predict_rejects_missing_columns():
    X, y = load_bundled_classification()
    model, _ = train(X, y)
    with pytest.raises(ValueError):
        model.predict([{"age": 30, "income": 50000}])  # missing city/education/owns_car


def test_model_save_load_roundtrip(tmp_path: Path):
    X, y = load_bundled_classification()
    model, _ = train(X, y, test_size=0.25, random_state=0)
    path = model.save(tmp_path / "m.pkl")
    reloaded = TabularModel.load(path)
    row = {"age": 35, "income": 60000, "city": "boston", "education": "masters", "owns_car": "yes"}
    assert reloaded.predict([row]) == model.predict([row])
    assert reloaded.feature_types is not None
    assert reloaded.column_order == model.column_order
    assert reloaded.task_ == model.task_


def test_load_csv_helper(tmp_path: Path):
    df = pd.DataFrame({"a": [1, 2, 3], "label": [0, 1, 0]})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)
    X, y = load_csv(p, target="label")
    assert "label" not in X.columns
    assert (y.values == [0, 1, 0]).all()


def test_load_csv_unknown_target_raises(tmp_path: Path):
    p = tmp_path / "data.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(KeyError):
        load_csv(p, target="not_here")


def test_explicit_task_overrides_auto():
    # treat the binary target as regression -> r2 should be returned
    X, y = load_bundled_classification()
    config = ModelConfig(task="regression", random_state=0, n_estimators=50)
    _, result = train(X, y, config=config)
    assert result.task == "regression"
    assert "r2" in result.metrics


def test_cli_train_then_predict_classification(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--demo", "classification", "--out", str(model_path)])
    assert rc == 0
    capsys.readouterr()
    payload = json.dumps([
        {"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"},
        {"age": 22, "income": 28000, "city": "seattle", "education": "highschool", "owns_car": "no"},
    ])
    rc = cli_main(["predict", "--model", str(model_path), "--json", "--json-input", payload])
    assert rc == 0
    lines = capsys.readouterr().out.strip().splitlines()
    payloads = [json.loads(line) for line in lines]
    assert len(payloads) == 2
    assert payloads[0]["prediction"] == 1
    assert payloads[1]["prediction"] == 0


def test_cli_train_then_predict_regression(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    rc = cli_main(["train", "--demo", "regression", "--out", str(model_path), "--n-estimators", "50"])
    assert rc == 0
    capsys.readouterr()
    payload = json.dumps([
        {"square_feet": 2000, "bedrooms": 3, "bathrooms": 2, "age_years": 5, "neighborhood": "suburb", "has_garage": "yes"},
    ])
    rc = cli_main(["predict", "--model", str(model_path), "--json", "--json-input", payload])
    assert rc == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    out = json.loads(line)
    assert isinstance(out["prediction"], (int, float))
    assert "probabilities" not in out


def test_cli_info(tmp_path: Path, capsys):
    model_path = tmp_path / "m.pkl"
    cli_main(["train", "--demo", "classification", "--out", str(model_path)])
    capsys.readouterr()
    rc = cli_main(["info", "--model", str(model_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "classification" in out
    assert "city" in out  # categorical column should be shown
