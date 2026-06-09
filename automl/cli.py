"""Command-line interface for the tabular AutoML."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .dataset import (
    load_bundled_classification,
    load_bundled_regression,
    load_csv,
)
from .model import ModelConfig, TabularModel
from .training import train


def _load_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.Series, str]:
    if args.csv:
        X, y = load_csv(args.csv, args.target)
        return X, y, args.target
    if args.demo == "classification":
        X, y = load_bundled_classification()
        return X, y, "purchased"
    if args.demo == "regression":
        X, y = load_bundled_regression()
        return X, y, "price"
    raise SystemExit("provide --csv with --target, or --demo classification/regression")


def _cmd_train(args: argparse.Namespace) -> int:
    X, y, target = _load_dataset(args)
    print(f"dataset: {len(X)} rows, {len(X.columns)} features, target={target!r}")
    config = ModelConfig(
        task=args.task,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.lr,
        random_state=args.seed,
    )
    model, result = train(
        X, y, test_size=args.test_size, random_state=args.seed, config=config, verbose=True
    )
    out = Path(args.out)
    model.save(out)
    print(f"\nsaved model to {out}  (task={result.task})")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    model = TabularModel.load(args.model)
    if args.json_input:
        rows = json.loads(args.json_input)
    elif args.json_file:
        rows = json.loads(Path(args.json_file).read_text())
    elif args.csv:
        rows = pd.read_csv(args.csv).to_dict("records")
    else:
        print("provide --json, --json-file, or --csv", file=sys.stderr)
        return 2
    if isinstance(rows, dict):
        rows = [rows]
    preds = model.predict(rows)
    if model.task_ == "classification":
        probas = model.predict_proba(rows)
    else:
        probas = [None] * len(rows)
    for row, p, proba in zip(rows, preds, probas):
        if args.json:
            payload = {"input": row, "prediction": p}
            if proba is not None:
                payload["probabilities"] = proba
            print(json.dumps(payload))
        else:
            if proba is not None:
                top = max(proba.items(), key=lambda x: x[1])
                print(f"prediction={p}  confidence={top[1]:.4f}")
            else:
                print(f"prediction={p}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    model = TabularModel.load(args.model)
    print(f"model:    {args.model}")
    print(f"task:     {model.task_}")
    print(f"columns:  {model.column_order}")
    if model.feature_types is not None:
        print(f"numeric:     {model.feature_types.numeric}")
        print(f"categorical: {model.feature_types.categorical}")
    if model.classes_ is not None:
        print(f"classes:  {model.classes_}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="automl",
        description="Generic tabular AutoML: detect feature types, build a preprocessor + gradient boosting pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tr = sub.add_parser("train", help="train on a CSV or one of the bundled demos")
    src = p_tr.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="path to a CSV file")
    src.add_argument("--demo", choices=("classification", "regression"))
    p_tr.add_argument("--target", help="target column name (required with --csv)")
    p_tr.add_argument("--task", choices=("auto", "classification", "regression"), default="auto")
    p_tr.add_argument("--n-estimators", type=int, default=200)
    p_tr.add_argument("--max-depth", type=int, default=3)
    p_tr.add_argument("--lr", type=float, default=0.05)
    p_tr.add_argument("--test-size", type=float, default=0.25)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--out", default="model.pkl")
    p_tr.set_defaults(func=_cmd_train)

    p_pr = sub.add_parser("predict", help="predict using a saved model")
    p_pr.add_argument("--model", default="model.pkl")
    p_pr.add_argument("--json", action="store_true", help="emit JSON lines")
    src2 = p_pr.add_mutually_exclusive_group()
    src2.add_argument("--json-input", help="inline JSON object or array of feature dicts")
    src2.add_argument("--json-file", help="path to a JSON file")
    src2.add_argument("--csv", help="path to a CSV file of rows to score")
    p_pr.set_defaults(func=_cmd_predict)

    p_in = sub.add_parser("info", help="describe a saved model")
    p_in.add_argument("--model", default="model.pkl")
    p_in.set_defaults(func=_cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train" and args.csv and not args.target:
        parser.error("--target is required when using --csv")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
