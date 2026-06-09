# tabular-automl

> **Point it at any tabular CSV. Get a working ML model out the other side.**

A small, opinionated, framework-agnostic tabular ML baseline. It
auto-detects numeric vs categorical columns, builds a sklearn
`ColumnTransformer` (median-impute + scale for numerics,
mode-impute + one-hot for categoricals), trains a gradient boosting
model (regressor or classifier — also auto-detected), and persists
the whole pipeline in one pickle file.

Use it as:

- a **honest starting baseline** before reaching for AutoML SaaS
- a **scaffold** to fork when you start a new tabular project
- a **deployment harness** for any tabular model you already trust

## What it does well

- **Auto type detection** — string / boolean columns become categorical;
  numeric columns with ≤ 20 unique non-float values become categorical
  too (think low-cardinality codes like ZIP, rating, year-built); the
  rest stay numeric.
- **Auto task detection** — classification if the target is a string or
  has few distinct values; regression otherwise. Override with
  `--task classification` or `--task regression`.
- **Handles unseen categories** — the one-hot encoder is fitted with
  `handle_unknown="ignore"`, so production inference doesn't crash when
  a new value shows up.
- **Single-file persistence** — the saved `model.pkl` contains the
  fitted preprocessor + booster + the auto-detected feature types +
  the column order, so loading is one call.

## Install

```bash
# With uv (recommended — much faster)
uv venv
uv pip install -r requirements.txt
uv pip install -r requirements-dev.txt    # for tests

# Or with plain pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## CLI

Train on one of the two bundled demos:

```bash
# binary classification (predict who buys a product)
python -m automl train --demo classification --out model.pkl
```

```
dataset: 50 rows, 5 features, target='purchased'
task: classification
  accuracy: 1.0000
  roc_auc:  1.0000
```

```bash
# regression (predict house price)
python -m automl train --demo regression --out price_model.pkl
```

```
dataset: 50 rows, 6 features, target='price'
task: regression
  mae:  5234.7
  rmse: 7012.4
  r2:   0.9954
```

Or point it at your own CSV:

```bash
python -m automl train --csv data/my_dataset.csv --target outcome --out my_model.pkl
```

Predict on new rows (inline JSON, JSON file, or another CSV):

```bash
python -m automl predict --model model.pkl --json --json-input '[
  {"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"}
]'
# {"input": {...}, "prediction": 1, "probabilities": {"0": 0.034, "1": 0.966}}
```

```bash
python -m automl predict --model my_model.pkl --csv new_rows.csv --json
```

Inspect a saved model:

```bash
python -m automl info --model model.pkl
# model:    model.pkl
# task:     classification
# columns:  ['age', 'income', 'city', 'education', 'owns_car']
# numeric:     ['age', 'income']
# categorical: ['city', 'education', 'owns_car']
# classes:  [0, 1]
```

## Python API

```python
from automl import (
    TabularModel,
    ModelConfig,
    load_bundled_classification,
    train,
)

X, y = load_bundled_classification()
model, result = train(X, y, verbose=True)
print(result.metrics)
model.save("model.pkl")

# … later
model = TabularModel.load("model.pkl")
preds = model.predict([
    {"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"}
])
print(preds)  # [1]
```

## HTTP API

```bash
uvicorn automl.api:app --host 0.0.0.0 --port 8000
```

| Endpoint            | Method | What it does                                        |
| ------------------- | ------ | --------------------------------------------------- |
| `/health`           | GET    | Liveness probe                                      |
| `/info`             | GET    | Model status, columns, feature types, classes       |
| `/train`            | POST   | Train on one of the bundled demos and persist       |
| `/predict`          | POST   | Score a single row                                  |
| `/predict/batch`    | POST   | Score up to 512 rows                                |

```bash
curl -s -X POST http://localhost:8000/train \
  -H 'content-type: application/json' \
  -d '{"dataset": "classification", "seed": 0}'

curl -s -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"row": {"age": 40, "income": 65000, "city": "boston", "education": "masters", "owns_car": "yes"}}'
```

Environment variables:

| Variable               | Default       | Meaning                                |
| ---------------------- | ------------- | -------------------------------------- |
| `AUTOML_MODEL_PATH`    | `model.pkl`   | Loaded on first request if it exists   |

## Deploy

The Dockerfile installs dependencies with **uv** and pre-trains the
bundled classification demo into the image so the container is
immediately ready to serve.

```bash
docker build -t tabular-automl .
docker run --rm -p 8000:8000 tabular-automl

curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"row": {"age": 25, "income": 30000, "city": "seattle", "education": "highschool", "owns_car": "no"}}'
```

Push the same image to Hugging Face Spaces (SDK = Docker), Render,
Railway, Fly, Cloud Run, or any Kubernetes ingress.

## Bundled datasets

Both bundled CSVs are intentionally tiny (50 rows each) so training
takes milliseconds and tests run in seconds:

- **classification_demo.csv** — predicts whether a customer will purchase,
  based on age, income, city, education, and car ownership.
- **regression_demo.csv** — predicts house price from square footage,
  bedrooms, bathrooms, age, neighborhood, and garage status.

For real datasets, point `--csv` at any CSV with a target column and the
rest of the pipeline works unchanged.

## Tests

```bash
pytest
```

24 tests across two suites:

- **Library (16)** — both bundled corpora load; feature-type detection
  classifies strings as categorical and high-cardinality numerics as
  numeric; exclude-columns works; classification training reaches >85%
  accuracy; regression training reaches R² > 0.8; model predicts the
  expected label for a clearly-positive customer; `predict_proba`
  returns a normalized distribution; missing columns are rejected with
  a clear error; save → load round-trips predictions; `load_csv` works
  including for missing-target errors; `--task` override forces a
  given task; CLI train + predict for both classification and
  regression; CLI info shows the detected feature types.
- **HTTP API (8)** — `/health`, `/info` before training,
  `/predict` pre-train returns 409, classification train + predict
  returns probabilities, regression train + predict returns no
  probabilities, `/predict/batch` classifies multiple rows correctly,
  `/info` after classification training shows feature types,
  `/info` after regression training has no `classes`.

## License

MIT — see [LICENSE](LICENSE).
