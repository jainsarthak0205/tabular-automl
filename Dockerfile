# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUTOML_MODEL_PATH=/data/model.pkl

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir uv==0.5.* \
 && uv pip install --system --no-cache -r requirements.txt

COPY automl ./automl
COPY README.md LICENSE pyproject.toml ./

# Pre-train the classification demo so the container starts ready.
RUN mkdir -p /data \
 && python -m automl train --demo classification --out /data/model.pkl --seed 0

EXPOSE 8000

CMD ["uvicorn", "automl.api:app", "--host", "0.0.0.0", "--port", "8000"]
