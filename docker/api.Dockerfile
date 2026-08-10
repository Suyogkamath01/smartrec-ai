FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SMARTREC_PROJECT_ROOT=/app \
    SMARTREC_CONFIG=configs/demo.yaml

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY requirements-demo.txt ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY scripts ./scripts
COPY models ./models
COPY data/sample ./data/sample

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements-demo.txt && \
    pip install --no-cache-dir --no-deps . && \
    addgroup --system smartrec && adduser --system --ingroup smartrec smartrec && \
    mkdir -p data/interim data/processed models reports experiments && \
    chown -R smartrec:smartrec /app

USER smartrec

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
