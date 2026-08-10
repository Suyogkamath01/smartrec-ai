FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SMARTREC_PROJECT_ROOT=/app

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY requirements-dashboard.txt ./
COPY src ./src
COPY dashboards ./dashboards
COPY reports ./reports

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements-dashboard.txt && \
    pip install --no-cache-dir --no-deps . && \
    addgroup --system smartrec && adduser --system --ingroup smartrec smartrec && \
    chown -R smartrec:smartrec /app

USER smartrec

EXPOSE 8501
CMD ["streamlit", "run", "dashboards/streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
