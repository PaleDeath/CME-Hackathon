# syntax=docker/dockerfile:1

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system deps for Prophet/plotly if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY gcp/ui/main_app.py ./main_app.py

# Security: create non-root user
RUN useradd -m appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "main_app.py", "--server.port", "8501", "--browser.gatherUsageStats", "false", "--server.enableCORS", "false", "--server.enableXsrfProtection", "true"]

