FROM python:3.11.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY pyproject.toml ./
COPY inference ./inference
RUN pip install .
COPY config ./config
COPY ui ./ui
COPY scripts ./scripts
CMD ["uvicorn", "inference.gateway:app", "--host", "0.0.0.0", "--port", "8000"]
