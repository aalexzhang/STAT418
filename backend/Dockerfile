FROM docker.io/library/python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /backend

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY artifacts/classification_model.json artifacts/classification_model.json
COPY artifacts/feature_cube.zarr artifacts/feature_cube.zarr

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8000

# Cloud Run injects PORT; default to 8000 for local runs
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
