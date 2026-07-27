FROM python:3.11-slim

WORKDIR /app

# System deps needed by scipy/scikit-learn wheels build tooling (kept minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend.py models/pipeline.py model_artifact.joblib ./

# Azure App Service for Containers sends traffic to port 8000 by default,
# but respects the PORT env var / WEBSITES_PORT app setting too.
ENV PORT=8000
EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend:app --host 0.0.0.0 --port ${PORT}"]