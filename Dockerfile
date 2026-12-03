# One image, two services (api, ui) — see docker-compose.yml.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Optional extra root CAs (e.g. an antivirus/corporate proxy that inspects TLS). Put *.crt files in
# docker/certs/ (git-ignored); with none, this is a no-op. Verification always stays ON.
COPY docker/certs/ /usr/local/share/ca-certificates/extra/
RUN update-ca-certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# CPU-only PyTorch first (separate layer: big and rarely changes).
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY detector/ detector/
COPY rag/ rag/
COPY workflow/ workflow/
COPY api/ api/
COPY ui/ ui/
COPY scripts/ scripts/
COPY .streamlit/ .streamlit/

# Run as non-root. /app/state holds the SQLite DB; ~/.cache/huggingface the embedding model.
# Both are named volumes: creating them here (owned by app) makes Docker initialise new volumes
# with that ownership instead of root.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/state /home/app/.cache/huggingface \
    && chown -R app /app /home/app/.cache
USER app
ENV SENTINEL_DB=/app/state/sentinel.db

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
