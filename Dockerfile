# Base image pinned by digest (multi-arch index for python:3.11-slim).
# Refresh with: make digest
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first so the layer caches across source edits.
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY pyproject.toml policy.yaml ./
COPY src ./src
COPY tests ./tests

# Run as non-root; /app/out is the only writable mount point we need.
RUN useradd --create-home --uid 10001 auditor && mkdir -p /app/out && chown auditor /app/out
USER auditor

ENTRYPOINT ["python", "-m", "auditor"]
CMD ["run", "--out", "/app/out"]
