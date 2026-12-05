# Build from the repository root, so that both serve/ and web/ are available:
#
#     docker build -f serve/Dockerfile -t turkishsign/api .
#
# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# ---------------------------------------------------------------------------
# Dependencies. Torch comes from the CPU wheel index: the GPU build pulls in
# ~2 GB of CUDA libraries that a landmark model running on 300-dim inputs has
# no use for.
# ---------------------------------------------------------------------------
COPY serve/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# ---------------------------------------------------------------------------
# Application code. Ordered cheapest-to-change last so that edits to app code
# do not invalidate the dependency layer.
# ---------------------------------------------------------------------------
COPY serve/app ./app
COPY serve/scripts ./scripts
COPY serve/models ./models
COPY web ./web

ENV MODEL_DIR=/app/models \
    WEB_DIR=/app/web

RUN useradd --create-home --shell /bin/bash app && chown -R app:app /app
USER app

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--forwarded-allow-ips", "*"]
