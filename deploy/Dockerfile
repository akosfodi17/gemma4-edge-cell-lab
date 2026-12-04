FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app/cellgemma_lab

COPY cellgemma_lab/pyproject.toml cellgemma_lab/README.md ./
COPY cellgemma_lab/cellgemma_lab ./cellgemma_lab

RUN pip install --upgrade pip && pip install .

ENV PORT=8420

EXPOSE 8420

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD sh -c "python -c \"import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8420') + '/health', timeout=3)\"" || exit 1

CMD ["sh", "-c", "exec cellgemma-lab serve --host 0.0.0.0 --port ${PORT:-8420}"]
