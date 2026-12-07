FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ECOSORT_DATABASE_URL=sqlite:///./data/ecosort.db \
    ECOSORT_STORAGE_DIR=/app/data/incoming \
    ECOSORT_MODEL_DIR=/app/models/mobile \
    ECOSORT_LABELS_PATH=/app/configs/labels.json

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo \
    zlib1g \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1.0" \
    "uvicorn[standard]>=0.30,<1.0" \
    "python-multipart>=0.0.9,<1.0" \
    "Pillow>=10.4,<12.0" \
    "PyYAML>=6.0,<7.0" \
    "numpy>=1.26,<2.0"

COPY configs/ ./configs/
COPY ml/__init__.py ./ml/__init__.py
COPY ml/utils/ ./ml/utils/
COPY backend/ ./backend/
COPY models/mobile/ ./models/mobile/
COPY results/ ./results/

RUN mkdir -p /app/data/incoming

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
