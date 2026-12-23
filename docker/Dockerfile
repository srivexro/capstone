FROM python:3.11-slim

WORKDIR /app

# build-essential: fasttext's C++ extension
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# The torch download is large: wait longer and retry on a slow connection
ENV PIP_DEFAULT_TIMEOUT=180 PIP_RETRIES=10

# CPU-only torch first, so sentence-transformers doesn't pull the multi-GB CUDA build
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so the container never needs to reach HuggingFace
ENV EMBEDDING_MODEL=sentence-transformers/multi-qa-MiniLM-L6-cos-v1 \
    HF_HOME=/app/.hf-cache
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')"
ENV HF_HUB_OFFLINE=1

COPY app/ ./app/
COPY data/ ./data/
COPY models/ ./models/

# One search is many small matrix operations. With the default (one thread per CPU core) the math libraries
# spend more time starting threads than computing: p95 latency was 78 ms in this container, 28 ms with 1 thread.
ENV DATA_DIR=/app/data \
    INTENT_MODEL_PATH=/app/models/fasttext_intent.ftz \
    ENV=prod \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
