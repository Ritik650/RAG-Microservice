FROM python:3.11-slim

# Hugging Face Spaces runs containers as UID 1000; set up a matching non-root user
# with a writable home so model caches and the embedded vector store work at runtime.
# This is also harmless on Render, Cloud Run or local Docker.
RUN useradd -m -u 1000 user

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    FASTEMBED_CACHE_PATH=/home/user/.cache/fastembed \
    QDRANT_PATH=/home/user/data/qdrant \
    SEED_SAMPLE_DOCS=true \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

USER user

# Pre-bake the three ONNX models (dense, BM25, cross-encoder) so cold starts need no
# downloads. No torch: fastembed runs them on onnxruntime.
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('sentence-transformers/all-MiniLM-L6-v2'); \
SparseTextEmbedding('Qdrant/bm25'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY --chown=user app ./app
COPY --chown=user scripts ./scripts
COPY --chown=user sample_docs ./sample_docs
COPY --chown=user eval ./eval
COPY --chown=user frontend ./frontend

EXPOSE 8000
# Hosts such as Render and Cloud Run pass the port in $PORT.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
