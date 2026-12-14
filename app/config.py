"""Central configuration, loaded from environment / .env.

Field names map to env vars case-insensitively, e.g. ``qdrant_url`` <- ``QDRANT_URL``
and ``gemini_api_key`` <- ``GEMINI_API_KEY`` (the name the google-genai SDK also reads).
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Generation (Gemini) ---
    gemini_api_key: str | None = None
    llm_model: str = "gemini-3.5-flash-lite"  # free tier; fast, streams well for RAG answers
    llm_max_tokens: int = 1024

    # --- Vector store (Qdrant) ---
    # Set QDRANT_URL to use a Qdrant server or Qdrant Cloud. Leave it empty to run Qdrant
    # embedded in this process, stored under QDRANT_PATH (":memory:" keeps it in RAM).
    qdrant_url: str = ""
    qdrant_api_key: str | None = None
    qdrant_path: str = "qdrant_data"
    collection_name: str = "rag_chunks"

    # --- Embeddings and reranking (fastembed, ONNX: no torch) ---
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embed_dim: int = 384  # must match embed_model's output dimension
    sparse_model: str = "Qdrant/bm25"
    rerank_enabled: bool = True
    # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2
    # ONNX threads per model; 0 = the container's CPU quota when one is set, else
    # onnxruntime's default (all cores).
    onnx_threads: int = 0
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Chunking / retrieval ---
    chunk_size: int = 800      # characters per chunk (word-boundary aware)
    chunk_overlap: int = 120   # characters of overlap between adjacent chunks
    top_k: int = 5             # chunks handed to the LLM per query
    candidate_k: int = 20      # fused candidates retrieved before reranking
    rrf_k: int = 60            # RRF smoothing constant

    # --- Workspaces ---
    # Requests without an X-Workspace header read and write the shared workspace. With a
    # header, uploads go to that workspace and questions search it plus the shared one,
    # so on a public demo each browser's uploads stay private to it.
    shared_workspace: str = "shared"
    shared_read_only: bool = False   # True on a public demo: only the operator writes "shared"
    seed_sample_docs: bool = False   # ingest SAMPLE_DOCS_DIR into "shared" at startup if empty
    sample_docs_dir: str = "sample_docs"

    # --- Upload limits ---
    max_upload_mb: float = 10
    max_files_per_upload: int = 10
    max_chunks_per_workspace: int = 3000
    max_total_chunks: int = 0        # server-wide cap on stored chunks; 0 = none

    # --- Auth (optional JWT on writes) ---
    auth_enabled: bool = False
    jwt_secret: str = "change-me"
    jwt_algorithm: str = "HS256"
    jwt_ttl_seconds: int = 3600

    # --- Evaluation ---
    qa_set_path: str = "eval/qa_set.jsonl"
