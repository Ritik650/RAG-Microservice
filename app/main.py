"""FastAPI entrypoint: /healthz, /ingest, /documents, /query (JSON or SSE streaming),
/eval, plus the static web UI served from frontend/ when present.

Workspaces: a request may send ``X-Workspace: <id>`` (8-64 letters, digits, '-' or '_').
Its uploads then go to that workspace, and its questions search that workspace plus the
shared one, which holds the sample corpus. Without the header, a request uses the shared
workspace, as clients written before workspaces existed expect.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path, PurePosixPath

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.auth.jwt_auth import require_auth
from app.config import Settings
from app.embed.embedder import Embedder
from app.embed.runtime import onnx_threads
from app.embed.sparse import SparseEncoder
from app.evaluation.runner import load_qa_set, run_retrieval_eval
from app.generate.llm import GeminiGenerator
from app.ingest.folder import read_folder
from app.ingest.parsers import parse_bytes
from app.ingest.pipeline import QuotaExceeded, ingest_documents
from app.models import (
    Citation,
    Document,
    DocumentList,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.rerank.cross_encoder import CrossEncoderReranker
from app.retrieve.modes import available_modes, retrieve
from app.store.qdrant_store import QdrantStore
from app.store.scope import Scope, scope_for

log = logging.getLogger("rag")

WORKSPACE_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
EVAL_CACHE_SECONDS = 900
NO_KEY_NOTICE = (
    "No Gemini key is configured on this server, so no answer was written. "
    "The passages below are the closest matches to your question."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    app.state.settings = settings
    # All constructed cheaply: models, the Gemini client and the Qdrant client load lazily.
    threads = onnx_threads(settings.onnx_threads)
    app.state.embedder = Embedder(settings.embed_model, threads)
    app.state.sparse_encoder = SparseEncoder(settings.sparse_model, threads)
    app.state.store = QdrantStore(settings)
    app.state.generator = GeminiGenerator(settings)
    app.state.reranker = CrossEncoderReranker(settings.rerank_model, threads)
    # "seeding" starts true when a warm-up will run, so a health poll never mistakes
    # "not started yet" for "done".
    app.state.startup = {"seeding": settings.seed_sample_docs, "seeded_chunks": 0, "error": None}
    app.state.eval_lock = asyncio.Lock()
    app.state.eval_cache = None
    warm_up = asyncio.create_task(_warm_up(app)) if settings.seed_sample_docs else None
    try:
        yield
    finally:
        if warm_up is not None:
            warm_up.cancel()
        await app.state.store.close()


async def _warm_up(app: FastAPI) -> None:
    """Seed the sample corpus into an empty shared workspace and load the models, so the
    first visitor neither sees an empty library nor waits for model downloads."""
    state, s = app.state.startup, app.state.settings
    state["seeding"] = True
    try:
        store = app.state.store
        await store.ensure_ready(s.embed_dim)
        empty = await store.count(Scope((s.shared_workspace,))) <= 0
        if empty and Path(s.sample_docs_dir).is_dir():
            docs = await run_in_threadpool(read_folder, s.sample_docs_dir)
            result = await ingest_documents(
                docs, app.state.embedder, app.state.sparse_encoder, store, s
            )
            state["seeded_chunks"] = result["chunks_upserted"]
        if s.rerank_enabled:
            await run_in_threadpool(app.state.reranker.rerank, "warm up", [{"text": "warm up"}], 1)
    except Exception as exc:  # keep serving; /healthz reports it
        log.exception("startup seeding failed")
        state["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        state["seeding"] = False


app = FastAPI(title="RAG Retrieval Microservice", version="0.2.0", lifespan=lifespan)

# Allow a separately-hosted web UI (e.g. Vercel) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Dependencies (overridable in tests) ---
def get_settings() -> Settings:
    return app.state.settings


def get_embedder() -> Embedder:
    return app.state.embedder


def get_sparse_encoder() -> SparseEncoder:
    return app.state.sparse_encoder


def get_reranker() -> CrossEncoderReranker:
    return app.state.reranker


def get_store() -> QdrantStore:
    return app.state.store


def get_generator() -> GeminiGenerator:
    return app.state.generator


def get_workspace(
    settings: Settings = Depends(get_settings),
    x_workspace: str | None = Header(default=None),
) -> str:
    if x_workspace is None or not x_workspace.strip():
        return settings.shared_workspace
    workspace = x_workspace.strip()
    if not WORKSPACE_RE.match(workspace):
        raise HTTPException(
            status_code=400, detail="X-Workspace must be 8-64 letters, digits, '-' or '_'."
        )
    return workspace


def get_writable_workspace(
    workspace: str = Depends(get_workspace),
    settings: Settings = Depends(get_settings),
    claims: dict | None = Depends(require_auth),
) -> str:
    if workspace == settings.shared_workspace and settings.shared_read_only and claims is None:
        raise HTTPException(
            status_code=403,
            detail="The shared sample corpus is read-only on this server. Send an "
            "X-Workspace header to work in your own workspace.",
        )
    return workspace


def _citation(c: dict, shared: str) -> Citation:
    return Citation(
        id=c["id"],
        source=c["source"],
        chunk_index=c["chunk_index"],
        score=round(float(c["score"]), 4),
        snippet=c["text"][:400],
        shared=c.get("workspace", shared) == shared,
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _llm_problem(exc: Exception) -> str:
    """A short, user-facing reason the answer couldn't be generated."""
    log.warning("generation failed: %s: %s", type(exc).__name__, exc)
    text = str(exc)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        reason = "Gemini's rate limit was reached; try again in a minute."
    elif "API key" in text or "API_KEY" in text or "403" in text:
        reason = "the server's Gemini key was rejected."
    else:
        reason = f"Gemini returned an error ({type(exc).__name__})."
    return f"No answer was written: {reason} The passages below are the closest matches."


def _clean_name(filename: str | None) -> str:
    name = PurePosixPath((filename or "").replace("\\", "/")).name.strip()
    return name[:200] or "upload"


async def _ingest(documents, workspace, settings, embedder, sparse_encoder, store) -> dict:
    limit = None if workspace == settings.shared_workspace else settings.max_chunks_per_workspace
    if settings.max_total_chunks and workspace != settings.shared_workspace:
        if await store.count() >= settings.max_total_chunks:
            raise HTTPException(
                status_code=507,
                detail="This server's storage is full, so it can't take new documents now.",
            )
    try:
        return await ingest_documents(
            documents, embedder, sparse_encoder, store, settings,
            workspace=workspace, max_chunks=limit,
        )
    except QuotaExceeded as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc


@app.get("/healthz")
async def healthz(
    request: Request,
    settings: Settings = Depends(get_settings),
    store: QdrantStore = Depends(get_store),
    generator: GeminiGenerator = Depends(get_generator),
):
    out = {
        "status": "ok",
        "collection": settings.collection_name,
        "vector_store": getattr(store, "mode", "server"),
        "llm_model": settings.llm_model,
        "llm_configured": getattr(generator, "available", True),
        "embed_model": settings.embed_model,
        "sparse_model": settings.sparse_model,
        "rerank_model": settings.rerank_model if settings.rerank_enabled else None,
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_files_per_upload": settings.max_files_per_upload,
            "max_chunks_per_workspace": settings.max_chunks_per_workspace,
            "max_total_chunks": settings.max_total_chunks,
            "shared_read_only": settings.shared_read_only,
        },
        "startup": getattr(request.app.state, "startup", None),
    }
    try:
        count = await store.count()
        out["qdrant"] = "reachable"
        # -1 means the collection hasn't been created yet (fresh cluster, no ingest).
        out["chunks_indexed"] = count if count >= 0 else 0
        out["collection_ready"] = count >= 0
    except Exception:
        out["qdrant"] = "unreachable"
    return out


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    req: IngestRequest,
    workspace: str = Depends(get_writable_workspace),
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
    sparse_encoder: SparseEncoder = Depends(get_sparse_encoder),
    store: QdrantStore = Depends(get_store),
):
    result = await _ingest(req.documents, workspace, settings, embedder, sparse_encoder, store)
    return IngestResponse(
        documents=result["documents"],
        chunks_upserted=result["chunks_upserted"],
        collection=settings.collection_name,
        workspace=workspace,
    )


@app.post("/ingest/files", response_model=IngestResponse)
async def ingest_files(
    files: list[UploadFile] = File(...),
    workspace: str = Depends(get_writable_workspace),
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
    sparse_encoder: SparseEncoder = Depends(get_sparse_encoder),
    store: QdrantStore = Depends(get_store),
):
    """Upload documents directly (multipart): PDF, Word (.docx), HTML, CSV/TSV,
    txt/md/rst/log. Parsed to text, then chunked/embedded/stored like /ingest.
    Re-uploading a file with the same name replaces the earlier version."""
    if len(files) > settings.max_files_per_upload:
        raise HTTPException(
            status_code=413,
            detail=f"Upload at most {settings.max_files_per_upload} files at a time.",
        )
    limit = int(settings.max_upload_mb * 1024 * 1024)
    documents = []
    for file in files:
        name = _clean_name(file.filename)
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(
                status_code=413,
                detail=f"{name!r} is larger than the {settings.max_upload_mb:g} MB limit.",
            )
        try:
            # Parsing (esp. PDF/DOCX) is CPU-bound -> off the event loop.
            text = await run_in_threadpool(parse_bytes, name, data)
        except ValueError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not parse {name!r}: {exc}"
            ) from exc
        if not text.strip():
            raise HTTPException(
                status_code=422,
                detail=f"No text could be read from {name!r}. A scanned PDF needs OCR first.",
            )
        documents.append(Document(source=name, text=text))

    result = await _ingest(documents, workspace, settings, embedder, sparse_encoder, store)
    return IngestResponse(
        documents=result["documents"],
        chunks_upserted=result["chunks_upserted"],
        collection=settings.collection_name,
        workspace=workspace,
    )


@app.get("/documents", response_model=DocumentList)
async def list_documents(
    workspace: str = Depends(get_workspace),
    settings: Settings = Depends(get_settings),
    store: QdrantStore = Depends(get_store),
):
    """Documents this workspace can search (its own, then the shared corpus)."""
    docs = await store.list_documents(scope_for(workspace, settings.shared_workspace))
    return DocumentList(workspace=workspace, documents=docs)


@app.delete("/documents/{source:path}")
async def delete_document(
    source: str,
    workspace: str = Depends(get_writable_workspace),
    store: QdrantStore = Depends(get_store),
):
    removed = await store.delete_source(workspace, source)
    if not removed:
        raise HTTPException(status_code=404, detail=f"No document named {source!r} here.")
    return {"deleted": source, "chunks": removed, "workspace": workspace}


@app.post("/query")
async def query(
    req: QueryRequest,
    workspace: str = Depends(get_workspace),
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
    sparse_encoder: SparseEncoder = Depends(get_sparse_encoder),
    store: QdrantStore = Depends(get_store),
    generator: GeminiGenerator = Depends(get_generator),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    # /query is intentionally public (read-only) so the live demo works without a token.
    await store.ensure_ready(settings.embed_dim)
    mode = req.mode or ("hybrid_rerank" if settings.rerank_enabled else "hybrid")
    if mode not in available_modes(settings):
        raise HTTPException(status_code=400, detail="Reranking is turned off on this server.")
    top_k = req.top_k or settings.top_k
    scope = scope_for(workspace, settings.shared_workspace, req.sources)
    deps = (embedder, sparse_encoder, store, reranker)
    contexts = await retrieve(mode, req.question, deps, settings, top_k, scope=scope)
    citations = [_citation(c, settings.shared_workspace) for c in contexts]
    notice = None if getattr(generator, "available", True) else NO_KEY_NOTICE

    if req.stream:
        async def event_stream():
            yield _sse_event("meta", {"mode": mode, "workspace": workspace})
            if notice:
                yield _sse_event("notice", {"text": notice})
            else:
                try:
                    async for token in generator.stream(req.question, contexts):
                        yield _sse_event("token", {"text": token})
                except Exception as exc:
                    yield _sse_event("notice", {"text": _llm_problem(exc)})
            yield _sse_event("citations", {"citations": [c.model_dump() for c in citations]})
            yield _sse_event("done", {})

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = notice or ""
    if notice is None:
        try:
            answer = await generator.generate(req.question, contexts)
        except Exception as exc:
            notice = answer = _llm_problem(exc)
    return QueryResponse(answer=answer, citations=citations, mode=mode, notice=notice)


@app.post("/eval")
async def evaluate(
    request: Request,
    settings: Settings = Depends(get_settings),
    embedder: Embedder = Depends(get_embedder),
    sparse_encoder: SparseEncoder = Depends(get_sparse_encoder),
    store: QdrantStore = Depends(get_store),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    """Run the LLM-free retrieval eval (dense vs hybrid vs hybrid+rerank) on the labeled
    QA set against the shared corpus. One run at a time; a result is reused for 15 min
    while the shared corpus is unchanged."""
    qa_path = Path(settings.qa_set_path)
    if not qa_path.exists():
        raise HTTPException(status_code=404, detail=f"QA set not found at {qa_path}")
    qa_items = load_qa_set(qa_path)
    await store.ensure_ready(settings.embed_dim)
    shared = Scope((settings.shared_workspace,))
    state = request.app.state
    async with state.eval_lock:
        chunks = await store.count(shared)
        cached = state.eval_cache
        fresh = cached and time.time() - cached["at"] < EVAL_CACHE_SECONDS
        if fresh and cached["chunks"] == chunks:
            return {**cached["result"], "cached": True}
        result = await run_retrieval_eval(
            qa_items, embedder, sparse_encoder, store, reranker, settings, scope=shared
        )
        state.eval_cache = {"chunks": chunks, "at": time.time(), "result": result}
    return {**result, "cached": False}


# Serve the web UI at / when the frontend directory is present (mounted last so
# API routes above take precedence).
_frontend = Path(__file__).resolve().parent.parent / "frontend"
if _frontend.is_dir():
    app.mount("/", StaticFiles(directory=_frontend, html=True), name="frontend")
