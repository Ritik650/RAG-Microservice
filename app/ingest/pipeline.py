"""Async ingestion pipeline: chunk -> embed -> replace. Idempotent by design.

Re-ingesting a document replaces it: its previous chunks are deleted before the new ones
are written, so a shorter new version leaves no stale chunks behind.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable

from fastapi.concurrency import run_in_threadpool

from app.ingest.chunk import chunk_text
from app.store.scope import Scope

# Fixed namespace so point ids are stable across runs -> re-ingesting the same
# document overwrites its chunks instead of creating duplicates.
_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")


class QuotaExceeded(ValueError):
    """The upload would take a workspace past its chunk limit."""


def point_id(source: str, index: int, workspace: str | None = None) -> str:
    """Deterministic UUIDv5 for a (workspace, source, chunk_index) triple.

    Shared-workspace ids keep the original (source, chunk_index) form, so indexes built
    before workspaces existed are updated in place rather than duplicated."""
    key = f"{source}::{index}" if workspace is None else f"{workspace}::{source}::{index}"
    return str(uuid.uuid5(_NAMESPACE, key))


async def ingest_documents(
    documents: Iterable,
    embedder,
    sparse_encoder,
    store,
    settings,
    workspace: str | None = None,
    max_chunks: int | None = None,
) -> dict:
    """Chunk, embed and store ``documents`` in ``workspace`` (default: the shared one).

    ``max_chunks`` caps the workspace's total chunk count; QuotaExceeded is raised before
    anything is embedded or written if the upload would go past it."""
    workspace = workspace or settings.shared_workspace
    id_workspace = None if workspace == settings.shared_workspace else workspace
    records: list[dict] = []
    sources: list[str] = []
    for doc in documents:
        sources.append(doc.source)
        chunks = chunk_text(doc.text, settings.chunk_size, settings.chunk_overlap)
        for i, chunk in enumerate(chunks):
            records.append(
                {
                    "id": point_id(doc.source, i, id_workspace),
                    "workspace": workspace,
                    "source": doc.source,
                    "chunk_index": i,
                    "text": chunk,
                }
            )

    if not records:
        return {"documents": len(sources), "chunks_upserted": 0}

    await store.ensure_ready(settings.embed_dim)
    if max_chunks is not None:
        existing = max(await store.count(Scope((workspace,))), 0)
        replaced = 0
        for source in set(sources):
            replaced += max(await store.count(Scope((workspace,), (source,))), 0)
        if existing - replaced + len(records) > max_chunks:
            raise QuotaExceeded(
                f"This upload adds {len(records)} chunks; the workspace holds "
                f"{existing - replaced} of its {max_chunks}-chunk limit. "
                "Delete a document or upload a smaller file."
            )

    # Embedding is CPU-bound and synchronous -> run off the event loop.
    texts = [r["text"] for r in records]
    vectors = await run_in_threadpool(embedder.encode, texts)
    sparse = await run_in_threadpool(sparse_encoder.encode_docs, texts)
    points = [
        {**r, "vector": v, "sparse_indices": idx, "sparse_values": val}
        for r, v, (idx, val) in zip(records, vectors, sparse, strict=True)
    ]
    for source in dict.fromkeys(sources):   # replace: drop the previous version first
        await store.delete_source(workspace, source)
    await store.upsert(points)
    return {"documents": len(sources), "chunks_upserted": len(points)}
