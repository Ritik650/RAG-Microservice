"""The real QdrantStore against embedded Qdrant (in-memory): workspace scoping, document
listing and replacement behave the same as the fakes the API tests use."""

import asyncio

from qdrant_client import models

from app.config import Settings
from app.store.qdrant_store import DENSE, SPARSE, QdrantStore
from app.store.scope import Scope, scope_for


def _point(pid, workspace, source, i, vec):
    return {
        "id": pid, "workspace": workspace, "source": source, "chunk_index": i,
        "text": f"{source} chunk {i}", "vector": vec,
        "sparse_indices": [1, 2], "sparse_values": [1.0, 1.0],
    }


async def _scenario():
    store = QdrantStore(Settings(qdrant_url="", qdrant_path=":memory:"))
    assert store.mode == "embedded"
    assert await store.count() == -1 and await store.list_documents(Scope(("shared",))) == []
    await store.ensure_ready(3)
    await store.upsert([
        _point(1, "shared", "guide.md", 0, [1, 0, 0]),
        _point(2, "ws-alpha-01", "alpha.pdf", 0, [0.9, 0.1, 0]),
        _point(3, "ws-alpha-01", "alpha.pdf", 1, [0.8, 0.2, 0]),
        _point(4, "ws-beta-002", "beta.pdf", 0, [0.7, 0.3, 0]),
    ])
    # A point written before workspaces existed has no workspace field: it counts as shared.
    await store.client.upsert(store.collection, points=[models.PointStruct(
        id=5, vector={DENSE: [0.6, 0.4, 0], SPARSE: models.SparseVector(indices=[1], values=[1.0])},
        payload={"source": "legacy.md", "chunk_index": 0, "text": "old"})])

    alpha = scope_for("ws-alpha-01", "shared")
    dense = await store.search_dense([1, 0, 0], 10, scope=alpha)
    sparse = await store.search_sparse([1, 2], [1.0, 1.0], 10, scope=alpha)
    docs = await store.list_documents(alpha)
    alpha_pdf = scope_for("ws-alpha-01", "shared", ["alpha.pdf"])
    only_alpha = await store.search_dense([1, 0, 0], 10, scope=alpha_pdf)
    deleted_from_wrong_ws = await store.delete_source("ws-beta-002", "alpha.pdf")
    deleted = await store.delete_source("ws-alpha-01", "alpha.pdf")
    after = await store.list_documents(alpha)
    total = await store.count()
    await store.close()
    return dense, sparse, docs, only_alpha, deleted_from_wrong_ws, deleted, after, total


def test_workspace_scoping_listing_and_deletion_in_embedded_qdrant():
    dense, sparse, docs, only_alpha, wrong, deleted, after, total = asyncio.run(_scenario())
    assert {h["source"] for h in dense} == {"guide.md", "alpha.pdf", "legacy.md"}   # never beta
    assert {h["source"] for h in sparse} == {"guide.md", "alpha.pdf", "legacy.md"}
    assert [(d["source"], d["chunks"], d["shared"]) for d in docs] == [
        ("alpha.pdf", 2, False), ("guide.md", 1, True), ("legacy.md", 1, True)]
    assert {h["source"] for h in only_alpha} == {"alpha.pdf"}
    assert wrong == 0 and deleted == 2
    assert [d["source"] for d in after] == ["guide.md", "legacy.md"]
    assert total == 3   # guide, beta, legacy
