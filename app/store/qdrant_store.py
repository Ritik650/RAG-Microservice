"""Async Qdrant wrapper: hybrid collection (dense + BM25 sparse), workspace-scoped.

The collection holds two named vectors per point:
- "dense": cosine sentence-transformer embeddings
- "bm25":  sparse BM25 term weights with IDF (Modifier.IDF)

Each point's payload records its workspace and source document, and every search,
listing and delete is filtered by them. With QDRANT_URL unset, Qdrant runs embedded in
this process (qdrant-client local mode), so the service needs no separate database.
"""

from __future__ import annotations

from collections import Counter

from qdrant_client import AsyncQdrantClient, models

from app.config import Settings
from app.store.scope import Scope

DENSE = "dense"
SPARSE = "bm25"


class QdrantStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection = settings.collection_name
        self.shared = settings.shared_workspace
        self.embedded = not settings.qdrant_url
        self._client: AsyncQdrantClient | None = None
        self._ready = False

    @property
    def client(self) -> AsyncQdrantClient:
        # Created on first use, so building the app (and the tests) touches no disk or network.
        if self._client is None:
            s = self.settings
            if self.embedded:
                where = {"location": ":memory:"} if s.qdrant_path == ":memory:" \
                    else {"path": s.qdrant_path}
                self._client = AsyncQdrantClient(**where)
            else:
                # check_compatibility=False: no version probe on construction.
                self._client = AsyncQdrantClient(
                    url=s.qdrant_url, api_key=s.qdrant_api_key, check_compatibility=False
                )
        return self._client

    @property
    def mode(self) -> str:
        return "embedded" if self.embedded else "server"

    async def ensure_ready(self, dim: int) -> None:
        """Create the hybrid collection on first use if it doesn't exist yet."""
        if self._ready:
            return
        if not await self.client.collection_exists(self.collection):
            await self.client.create_collection(
                self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            if not self.embedded:  # payload indexes only exist on a Qdrant server
                for field in ("workspace", "source"):
                    await self.client.create_payload_index(
                        self.collection, field, models.PayloadSchemaType.KEYWORD
                    )
        self._ready = True

    def _filter(self, scope: Scope | None) -> models.Filter | None:
        if scope is None:
            return None
        workspaces = models.MatchAny(any=list(scope.workspaces))
        in_workspace: list = [models.FieldCondition(key="workspace", match=workspaces)]
        if self.shared in scope.workspaces:
            # Points indexed before workspaces existed have no workspace field: they're shared.
            no_workspace = models.PayloadField(key="workspace")
            in_workspace.append(models.IsEmptyCondition(is_empty=no_workspace))
        must: list = [models.Filter(should=in_workspace)]
        if scope.sources is not None:
            must.append(
                models.FieldCondition(key="source", match=models.MatchAny(any=list(scope.sources)))
            )
        return models.Filter(must=must)

    async def upsert(self, points: list[dict]) -> None:
        """Upsert points. Deterministic ids (see pipeline.point_id) make this idempotent."""
        structs = [
            models.PointStruct(
                id=p["id"],
                vector={
                    DENSE: p["vector"],
                    SPARSE: models.SparseVector(
                        indices=p["sparse_indices"], values=p["sparse_values"]
                    ),
                },
                payload={
                    "workspace": p["workspace"],
                    "source": p["source"],
                    "chunk_index": p["chunk_index"],
                    "text": p["text"],
                },
            )
            for p in points
        ]
        await self.client.upsert(self.collection, points=structs, wait=True)

    async def delete_source(self, workspace: str, source: str) -> int:
        """Delete every chunk of one document in one workspace; returns how many there were."""
        if not await self.client.collection_exists(self.collection):
            return 0
        flt = self._filter(Scope((workspace,), (source,)))
        n = (await self.client.count(self.collection, count_filter=flt, exact=True)).count
        if n:
            await self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=flt), wait=True
            )
        return n

    async def search_dense(
        self, vector: list[float], top_k: int, scope: Scope | None = None
    ) -> list[dict]:
        res = await self.client.query_points(
            self.collection, query=vector, using=DENSE, limit=top_k, with_payload=True,
            query_filter=self._filter(scope),
        )
        return [self._hit(p) for p in res.points]

    async def search_sparse(
        self, indices: list[int], values: list[float], top_k: int, scope: Scope | None = None
    ) -> list[dict]:
        res = await self.client.query_points(
            self.collection,
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE,
            limit=top_k,
            with_payload=True,
            query_filter=self._filter(scope),
        )
        return [self._hit(p) for p in res.points]

    def _hit(self, p) -> dict:
        payload = p.payload or {}
        return {
            "id": str(p.id),
            "score": p.score,
            "workspace": payload.get("workspace") or self.shared,
            "source": payload.get("source", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "text": payload.get("text", ""),
        }

    async def list_documents(self, scope: Scope) -> list[dict]:
        """Documents in scope with their chunk counts, shared ones last."""
        if not await self.client.collection_exists(self.collection):
            return []
        counts: Counter = Counter()
        offset = None
        while True:
            points, offset = await self.client.scroll(
                self.collection, scroll_filter=self._filter(scope), limit=1000, offset=offset,
                with_payload=["workspace", "source"], with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                counts[(payload.get("workspace") or self.shared, payload.get("source", ""))] += 1
            if offset is None:
                break
        docs = [
            {"source": source, "chunks": n, "shared": workspace == self.shared}
            for (workspace, source), n in counts.items()
        ]
        return sorted(docs, key=lambda d: (d["shared"], d["source"].lower()))

    async def count(self, scope: Scope | None = None) -> int:
        """Number of indexed chunks in scope, or -1 if the collection hasn't been created yet
        (distinct from a connectivity failure, which propagates as an exception)."""
        if not await self.client.collection_exists(self.collection):
            return -1
        res = await self.client.count(self.collection, count_filter=self._filter(scope), exact=True)
        return res.count

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
