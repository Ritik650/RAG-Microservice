"""Integration tests for the API using fakes for the embedders, store, reranker, and LLM.

No network, no models, no Gemini key required.
"""

from contextlib import contextmanager

from fastapi.testclient import TestClient

from app.main import (
    app,
    get_embedder,
    get_generator,
    get_reranker,
    get_sparse_encoder,
    get_store,
)
from app.store.scope import Scope

WS_A = {"x-workspace": "browser-aaaa-1111"}
WS_B = {"x-workspace": "browser-bbbb-2222"}


class FakeEmbedder:
    dim = 3

    def encode(self, texts):
        # Deterministic, dimensionality-correct vectors; values are irrelevant to the fake store.
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeSparseEncoder:
    def encode_docs(self, texts):
        return [([1, 2], [0.5, 0.5]) for _ in texts]

    def encode_query(self, text):
        return [1, 2], [1.0, 1.0]


class FakeStore:
    """In-memory store with the real store's scoping rules; every in-scope point is a hit."""

    shared = "shared"
    mode = "fake"

    def __init__(self):
        self.points = {}

    async def ensure_ready(self, dim):
        pass

    async def upsert(self, points):
        for p in points:
            self.points[p["id"]] = p

    def _in(self, scope):
        return [p for p in self.points.values() if scope is None or scope.matches(p, self.shared)]

    async def delete_source(self, workspace, source):
        scope = Scope((workspace,), (source,))
        doomed = [k for k, p in self.points.items() if scope.matches(p, self.shared)]
        for k in doomed:
            del self.points[k]
        return len(doomed)

    def _hits(self, scope, top_k):
        return [{**p, "score": 0.9} for p in self._in(scope)][:top_k]

    async def search_dense(self, vector, top_k, scope=None):
        return self._hits(scope, top_k)

    async def search_sparse(self, indices, values, top_k, scope=None):
        return self._hits(scope, top_k)

    async def list_documents(self, scope):
        counts = {}
        for p in self._in(scope):
            key = (p["workspace"] == self.shared, p["source"])
            counts[key] = counts.get(key, 0) + 1
        return [{"source": s, "chunks": n, "shared": sh} for (sh, s), n in sorted(counts.items())]

    async def count(self, scope=None):
        return len(self._in(scope))


class FakeReranker:
    def rerank(self, question, hits, top_k):
        return hits[:top_k]


class FakeGenerator:
    available = True

    async def generate(self, question, contexts):
        return "Paris is the capital of France. [1]"

    async def stream(self, question, contexts):
        for token in ["Paris ", "is the ", "capital. ", "[1]"]:
            yield token


class FailingGenerator(FakeGenerator):
    async def generate(self, question, contexts):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota")

    async def stream(self, question, contexts):
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota")
        yield  # pragma: no cover


def make_client(generator=None):
    store = FakeStore()
    app.dependency_overrides[get_embedder] = lambda: FakeEmbedder()
    app.dependency_overrides[get_sparse_encoder] = lambda: FakeSparseEncoder()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_generator] = lambda: generator or FakeGenerator()
    app.dependency_overrides[get_reranker] = lambda: FakeReranker()
    return TestClient(app), store


@contextmanager
def settings(**overrides):
    """Temporarily change the running app's settings."""
    s = app.state.settings
    old = {k: getattr(s, k) for k in overrides}
    for k, v in overrides.items():
        setattr(s, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(s, k, v)


def teardown_function():
    app.dependency_overrides.clear()


FRANCE = {"documents": [{"source": "france.md", "text": "Paris is the capital of France."}]}


def _file(name, data):
    return ("files", (name, data, "text/plain"))


def test_healthz():
    client, _ = make_client()
    with client:
        resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok" and body["llm_configured"] is True
    assert body["limits"]["max_files_per_upload"] >= 1


def test_ingest_then_query_json():
    client, store = make_client()
    with client:
        ingest = client.post("/ingest", json=FRANCE)
        assert ingest.status_code == 200
        assert ingest.json()["chunks_upserted"] == 1
        assert ingest.json()["workspace"] == "shared"
        # Sparse BM25 weights are stored alongside the dense vector.
        (point,) = store.points.values()
        assert point["sparse_indices"] == [1, 2]

        query = client.post("/query", json={"question": "What is the capital of France?"})
    assert query.status_code == 200
    body = query.json()
    assert "Paris" in body["answer"] and body["notice"] is None
    assert body["mode"] == "hybrid_rerank"
    assert body["citations"][0]["source"] == "france.md"
    assert body["citations"][0]["snippet"].startswith("Paris")
    assert body["citations"][0]["shared"] is True


def test_ingest_is_idempotent():
    client, store = make_client()
    with client:
        client.post("/ingest", json=FRANCE)
        first = set(store.points)
        client.post("/ingest", json=FRANCE)
        second = set(store.points)
    # Re-ingesting the same document produces identical point ids -> no duplicates.
    assert first == second
    assert len(second) == 1


def test_reingesting_a_shorter_version_leaves_no_stale_chunks():
    client, store = make_client()
    long_text = " ".join(f"Sentence number {i} about Paris." for i in range(200))
    with client:
        client.post("/ingest", json={"documents": [{"source": "notes.md", "text": long_text}]})
        assert len(store.points) > 3
        client.post("/ingest", json={"documents": [{"source": "notes.md", "text": "Short now."}]})
    assert [p["text"] for p in store.points.values()] == ["Short now."]


def test_ingest_files_upload():
    client, store = make_client()
    with client:
        resp = client.post(
            "/ingest/files",
            files=[
                ("files", ("notes.txt", b"Paris is the capital of France.", "text/plain")),
                ("files", ("page.html", b"<p>Berlin is the capital of Germany.</p>", "text/html")),
            ],
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["documents"] == 2
    assert body["chunks_upserted"] == 2
    sources = {p["source"] for p in store.points.values()}
    assert sources == {"notes.txt", "page.html"}


def test_ingest_files_rejects_unsupported_type():
    client, _ = make_client()
    with client:
        resp = client.post(
            "/ingest/files",
            files=[("files", ("archive.zip", b"PK\x03\x04", "application/zip"))],
        )
    assert resp.status_code == 415
    assert "Unsupported file type" in resp.json()["detail"]


def test_upload_limits_on_size_count_and_empty_text():
    client, _ = make_client()
    with client, settings(max_upload_mb=0.00001, max_files_per_upload=1):
        too_big = client.post("/ingest/files", files=[_file("a.txt", b"x" * 100)])
        too_many = client.post("/ingest/files", files=[_file("a.txt", b"a"), _file("b.txt", b"b")])
    with client:
        empty = client.post("/ingest/files", files=[_file("blank.txt", b"   ")])
    assert too_big.status_code == 413 and "MB limit" in too_big.json()["detail"]
    assert too_many.status_code == 413
    assert empty.status_code == 422


def test_workspaces_keep_uploads_private_but_share_the_sample_corpus():
    client, _ = make_client()
    with client:
        client.post("/ingest", json=FRANCE)  # no header: the shared corpus
        client.post("/ingest/files", headers=WS_A, files=[_file("a-secret.txt", b"Alpha plans.")])
        client.post("/ingest/files", headers=WS_B, files=[_file("b-secret.txt", b"Beta plans.")])

        a_docs = client.get("/documents", headers=WS_A).json()["documents"]
        a_hits = client.post("/query", headers=WS_A, json={"question": "plans?"}).json()
        shared_hits = client.post("/query", json={"question": "plans?"}).json()

    assert [(d["source"], d["shared"]) for d in a_docs] == [
        ("a-secret.txt", False), ("france.md", True)]
    assert {c["source"] for c in a_hits["citations"]} == {"a-secret.txt", "france.md"}
    assert {c["source"] for c in shared_hits["citations"]} == {"france.md"}


def test_query_can_be_limited_to_chosen_documents_and_mode():
    client, _ = make_client()
    with client:
        client.post("/ingest/files", headers=WS_A,
                    files=[_file("a.txt", b"Alpha."), _file("b.txt", b"Beta.")])
        resp = client.post("/query", headers=WS_A,
                           json={"question": "?", "sources": ["b.txt"], "mode": "dense"})
    body = resp.json()
    assert body["mode"] == "dense"
    assert [c["source"] for c in body["citations"]] == ["b.txt"]


def test_delete_document_only_in_own_workspace():
    client, store = make_client()
    with client:
        client.post("/ingest/files", headers=WS_A, files=[_file("a.txt", b"Alpha.")])
        assert client.delete("/documents/a.txt", headers=WS_B).status_code == 404
        resp = client.delete("/documents/a.txt", headers=WS_A)
        assert resp.status_code == 200 and resp.json()["chunks"] == 1
        assert client.delete("/documents/a.txt", headers=WS_A).status_code == 404
    assert store.points == {}


def test_shared_corpus_can_be_made_read_only():
    client, _ = make_client()
    with client, settings(shared_read_only=True):
        assert client.post("/ingest", json=FRANCE).status_code == 403
        assert client.delete("/documents/france.md").status_code == 403
        assert client.post("/ingest", json=FRANCE, headers=WS_A).status_code == 200


def test_bad_workspace_header_is_rejected():
    client, _ = make_client()
    with client:
        resp = client.get("/documents", headers={"x-workspace": "no spaces allowed!"})
    assert resp.status_code == 400


def test_workspace_chunk_quota():
    client, _ = make_client()
    with client, settings(max_chunks_per_workspace=1):
        ok = client.post("/ingest", headers=WS_A, json=FRANCE)
        replaced = client.post("/ingest", headers=WS_A, json=FRANCE)   # replacing isn't growth
        over = client.post("/ingest", headers=WS_A,
                           json={"documents": [{"source": "x.md", "text": "More text."}]})
    assert ok.status_code == 200 and replaced.status_code == 200
    assert over.status_code == 413 and "limit" in over.json()["detail"]


def test_server_wide_chunk_cap_blocks_visitor_uploads_but_not_the_operator():
    client, _ = make_client()
    with client, settings(max_total_chunks=1):
        first = client.post("/ingest", headers=WS_A, json=FRANCE)
        full = client.post("/ingest", headers=WS_B, json=FRANCE)
        operator = client.post("/ingest", json=FRANCE)   # the shared workspace is exempt
    assert first.status_code == 200
    assert full.status_code == 507 and "full" in full.json()["detail"]
    assert operator.status_code == 200


def test_query_deduplicates_hybrid_results():
    # The fake store returns the same hit from both dense and sparse search;
    # RRF fusion must collapse it to a single citation, not two.
    client, _ = make_client()
    with client:
        client.post("/ingest", json=FRANCE)
        resp = client.post("/query", json={"question": "capital of France?"})
    assert resp.status_code == 200
    citations = resp.json()["citations"]
    assert len(citations) == 1
    assert citations[0]["source"] == "france.md"


def test_query_streaming_sse():
    client, _ = make_client()
    with client:
        client.post("/ingest", json=FRANCE)
        resp = client.post("/query", json={"question": "capital of France?", "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    body = resp.text
    assert "event: meta" in body
    assert "event: token" in body
    assert "Paris" in body
    assert "event: citations" in body
    assert "event: done" in body


def test_without_a_gemini_key_the_passages_still_come_back():
    generator = FakeGenerator()
    generator.available = False
    client, _ = make_client(generator)
    with client:
        client.post("/ingest", json=FRANCE)
        body = client.post("/query", json={"question": "capital?"}).json()
        stream = client.post("/query", json={"question": "capital?", "stream": True}).text
        health = client.get("/healthz").json()
    assert body["notice"] and "No Gemini key" in body["answer"]
    assert body["citations"][0]["source"] == "france.md"
    assert "event: notice" in stream and "event: token" not in stream
    assert health["llm_configured"] is False


def test_a_generation_error_becomes_a_notice_not_a_500():
    client, _ = make_client(FailingGenerator())
    with client:
        client.post("/ingest", json=FRANCE)
        body = client.post("/query", json={"question": "capital?"}).json()
        stream = client.post("/query", json={"question": "capital?", "stream": True}).text
    assert "rate limit" in body["notice"] and body["citations"]
    assert "event: notice" in stream and "event: citations" in stream
