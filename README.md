<p align="center">
  <img src="./rag-microservice-banner.svg" alt="RAG Retrieval Microservice with Evaluation" width="100%"/>
</p>

# RAG Retrieval Microservice with Evaluation

Upload documents (**PDF, Word, HTML, CSV, Markdown, plain text**) and ask questions about them. Answers stream in with **inline citations** to the passages they came from. Retrieval is hybrid (dense MiniLM + BM25 in Qdrant, fused with Reciprocal Rank Fusion) with **cross-encoder reranking**, and Gemini writes the answer.

The part that makes it more than a demo: a **retrieval-quality evaluation harness wired into CI as a regression test**. Every build measures recall@k, MRR and nDCG on a hand-labelled QA set for dense, hybrid and hybrid + rerank, and **fails if quality drops below threshold**.

**Live demo: [rag-microservice-29fz.onrender.com](https://rag-microservice-29fz.onrender.com)**. Upload a file, ask about it, or run the evaluation. It runs on Render's free tier, so after 15 idle minutes it sleeps, and the first visit takes up to a minute to wake it. Reranking is off there to fit the 0.1-CPU instance (see [Deployment](#deployment)).

![The web UI: an uploaded file answered with inline citations and source cards](docs/screenshot.png)

**What you get**

- **A web UI** at `/`: drag-and-drop uploads with per-file progress, a document library, streaming chat with clickable `[n]` citations and source cards, retrieval settings, and a button that runs the evaluation live.
- **Private workspaces.** Each browser gets its own workspace id; its uploads are searchable only from that workspace, alongside a shared sample corpus. No accounts needed.
- **No external services required.** Models run on ONNX through fastembed (no torch), and Qdrant runs embedded in the process unless you point `QDRANT_URL` at a server.
- **Works without an LLM key.** With no Gemini key, or when Gemini fails, `/query` returns the best-matching passages with a notice instead of an error.

## Architecture

```mermaid
graph TD
    UI["Web UI (frontend/index.html)<br/>upload · library · streaming chat · eval"] -->|"X-Workspace header"| API

    subgraph API["FastAPI service (app/main.py)"]
        ING["POST /ingest, /ingest/files<br/>parse → chunk → embed → replace by source"]
        DOC["GET / DELETE /documents"]
        Q["POST /query<br/>JSON or SSE stream"]
        EV["POST /eval<br/>LLM-free retrieval eval"]
    end

    ING --> EMB["fastembed on ONNX Runtime<br/>MiniLM dense + BM25 sparse"]
    EMB --> QD[("Qdrant, embedded or server<br/>dense cosine + sparse IDF<br/>payload: workspace, source")]
    Q --> RET["dense + BM25 search<br/>scoped to own + shared workspace"]
    RET --> QD
    RET --> RRF["Reciprocal Rank Fusion"]
    RRF --> CE["Cross-encoder rerank<br/>top-20 → top-k"]
    CE --> GEM["Gemini<br/>answer with [n] citations"]
    CE -.->|"no key or Gemini error"| PASS["passages + notice"]
```

## Stack

| Piece | Choice |
|---|---|
| API | FastAPI + Uvicorn (async), SSE streaming |
| Dense embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cosine) via fastembed |
| Sparse embeddings | fastembed `Qdrant/bm25` (term weights; IDF applied by Qdrant) |
| Fusion | Reciprocal Rank Fusion, client-side ([fusion.py](app/retrieve/fusion.py)) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (ONNX export) on the fused top-20 |
| Model runtime | ONNX Runtime, no torch: the Docker image is small and starts fast |
| Vector store | Qdrant: embedded (local mode) by default, or a server / Qdrant Cloud via `QDRANT_URL` |
| Generation | Google Gemini `gemini-3.5-flash-lite`, streamed |
| Frontend | One static page, no build step, no framework |
| Auth | Optional JWT bearer on write endpoints (HS256, PyJWT) |
| Eval | recall@k / MRR / nDCG harness + optional RAGAS, gated in GitHub Actions |

## Quickstart

**Python, no Docker, no Qdrant server:**

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...            # optional: without it you get passages, not answers
SEED_SAMPLE_DOCS=true uvicorn app.main:app
```

Open **http://localhost:8000**. The sample corpus (RAG, hybrid search, vector databases, evaluation) is loaded at startup; drop your own files on the page to add them. The first start downloads the three ONNX models (about 200 MB).

**Docker, one container** (models baked into the image, embedded Qdrant):

```bash
docker build -t rag-microservice .
docker run -p 8000:8000 -e GEMINI_API_KEY=$GEMINI_API_KEY rag-microservice
```

**Docker Compose with a Qdrant server** (data survives restarts in a volume):

```bash
cp .env.example .env                 # add GEMINI_API_KEY
docker compose up --build
```

To load a whole folder into the shared workspace: `python scripts/load_folder.py path/to/docs` (it reads `RAG_API` and `RAG_TOKEN` from the environment).

From the command line:

```bash
# Upload into your own workspace, then ask about it
curl -s -H 'X-Workspace: my-workspace-01' -F 'files=@report.pdf' localhost:8000/ingest/files
curl -s -H 'X-Workspace: my-workspace-01' -H 'content-type: application/json' \
  -d '{"question": "What are the key findings?", "sources": ["report.pdf"]}' localhost:8000/query

# Stream tokens as Server-Sent Events
curl -N -H 'content-type: application/json' \
  -d '{"question": "Why should a RAG system cite sources?", "stream": true}' localhost:8000/query
```

## API

Interactive docs are at `/docs`. Every endpoint accepts an optional `X-Workspace` header (8–64 letters, digits, `-` or `_`). With it, uploads go to that workspace and questions search it plus the shared workspace. Without it, requests use the shared workspace, as clients written before workspaces existed expect.

| Endpoint | Description |
|---|---|
| `GET /healthz` | Status, models, whether an LLM key is set, upload limits, chunk count, startup progress. |
| `POST /ingest` | `{"documents": [{"source": "...", "text": "..."}]}`. Chunks, embeds (dense + BM25) and stores. Re-ingesting a source **replaces** it, so no stale chunks remain. |
| `POST /ingest/files` | Multipart upload: `.pdf`, `.docx` (incl. tables), `.html/.htm`, `.csv/.tsv`, `.txt/.md/.rst/.log`. Errors: 413 (too large, too many files, workspace quota), 415 (unsupported type), 422 (no text, e.g. a scanned PDF). |
| `GET /documents` | Documents this workspace can search: its own, then the shared corpus, with chunk counts. |
| `DELETE /documents/{source}` | Removes a document from this workspace. |
| `POST /query` | `{"question", "top_k": 1-20, "stream": false, "mode": "dense" \| "hybrid" \| "hybrid_rerank", "sources": [...]}`. Returns `{answer, citations[], mode, notice}`, or an SSE stream of `meta`, `token` or `notice`, `citations`, `done` events. |
| `POST /eval` | Runs the retrieval eval on the shared sample corpus. One run at a time; results are cached for 15 minutes. |
| `GET /` | The web UI. |

## The evaluation harness

[eval/qa_set.jsonl](eval/qa_set.jsonl) holds 22 hand-labelled question → ground-truth → source triples over the sample corpus. The harness retrieves with each configuration and scores **recall@k, MRR, nDCG@k and p50/p95 latency**:

```bash
pip install -r requirements.txt
QDRANT_PATH=:memory: python eval/run_ragas.py     # embedded Qdrant; or set QDRANT_URL
```

Measured on the sample corpus (22 questions, k=5, 16-core laptop CPU):

| mode | recall@5 | MRR | nDCG@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|
| dense | 1.0 | 0.9545 | 0.9664 | 10.7 | 17.6 |
| hybrid (RRF) | 1.0 | 0.9545 | 0.9664 | 11.1 | 14.9 |
| **hybrid + rerank** | **1.0** | **1.0** | **1.0** | 249.1 | 314.2 |

The reranker buys perfect first-hit ranking (MRR 0.9545 → 1.0) for about 240 ms of CPU time per question. That is the precision/latency trade-off the eval exists to make visible, and the UI's **Run evaluation** button shows the same table for the server you're on.

The script **exits non-zero** if `hybrid_rerank` falls below `EVAL_MIN_RECALL` (default 0.85) or `EVAL_MIN_MRR` (default 0.70). CI ([ci.yml](.github/workflows/ci.yml)) runs **lint → tests → retrieval eval gate (against a Qdrant server) → Docker build → container smoke test**, so a retrieval regression fails the build like a failing unit test. With a `GEMINI_API_KEY` secret, the gate also runs **RAGAS** (faithfulness, answer relevancy, context precision/recall) and gates on faithfulness.

Swap the corpus by pointing `--corpus` at another folder and relabelling `qa_set.jsonl`.

## Configuration

All settings are environment variables (or `.env`); see [config.py](app/config.py).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | unset | Gemini key. Unset: retrieval-only answers with a notice. |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Gemini model for answers. |
| `QDRANT_URL` / `QDRANT_API_KEY` | unset | Qdrant server or Qdrant Cloud. Unset: embedded Qdrant. |
| `QDRANT_PATH` | `qdrant_data` | Embedded Qdrant's folder; `:memory:` keeps it in RAM. |
| `RERANK_ENABLED` | `true` | Cross-encoder reranking; when off, the reranker is never loaded. |
| `TOP_K` / `CANDIDATE_K` | `5` / `20` | Passages returned / fused candidates before reranking. |
| `ONNX_THREADS` | `0` | Threads per model; `0` uses the container's CPU quota when one is set. |
| `SEED_SAMPLE_DOCS` | `false` (`true` in Docker) | Load `sample_docs/` into the shared workspace at startup if it's empty. |
| `SHARED_READ_ONLY` | `false` | Only an authenticated operator can change the shared corpus. |
| `MAX_UPLOAD_MB` / `MAX_FILES_PER_UPLOAD` | `10` / `10` | Upload limits. |
| `MAX_CHUNKS_PER_WORKSPACE` / `MAX_TOTAL_CHUNKS` | `3000` / `0` | Per-workspace quota / server-wide cap (`0` = none). |
| `AUTH_ENABLED` / `JWT_SECRET` | `false` | Require a bearer JWT on write endpoints. |

## Design notes

- **Replace, don't append.** Point ids are deterministic UUIDv5s of the workspace, source and chunk index, and re-ingesting a source deletes its old chunks first. A shorter new version therefore leaves nothing stale, and ingesting twice is idempotent.
- **Workspaces are a payload filter.** Every chunk stores its workspace. Searches filter on "this workspace or shared" inside Qdrant, so isolation holds in both the dense and sparse search and in the document list.
- **Hybrid search.** Every query runs dense (semantic) and BM25 (lexical) search against the same collection, then fuses the ranked lists with RRF. Fusion is rank-based, so no cross-scale score normalisation is needed.
- **Reranking.** The fused top-`CANDIDATE_K` passages are re-scored by a cross-encoder that reads the question and passage together; only the top-`TOP_K` reach the LLM.
- **ONNX thread spinning.** Each query runs three ONNX sessions back to back. By default, onnxruntime's idle worker threads spin-wait after each call, which starved the next session: a hybrid + rerank query took about 1.1 s. Turning spinning off ([runtime.py](app/embed/runtime.py)) brought it to 0.25 s, a 4× speed-up with identical results.
- **Graceful degradation.** A missing key, a rate limit or a rejected key becomes a `notice` with the retrieved passages, never a 500.
- **Any document type.** One parser registry ([parsers.py](app/ingest/parsers.py)) serves uploads and `scripts/load_folder.py`. Adding a format is one function and one dict entry.

## Auth (optional)

Set `AUTH_ENABLED=true` and a strong `JWT_SECRET`. The write endpoints (`/ingest`, `/ingest/files`, `DELETE /documents`) then require `Authorization: Bearer <HS256 JWT>`; `/query` stays public. Mint a token with:

```bash
python scripts/make_token.py demo-user
```

The web UI sends `localStorage.RAG_TOKEN` as the bearer token, and `localStorage.RAG_API` points it at a backend on another host.

## Development

```bash
python -m venv .venv && . .venv/bin/activate     # .venv/Scripts/activate on Windows
pip install -r requirements-dev.txt              # light: tests use fakes, no models
ruff check .
pytest
```

65 tests cover chunking, RRF fusion, reranker ordering, retrieval metrics, JWT auth, the QA set, the API end to end (workspace isolation, replace-on-reingest, upload limits and quotas, read-only shared corpus, document deletion, retrieval-only fallback, SSE streaming), CPU-quota detection, and the real Qdrant store's workspace filters in embedded mode.

## Deployment

[`render.yaml`](render.yaml) is a Render Blueprint for a free web service that runs the Docker image: API and web UI, embedded Qdrant, and the sample corpus seeded at startup. In the Render dashboard choose **New → Blueprint**, pick this repository, and enter a `GEMINI_API_KEY` when asked. Pushes to `main` redeploy it. The [live demo](https://rag-microservice-29fz.onrender.com) is this Blueprint.

The free instance has 0.1 CPU and 512 MB and sleeps after 15 idle minutes, so the Blueprint turns cross-encoder reranking off (hybrid retrieval stays on) and keeps uploads small. Its disk isn't persistent: uploaded files last until the service restarts. For persistence, set `QDRANT_URL` to a Qdrant Cloud free cluster. For reranking, use an instance with at least one full CPU and set `RERANK_ENABLED=true`.

The image runs on any container host. It listens on `$PORT` (default 8000) and runs as a non-root user.
