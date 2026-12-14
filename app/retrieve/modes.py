"""The three retrieval configurations, shared by /query and the evaluation harness:

- "dense":         dense vectors only
- "hybrid":        dense + BM25 fused with RRF
- "hybrid_rerank": hybrid candidates re-scored by the cross-encoder
"""

from __future__ import annotations

from typing import Literal

from fastapi.concurrency import run_in_threadpool

from app.retrieve.dense import dense_search
from app.retrieve.hybrid import hybrid_search

Mode = Literal["dense", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("dense", "hybrid", "hybrid_rerank")


def available_modes(settings) -> tuple[Mode, ...]:
    """The modes this server runs: without RERANK_ENABLED the cross-encoder never loads."""
    return MODES if settings.rerank_enabled else ("dense", "hybrid")


async def retrieve(
    mode: Mode, question: str, deps, settings, top_k: int, scope=None
) -> list[dict]:
    """Up to ``top_k`` passages for ``question`` with the given configuration."""
    embedder, sparse_encoder, store, reranker = deps
    if mode == "dense":
        return await dense_search(question, embedder, store, top_k, scope=scope)
    candidates = await hybrid_search(
        question,
        embedder,
        sparse_encoder,
        store,
        limit=max(settings.candidate_k, top_k),
        rrf_k=settings.rrf_k,
        scope=scope,
    )
    if mode == "hybrid_rerank":
        return await run_in_threadpool(reranker.rerank, question, candidates, top_k)
    return candidates[:top_k]
