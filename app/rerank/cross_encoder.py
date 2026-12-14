"""Cross-encoder reranking: jointly score (query, passage) pairs for precision.

Applied only to the small fused candidate set, so the extra cost is bounded. Runs the
ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2 through fastembed (no torch).
The model loads lazily so importing the app (and tests) needs neither.
"""

from __future__ import annotations


class CrossEncoderReranker:
    def __init__(self, model_name: str, threads: int | None = None) -> None:
        self.model_name = model_name
        self.threads = threads  # None: onnxruntime's default
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            from app.embed.runtime import disable_thread_spinning

            disable_thread_spinning()

            self._model = TextCrossEncoder(self.model_name, threads=self.threads)
        return self._model

    def rerank(self, question: str, hits: list[dict], top_k: int) -> list[dict]:
        """Re-score hits with the cross-encoder and return the top_k best.

        Synchronous/CPU-bound — call via run_in_threadpool. ``score`` on the
        returned hits is the cross-encoder relevance score (a logit: higher is better).
        """
        if not hits:
            return []
        scores = list(self._load().rerank(question, [h["text"] for h in hits]))
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [{**h, "score": float(s)} for h, s in ranked[:top_k]]
