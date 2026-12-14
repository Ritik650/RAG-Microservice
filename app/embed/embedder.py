"""Dense embeddings via fastembed (ONNX Runtime; no torch).

The default, sentence-transformers/all-MiniLM-L6-v2, is the same model the service used
through sentence-transformers, run as ONNX: a far smaller install, less memory, and a
faster cold start. fastembed returns L2-normalised vectors, ready for cosine search.
The model loads lazily on first ``encode`` so importing the app (and tests) needs neither.
"""

from __future__ import annotations


class Embedder:
    def __init__(self, model_name: str, threads: int | None = None) -> None:
        self.model_name = model_name
        self.threads = threads  # None: onnxruntime's default
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            from app.embed.runtime import disable_thread_spinning

            disable_thread_spinning()

            self._model = TextEmbedding(self.model_name, threads=self.threads)
        return self._model

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into L2-normalised vectors (cosine-ready). Synchronous/CPU-bound."""
        return [v.tolist() for v in self._load().embed(texts, batch_size=32)]

    @property
    def dim(self) -> int:
        return len(self.encode(["dimension probe"])[0])
