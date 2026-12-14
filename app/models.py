"""Pydantic request/response schemas for the API surface."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    source: str = Field(..., description="Stable identifier for the doc (path, URL, or title).")
    text: str = Field(..., description="Raw document text to be chunked and embedded.")


class IngestRequest(BaseModel):
    documents: list[Document]


class IngestResponse(BaseModel):
    documents: int
    chunks_upserted: int
    collection: str
    workspace: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    stream: bool = False
    mode: Literal["dense", "hybrid", "hybrid_rerank"] | None = Field(
        default=None, description="Retrieval configuration; default hybrid_rerank "
        "(or hybrid when RERANK_ENABLED=false)."
    )
    sources: list[str] | None = Field(
        default=None, description="Only search these documents (by source name)."
    )


class Citation(BaseModel):
    id: str
    source: str
    chunk_index: int
    score: float
    snippet: str
    shared: bool = False


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    mode: str
    notice: str | None = Field(
        default=None, description="Set when no answer could be generated, e.g. no Gemini "
        "key on the server; the citations are still the best-matching passages."
    )


class DocumentInfo(BaseModel):
    source: str
    chunks: int
    shared: bool


class DocumentList(BaseModel):
    workspace: str
    documents: list[DocumentInfo]
