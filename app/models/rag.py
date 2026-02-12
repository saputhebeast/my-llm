"""
RAG schemas — request/response models for document-aware conversations.
"""

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    """Request to ingest a document into the vector store."""

    doc_id: str = Field(..., min_length=1, description="Unique document identifier")
    text: str = Field(..., min_length=1, description="Document text content")
    metadata: dict = Field(default_factory=dict, description="Optional metadata")


class IngestResponse(BaseModel):
    """Response after ingesting a document."""

    doc_id: str
    chunks: int = Field(description="Number of chunks stored")
    status: str = "ingested"


class QueryRequest(BaseModel):
    """Request to query similar documents."""

    question: str = Field(..., min_length=1, description="Search query")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of results")


class DocumentChunk(BaseModel):
    """A retrieved document chunk with relevance score."""

    doc_id: str
    text: str
    score: float
    metadata: dict = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """Response from a document query."""

    results: list[DocumentChunk]
    query: str


class RAGChatRequest(BaseModel):
    """Chat request with automatic RAG context injection."""

    message: str = Field(..., min_length=1, description="User message")
    session_id: str | None = Field(default=None, description="Session ID for memory")
    top_k: int = Field(default=3, ge=1, le=10, description="Context docs to inject")
    model: str | None = Field(default=None, description="Override model")
