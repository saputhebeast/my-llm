"""
RAG service — document-aware conversations with ChromaDB.

ChromaDB stores document embeddings locally, no external API needed.
Supports ingest, query, and chat-with-context.
"""

from __future__ import annotations

import structlog

from app.config import settings
from app.models.rag import DocumentChunk, IngestResponse, QueryResponse

logger = structlog.get_logger()

# Chunk size for splitting documents
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


class RAGService:
    """Retrieval-Augmented Generation with ChromaDB vectors."""

    def __init__(self, collection_name: str = "documents") -> None:
        self._collection_name = collection_name
        self._collection = None

    def _get_collection(self):
        """Lazy-init ChromaDB collection."""
        if self._collection is None:
            import chromadb

            client = chromadb.PersistentClient(path=settings.chromadb_path)
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    async def ingest(self, doc_id: str, text: str, metadata: dict | None = None) -> IngestResponse:
        """
        Ingest a document by splitting into chunks and storing embeddings.

        ChromaDB handles embedding automatically using its default model.
        """
        chunks = self._split_text(text)
        collection = self._get_collection()

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {"doc_id": doc_id, "chunk_index": i, **(metadata or {})} for i in range(len(chunks))
        ]

        # Upsert (idempotent)
        collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
        )

        logger.info("rag_ingest", doc_id=doc_id, chunks=len(chunks))

        return IngestResponse(doc_id=doc_id, chunks=len(chunks))

    async def query(self, question: str, top_k: int = 3) -> QueryResponse:
        """Query for similar documents."""
        collection = self._get_collection()

        results = collection.query(
            query_texts=[question],
            n_results=top_k,
        )

        chunks = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                meta = results["metadatas"][0][i] if results["metadatas"] else {}
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Convert distance to similarity score

                chunks.append(
                    DocumentChunk(
                        doc_id=meta.get("doc_id", "unknown"),
                        text=doc,
                        score=round(score, 4),
                        metadata=meta,
                    )
                )

        return QueryResponse(results=chunks, query=question)

    def build_context_prompt(self, docs: list[DocumentChunk]) -> str:
        """Build a context string from retrieved documents for RAG chat."""
        if not docs:
            return ""

        context_parts = []
        for doc in docs:
            context_parts.append(f"[Source: {doc.doc_id}]\n{doc.text}")

        return (
            "Use the following context to answer the user's question. "
            "If the context doesn't contain relevant information, say so.\n\n"
            "---\n" + "\n---\n".join(context_parts) + "\n---"
        )

    def _split_text(
        self, text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
    ) -> list[str]:
        """Split text into overlapping chunks."""
        # Clean up the text
        text = text.strip()
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            # Try to break at sentence boundary
            if end < len(text):
                last_period = chunk.rfind(".")
                last_newline = chunk.rfind("\n")
                break_point = max(last_period, last_newline)
                if break_point > chunk_size // 2:
                    chunk = chunk[: break_point + 1]
                    end = start + break_point + 1

            chunks.append(chunk.strip())
            start = end - overlap

        return [c for c in chunks if c]

    async def delete_document(self, doc_id: str) -> int:
        """Delete all chunks for a document."""
        collection = self._get_collection()

        # Get all IDs for this document
        results = collection.get(
            where={"doc_id": doc_id},
        )

        if results["ids"]:
            collection.delete(ids=results["ids"])
            logger.info("rag_delete", doc_id=doc_id, chunks=len(results["ids"]))
            return len(results["ids"])
        return 0
