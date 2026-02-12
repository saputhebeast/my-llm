"""
RAG router — document ingestion, querying, and RAG-enhanced chat.
"""

from fastapi import APIRouter, Depends

from app.dependencies import get_llm_service, get_rag_service
from app.models.chat import ChatRequest, ChatResponse
from app.models.rag import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RAGChatRequest,
)
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService

router = APIRouter(prefix="/api/rag", tags=["rag"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(
    request: IngestRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> IngestResponse:
    """Ingest a document into the vector store for RAG."""
    return await rag_service.ingest(
        doc_id=request.doc_id,
        text=request.text,
        metadata=request.metadata,
    )


@router.post("/query", response_model=QueryResponse)
async def query_documents(
    request: QueryRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> QueryResponse:
    """Search for similar documents in the vector store."""
    return await rag_service.query(
        question=request.question,
        top_k=request.top_k,
    )


@router.post("/chat", response_model=ChatResponse)
async def rag_chat(
    request: RAGChatRequest,
    rag_service: RAGService = Depends(get_rag_service),
    llm_service: LLMService = Depends(get_llm_service),
) -> ChatResponse:
    """Chat with automatic document context injection."""
    # Retrieve relevant documents
    query_result = await rag_service.query(request.message, top_k=request.top_k)

    # Build context prompt
    context = rag_service.build_context_prompt(query_result.results)

    # Create a chat request with context injected as system prompt
    chat_request = ChatRequest(
        message=request.message,
        session_id=request.session_id,
        system_prompt=context,
        model=request.model,
    )

    return await llm_service.chat(chat_request)


@router.delete("/documents/{doc_id}")
async def delete_document(
    doc_id: str,
    rag_service: RAGService = Depends(get_rag_service),
) -> dict:
    """Delete a document and its chunks from the vector store."""
    deleted = await rag_service.delete_document(doc_id)
    return {"doc_id": doc_id, "chunks_deleted": deleted}
