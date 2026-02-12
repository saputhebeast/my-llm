"""
Chat router — POST /api/chat and POST /api/chat/stream
"""

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.dependencies import get_llm_service
from app.models.chat import ChatRequest, ChatResponse
from app.services.llm_service import LLMService

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    llm_service: LLMService = Depends(get_llm_service),
) -> ChatResponse:
    """
    Send a chat message and get a response.

    Optionally provide a `session_id` to enable conversation memory.
    The service will load previous messages from the session and
    include them in the LLM context.
    """
    return await llm_service.chat(request)


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    llm_service: LLMService = Depends(get_llm_service),
) -> EventSourceResponse:
    """
    Stream a chat response via Server-Sent Events (SSE).

    Each event contains a JSON chunk with `content` and `done` fields.
    The final event has `done: true`.
    """

    async def event_generator():
        async for chunk in llm_service.chat_stream(request):
            yield {"data": chunk.model_dump_json()}

    return EventSourceResponse(event_generator())
