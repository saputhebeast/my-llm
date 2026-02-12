"""
LLM service — orchestrates provider + sessions.

This is the core service that handles chat requests:
1. Loads session history (if session_id provided)
2. Builds the full message list (system + history + new message)
3. Calls the LLM provider
4. Saves the exchange to session memory
5. Returns the response
"""

from collections.abc import AsyncIterator

import structlog

from app.models.chat import ChatMessage, ChatRequest, ChatResponse, StreamChunk, TokenUsage
from app.providers.ollama_provider import OllamaProvider
from app.services.cache_service import PromptCache
from app.services.model_router import ModelRouter
from app.services.session_service import SessionService

logger = structlog.get_logger()


class LLMService:
    """Core LLM service — ties providers, sessions, routing, and caching together."""

    def __init__(
        self,
        provider: OllamaProvider,
        session_service: SessionService,
        model_router: ModelRouter | None = None,
        prompt_cache: PromptCache | None = None,
    ) -> None:
        self._provider = provider
        self._sessions = session_service
        self._router = model_router
        self._cache = prompt_cache

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        Handle a chat request with routing, caching, and session memory.

        Flow:
        1. Route to optimal model
        2. Check prompt cache (non-session requests only)
        3. Build message list (system prompt + history + user message)
        4. Call LLM
        5. Cache response + save to session
        """
        # Route to the right model
        model = request.model or self._provider._default_model
        if self._router:
            model = self._router.route(task_type=request.task_type, explicit_model=request.model)

        messages = await self._build_messages(request)

        # Check cache for non-session requests
        if self._cache and not request.session_id:
            cache_key = self._cache.hash_prompt(messages, model)
            cached = await self._cache.get(cache_key)
            if cached:
                logger.info("cache_hit", model=model)
                return ChatResponse(
                    reply=cached,
                    session_id=None,
                    model=model,
                    usage=TokenUsage(),
                )
        else:
            cache_key = None

        logger.info(
            "chat_request",
            session_id=request.session_id,
            model=model,
            message_count=len(messages),
        )

        reply, usage = await self._provider.chat(
            messages=messages,
            model=model,
            temperature=request.temperature,
            response_format=request.response_format,
        )

        # Cache the response
        if self._cache and cache_key:
            await self._cache.set(cache_key, reply)

        # Save to session if session_id provided
        if request.session_id:
            await self._save_exchange(
                session_id=request.session_id,
                user_message=request.message,
                assistant_reply=reply,
                usage=usage,
                system_prompt=request.system_prompt,
            )

        logger.info(
            "chat_response",
            session_id=request.session_id,
            model=model,
            tokens=usage.total_tokens,
        )

        return ChatResponse(
            reply=reply,
            session_id=request.session_id,
            model=model,
            usage=usage,
        )

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[StreamChunk]:
        """
        Stream a chat response with optional session memory.

        Yields StreamChunks as they arrive, then a final chunk with usage info.
        """
        messages = await self._build_messages(request)
        model = request.model or self._provider._default_model
        full_reply = ""

        logger.info(
            "stream_request",
            session_id=request.session_id,
            model=model,
        )

        async for content in self._provider.chat_stream(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
        ):
            full_reply += content
            yield StreamChunk(
                content=content,
                done=False,
                session_id=request.session_id,
                model=model,
            )

        # Save to session after streaming completes
        if request.session_id:
            await self._save_exchange(
                session_id=request.session_id,
                user_message=request.message,
                assistant_reply=full_reply,
                usage=TokenUsage(),  # Streaming doesn't provide token counts
                system_prompt=request.system_prompt,
            )

        # Final chunk
        yield StreamChunk(
            content="",
            done=True,
            session_id=request.session_id,
            model=model,
        )

    async def _build_messages(self, request: ChatRequest) -> list[ChatMessage]:
        """Build the full message list for the LLM."""
        messages: list[ChatMessage] = []

        if request.session_id:
            # Get history from session (includes system prompt if set)
            messages = await self._sessions.get_messages_for_prompt(
                session_id=request.session_id,
                system_prompt=request.system_prompt,
            )
        elif request.system_prompt:
            # No session, but system prompt provided
            messages.append(ChatMessage(role="system", content=request.system_prompt))

        # Add the new user message
        messages.append(ChatMessage(role="user", content=request.message))
        return messages

    async def _save_exchange(
        self,
        session_id: str,
        user_message: str,
        assistant_reply: str,
        usage: TokenUsage,
        system_prompt: str | None = None,
    ) -> None:
        """Save both sides of the exchange to session memory."""
        # Ensure session exists with system prompt
        session = await self._sessions.get(session_id)
        if not session:
            await self._sessions.create(
                session_id=session_id,
                system_prompt=system_prompt,
            )

        # Save user message
        await self._sessions.add_message(session_id, ChatMessage(role="user", content=user_message))
        # Save assistant reply
        await self._sessions.add_message(
            session_id, ChatMessage(role="assistant", content=assistant_reply)
        )
        # Update token usage
        await self._sessions.update_usage(session_id, usage)
