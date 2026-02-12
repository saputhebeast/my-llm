"""
Session service — manages conversation memory in Redis.

Each session stores a list of messages with a sliding window
to control context size. Sessions expire after a configurable TTL.
"""

from datetime import UTC, datetime

import redis.asyncio as redis
import structlog

from app.config import settings
from app.models.chat import ChatMessage, TokenUsage
from app.models.session import Session, SessionListResponse, SessionSummary

logger = structlog.get_logger()

# Redis key prefixes
SESSION_PREFIX = "llm:session:"
SESSION_INDEX = "llm:sessions"


class SessionService:
    """Manages conversation sessions in Redis."""

    def __init__(self, redis_client: redis.Redis) -> None:
        self._redis = redis_client
        self._ttl = settings.session_ttl
        self._max_messages = settings.max_session_messages

    def _key(self, session_id: str) -> str:
        """Build Redis key for a session."""
        return f"{SESSION_PREFIX}{session_id}"

    async def get(self, session_id: str) -> Session | None:
        """Get a session by ID. Returns None if not found."""
        data = await self._redis.get(self._key(session_id))
        if not data:
            return None
        return Session.model_validate_json(data)

    async def save(self, session: Session) -> None:
        """Save a session to Redis with TTL."""
        session.updated_at = datetime.now(UTC)
        key = self._key(session.session_id)

        await self._redis.setex(
            key,
            self._ttl,
            session.model_dump_json(),
        )
        # Track session in index
        await self._redis.sadd(SESSION_INDEX, session.session_id)
        logger.debug("session_saved", session_id=session.session_id)

    async def create(
        self,
        session_id: str,
        system_prompt: str | None = None,
        model: str | None = None,
    ) -> Session:
        """Create a new session."""
        now = datetime.now(UTC)
        session = Session(
            session_id=session_id,
            system_prompt=system_prompt,
            model=model,
            created_at=now,
            updated_at=now,
        )
        await self.save(session)
        logger.info("session_created", session_id=session_id)
        return session

    async def add_message(self, session_id: str, message: ChatMessage) -> Session:
        """
        Add a message to a session. Applies sliding window if needed.
        Creates session if it doesn't exist.
        """
        session = await self.get(session_id)
        if not session:
            session = await self.create(session_id)

        session.messages.append(message)
        session.message_count = len(session.messages)

        # Sliding window: keep system messages + last N user/assistant messages
        if len(session.messages) > self._max_messages:
            system_msgs = [m for m in session.messages if m.role == "system"]
            other_msgs = [m for m in session.messages if m.role != "system"]
            # Keep last (max - system count) non-system messages
            keep_count = self._max_messages - len(system_msgs)
            session.messages = system_msgs + other_msgs[-keep_count:]
            logger.debug(
                "session_window_trimmed",
                session_id=session_id,
                kept=len(session.messages),
            )

        await self.save(session)
        return session

    async def update_usage(self, session_id: str, usage: TokenUsage) -> None:
        """Accumulate token usage for a session."""
        session = await self.get(session_id)
        if not session:
            return

        session.total_usage.prompt_tokens += usage.prompt_tokens
        session.total_usage.completion_tokens += usage.completion_tokens
        session.total_usage.total_tokens += usage.total_tokens
        await self.save(session)

    async def delete(self, session_id: str) -> bool:
        """Delete a session. Returns True if found and deleted."""
        key = self._key(session_id)
        deleted = await self._redis.delete(key)
        await self._redis.srem(SESSION_INDEX, session_id)
        if deleted:
            logger.info("session_deleted", session_id=session_id)
        return deleted > 0

    async def list_sessions(self) -> SessionListResponse:
        """List all active sessions (summaries only)."""
        session_ids = await self._redis.smembers(SESSION_INDEX)
        summaries: list[SessionSummary] = []

        for sid_bytes in session_ids:
            sid = sid_bytes.decode() if isinstance(sid_bytes, bytes) else sid_bytes
            session = await self.get(sid)
            if session:
                summaries.append(
                    SessionSummary(
                        session_id=session.session_id,
                        message_count=session.message_count,
                        model=session.model,
                        created_at=session.created_at,
                        updated_at=session.updated_at,
                    )
                )
            else:
                # Session expired but still in index — clean up
                await self._redis.srem(SESSION_INDEX, sid)

        # Sort by most recently updated
        summaries.sort(key=lambda s: s.updated_at, reverse=True)

        return SessionListResponse(sessions=summaries, total=len(summaries))

    async def get_messages_for_prompt(
        self, session_id: str, system_prompt: str | None = None
    ) -> list[ChatMessage]:
        """
        Get the message history for building an LLM prompt.
        Optionally prepends a system prompt.
        """
        session = await self.get(session_id)
        messages: list[ChatMessage] = []

        # System prompt: use request override > session default
        prompt = system_prompt or (session.system_prompt if session else None)
        if prompt:
            messages.append(ChatMessage(role="system", content=prompt))

        if session:
            # Add non-system messages from history
            messages.extend(m for m in session.messages if m.role != "system")

        return messages
