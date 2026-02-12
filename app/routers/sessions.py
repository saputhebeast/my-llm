"""
Sessions router — CRUD for conversation sessions.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_session_service
from app.models.session import Session, SessionListResponse
from app.services.session_service import SessionService

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("", response_model=SessionListResponse)
async def list_sessions(
    session_service: SessionService = Depends(get_session_service),
) -> SessionListResponse:
    """List all active sessions."""
    return await session_service.list_sessions()


@router.get("/{session_id}", response_model=Session)
async def get_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service),
) -> Session:
    """Get a session with full message history."""
    session = await session_service.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return session


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    session_service: SessionService = Depends(get_session_service),
) -> dict:
    """Delete a session and its history."""
    deleted = await session_service.delete(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return {"deleted": True, "session_id": session_id}
