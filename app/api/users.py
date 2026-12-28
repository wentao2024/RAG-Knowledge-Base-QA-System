"""
User memory management API.
"""
from fastapi import APIRouter
from loguru import logger

router = APIRouter(prefix="/users", tags=["Users"])

_memory_store = None
_session_manager = None


def _get():
    global _memory_store, _session_manager
    if _memory_store is None:
        from app.config import settings
        from app.core.memory_store import MemoryStore
        from app.core.redis_session_manager import RedisSessionManager
        _memory_store = MemoryStore()
        _session_manager = RedisSessionManager(settings.redis_url, ttl=settings.session_ttl)
    return _memory_store, _session_manager


@router.get("/{user_id}/memory")
async def get_user_memory(user_id: str):
    """Retrieve all accumulated memories and summary for a user."""
    memory_store, session_mgr = _get()
    memories = memory_store.get_all(user_id)
    summary = session_mgr.get_user_summary(user_id)
    sessions = session_mgr.get_user_sessions(user_id)
    total_turns = session_mgr.get_user_total_turns(user_id)
    return {
        "user_id": user_id,
        "total_turns": total_turns,
        "sessions": list(sessions),
        "summary": summary,
        "memories": memories,
        "memory_count": len(memories),
    }


@router.delete("/{user_id}/memory")
async def clear_user_memory(user_id: str):
    """Clear all memories for a user (GDPR compliance)."""
    memory_store, session_mgr = _get()
    deleted = memory_store.delete_user(user_id)
    session_mgr.clear_user_data(user_id)
    logger.info(f"Memories cleared for user {user_id}, deleted {deleted} entries")
    return {"message": f"Memories cleared for user {user_id}", "deleted_memories": deleted}
