import json
import uuid

import redis.asyncio as redis

from app.config.config import REDIS_URL, SESSION_TTL

_pool: redis.Redis | None = None


def get_redis() -> redis.Redis:
    global _pool
    if _pool is None:
        _pool = redis.from_url(REDIS_URL, decode_responses=True)
    return _pool


async def create_session() -> str:
    """Create a new session with empty chat history, return session_id."""
    session_id = uuid.uuid4().hex
    r = get_redis()
    await r.setex(f"session:{session_id}", SESSION_TTL, json.dumps([]))
    return session_id


async def get_chat_history(session_id: str) -> list | None:
    """Get chat history for a session. Returns None if expired/missing."""
    r = get_redis()
    data = await r.get(f"session:{session_id}")
    if data is None:
        return None
    return json.loads(data)


async def append_to_history(session_id: str, role: str, content: str):
    """Append a message to session history and refresh TTL."""
    r = get_redis()
    key = f"session:{session_id}"
    data = await r.get(key)
    history = json.loads(data) if data else []
    history.append({"role": role, "content": content})
    await r.setex(key, SESSION_TTL, json.dumps(history))
