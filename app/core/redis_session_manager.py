"""
Redis-backed session manager.
Automatically falls back to in-memory storage when Redis is unavailable;
fully interface-compatible with the original SessionManager.
"""
import json
import time
from collections import OrderedDict
from typing import List, Optional

from loguru import logger

from app.models.schemas import Message, MessageRole


def _make_redis(redis_url: str):
    try:
        import redis as redis_lib
        client = redis_lib.from_url(redis_url, decode_responses=True, socket_connect_timeout=2)
        client.ping()
        logger.info(f"Redis connected: {redis_url}")
        return client
    except Exception as e:
        logger.warning(f"Redis connection failed, falling back to in-memory storage: {e}")
        return None


class RedisSessionManager:
    """
    Dual-mode session manager:
    - Redis available: messages persisted to a Redis List with 7-day TTL.
    - Redis unavailable: falls back to an in-memory OrderedDict (same behaviour as SessionManager).
    """

    def __init__(self, redis_url: str, max_history: int = 20, ttl: int = 604800):
        self.max_history = max_history
        self.ttl = ttl
        self._redis = _make_redis(redis_url)
        self._mem: OrderedDict = OrderedDict()  # in-memory fallback

    @property
    def _use_redis(self) -> bool:
        return self._redis is not None

    # ── Session messages ──────────────────────────────────────────────────────

    def get_history(self, session_id: str) -> List[Message]:
        if self._use_redis:
            try:
                raw = self._redis.lrange(f"session:{session_id}:messages", 0, -1)
                return [Message(**json.loads(m)) for m in raw]
            except Exception as e:
                logger.warning(f"Redis get_history failed: {e}")
                return []
        session = self._mem.get(session_id, {})
        return session.get("messages", [])

    def add_turn(self, session_id: str, user_msg: str, assistant_msg: str):
        if self._use_redis:
            try:
                msg_key = f"session:{session_id}:messages"
                meta_key = f"session:{session_id}:meta"
                pipe = self._redis.pipeline()
                pipe.rpush(msg_key, json.dumps({"role": "user", "content": user_msg}))
                pipe.rpush(msg_key, json.dumps({"role": "assistant", "content": assistant_msg}))
                pipe.ltrim(msg_key, -(self.max_history * 2), -1)
                pipe.expire(msg_key, self.ttl)
                pipe.hincrby(meta_key, "total_turns", 1)
                pipe.hset(meta_key, "updated_at", str(time.time()))
                pipe.expire(meta_key, self.ttl)
                pipe.execute()
                return
            except Exception as e:
                logger.warning(f"Redis add_turn failed: {e}")

        # In-memory fallback
        if session_id not in self._mem:
            self._mem[session_id] = {"messages": [], "total_turns": 0, "created_at": time.time()}
        s = self._mem[session_id]
        s["messages"].append(Message(role=MessageRole.user, content=user_msg))
        s["messages"].append(Message(role=MessageRole.assistant, content=assistant_msg))
        if len(s["messages"]) > self.max_history * 2:
            s["messages"] = s["messages"][-(self.max_history * 2):]
        s["total_turns"] = s.get("total_turns", 0) + 1
        s["updated_at"] = time.time()
        self._mem.move_to_end(session_id)

    def get_turn_count(self, session_id: str) -> int:
        if self._use_redis:
            try:
                count = self._redis.hget(f"session:{session_id}:meta", "total_turns")
                return int(count) if count else 0
            except Exception:
                return 0
        return self._mem.get(session_id, {}).get("total_turns", 0)

    def total_turns(self, session_id: str) -> int:
        return self.get_turn_count(session_id)

    def clear_session(self, session_id: str):
        if self._use_redis:
            try:
                self._redis.delete(
                    f"session:{session_id}:messages",
                    f"session:{session_id}:meta",
                )
            except Exception as e:
                logger.warning(f"Redis clear_session failed: {e}")
        self._mem.pop(session_id, None)

    def get_session_info(self, session_id: str) -> Optional[dict]:
        if self._use_redis:
            try:
                meta = self._redis.hgetall(f"session:{session_id}:meta")
                return meta if meta else None
            except Exception:
                return None
        return self._mem.get(session_id)

    def list_sessions(self) -> List[str]:
        if self._use_redis:
            try:
                keys = self._redis.keys("session:*:meta")
                return [k.split(":")[1] for k in keys]
            except Exception:
                return []
        return list(self._mem.keys())

    # ── User-level operations ─────────────────────────────────────────────────

    def register_session_for_user(self, user_id: str, session_id: str):
        if self._use_redis:
            try:
                key = f"user:{user_id}:sessions"
                self._redis.sadd(key, session_id)
                self._redis.expire(key, self.ttl)
            except Exception as e:
                logger.warning(f"register_session_for_user failed: {e}")

    def get_user_sessions(self, user_id: str) -> List[str]:
        if self._use_redis:
            try:
                return list(self._redis.smembers(f"user:{user_id}:sessions"))
            except Exception:
                return []
        return []

    def get_user_summary(self, user_id: str) -> Optional[str]:
        if self._use_redis:
            try:
                return self._redis.get(f"user:{user_id}:summary")
            except Exception:
                return None
        return None

    def set_user_summary(self, user_id: str, summary: str):
        if self._use_redis:
            try:
                self._redis.setex(f"user:{user_id}:summary", self.ttl, summary)
            except Exception as e:
                logger.warning(f"set_user_summary failed: {e}")

    def get_user_total_turns(self, user_id: str) -> int:
        if self._use_redis:
            try:
                count = self._redis.hget(f"user:{user_id}:meta", "total_turns")
                return int(count) if count else 0
            except Exception:
                return 0
        return 0

    def increment_user_turns(self, user_id: str):
        if self._use_redis:
            try:
                meta_key = f"user:{user_id}:meta"
                self._redis.hincrby(meta_key, "total_turns", 1)
                self._redis.hsetnx(meta_key, "first_seen", str(time.time()))
                self._redis.expire(meta_key, self.ttl)
            except Exception as e:
                logger.warning(f"increment_user_turns failed: {e}")

    def clear_user_data(self, user_id: str):
        if self._use_redis:
            try:
                self._redis.delete(
                    f"user:{user_id}:summary",
                    f"user:{user_id}:sessions",
                    f"user:{user_id}:meta",
                )
            except Exception as e:
                logger.warning(f"clear_user_data failed: {e}")
