"""
Semantic long-term memory store: ChromaDB "memories" collection.
Isolated by user_id; supports cross-session semantic retrieval.
"""
import os
import time
from typing import List
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from app.config import settings
from app.core.embedder import Embedder

MEMORY_COLLECTION = "memories"


class MemoryStore:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=MEMORY_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = None  # lazy — only loaded when retrieve/store is called
        self._initialized = True
        logger.info(f"MemoryStore initialised, existing memory entries: {self._col.count()}")

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    # ── Write ─────────────────────────────────────────────────────────────────

    def store(
        self,
        user_id: str,
        content: str,
        session_id: str = "",
        memory_type: str = "fact",
    ):
        """Store one memory entry (fact or summary)."""
        try:
            embedding = self.embedder.embed_query(content).tolist()
            self._col.add(
                documents=[content],
                embeddings=[embedding],
                metadatas=[{
                    "user_id": user_id,
                    "session_id": session_id,
                    "type": memory_type,
                    "timestamp": time.time(),
                }],
                ids=[f"{user_id}_{uuid4().hex[:8]}"],
            )
            logger.debug(f"[Memory] Stored for user={user_id} type={memory_type}: {content[:60]}")
        except Exception as e:
            logger.warning(f"[Memory] store failed: {e}")

    # ── Retrieve ──────────────────────────────────────────────────────────────

    def retrieve(self, user_id: str, query: str, top_k: int = None) -> List[str]:
        """Semantically retrieve relevant memories for a user; returns a list of content strings."""
        k = top_k or settings.memory_top_k
        try:
            total = self._col.count()
            if total == 0:
                return []
            embedding = self.embedder.embed_query(query).tolist()
            results = self._col.query(
                query_embeddings=[embedding],
                n_results=min(k, total),
                where={"user_id": user_id},
                include=["documents"],
            )
            docs = results["documents"][0] if results["documents"] else []
            logger.debug(f"[Memory] user={user_id} retrieved {len(docs)} memories")
            return docs
        except Exception as e:
            logger.warning(f"[Memory] retrieve failed: {e}")
            return []

    # ── Query / Delete ────────────────────────────────────────────────────────

    def get_all(self, user_id: str) -> List[dict]:
        """Return all memories for a user (for API display)."""
        try:
            results = self._col.get(
                where={"user_id": user_id},
                include=["documents", "metadatas"],
            )
            return [
                {"content": doc, "metadata": meta}
                for doc, meta in zip(results["documents"], results["metadatas"])
            ]
        except Exception as e:
            logger.warning(f"[Memory] get_all failed: {e}")
            return []

    def delete_user(self, user_id: str) -> int:
        """Delete all memories for a user (GDPR erasure)."""
        try:
            results = self._col.get(where={"user_id": user_id}, include=["documents"])
            ids = results["ids"]
            if ids:
                self._col.delete(ids=ids)
            logger.info(f"[Memory] Deleted {len(ids)} memories for user={user_id}")
            return len(ids)
        except Exception as e:
            logger.warning(f"[Memory] delete_user failed: {e}")
            return 0
