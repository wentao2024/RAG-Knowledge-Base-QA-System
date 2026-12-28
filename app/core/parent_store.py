"""
Persistent storage for parent chunks.

Parent-Child retrieval strategy:
  - Vector store / BM25 holds small chunks (child, ~150 chars) → high embedding precision.
  - This store holds large chunks (parent, ~512 chars) → expanded and fed to the LLM after retrieval.
"""
import json
import os
import threading
from typing import Dict, List, Optional

from loguru import logger

from app.config import settings
from app.core.document_processor import Chunk


class ParentStore:
    """
    JSON-file-backed KV store for parent chunks. key=parent_id, value={content, metadata}.
    Singleton: uploads and the retriever share one copy, so new parents can be expanded at once.
    """

    _instance = None
    _lock = threading.RLock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        with self._lock:
            if self._initialized:
                return
            self._path = os.path.join(settings.chroma_persist_dir, "parent_chunks.json")
            self._data: Dict[str, Dict] = {}
            self._load()
            self._initialized = True

    # ─── Persistence ───────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(self._path):
            try:
                with open(self._path, encoding="utf-8") as f:
                    self._data = json.load(f)
                logger.info(f"ParentStore loaded, parent chunk count: {len(self._data)}")
            except Exception as e:
                logger.warning(f"ParentStore load failed, resetting: {e}")
                self._data = {}

    def _save(self):
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False)

    # ─── Write ─────────────────────────────────────────────────────────────────

    def add_parents(self, chunks: List[Chunk]) -> None:
        for chunk in chunks:
            self._data[chunk.id] = {
                "content": chunk.content,
                "metadata": chunk.metadata,
            }
        self._save()
        logger.info(f"ParentStore wrote {len(chunks)} parent chunks, total: {len(self._data)}")

    # ─── Query ─────────────────────────────────────────────────────────────────

    def get(self, parent_id: str) -> Optional[Dict]:
        return self._data.get(parent_id)

    # ─── Delete ────────────────────────────────────────────────────────────────

    def delete_by_doc_id(self, doc_id: str) -> int:
        to_delete = [
            k for k, v in self._data.items()
            if v.get("metadata", {}).get("doc_id") == doc_id
        ]
        for k in to_delete:
            del self._data[k]
        if to_delete:
            self._save()
        logger.info(f"ParentStore deleted doc_id={doc_id}, {len(to_delete)} parent chunks removed")
        return len(to_delete)

    def count(self) -> int:
        return len(self._data)
