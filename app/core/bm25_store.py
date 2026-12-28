"""
BM25 sparse retrieval using jieba tokenisation + rank_bm25.
Supports incremental updates and persistence.
"""
import os
import pickle
import threading
from typing import List, Dict, Any, Optional, Tuple
import jieba
import jieba.analyse
from rank_bm25 import BM25Okapi
from loguru import logger
from app.config import settings
from app.core.document_processor import Chunk

BM25_INDEX_PATH = os.path.join(settings.chroma_persist_dir, "bm25_index.pkl")

# Load custom dictionary if available
jieba.setLogLevel("ERROR")


def _tokenize(text: str) -> List[str]:
    """Tokenise text with jieba; lowercase and remove single-character tokens."""
    tokens = jieba.lcut(text.lower())
    tokens = [t.strip() for t in tokens if len(t.strip()) > 1]
    return tokens


class BM25Store:
    """Singleton: uploads and the retriever share one index, so new documents are searchable at once."""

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
            self._set_index([], [])
            self._load()
            self._initialized = True

    def _set_index(self, documents: List[Dict[str, Any]], tokenized_corpus: List[List[str]]) -> None:
        self.documents = documents
        self.tokenized_corpus = tokenized_corpus
        bm25 = BM25Okapi(tokenized_corpus) if any(tokenized_corpus) else None
        # Queries run in worker threads. They read this pair in one step, so an upload
        # or delete in progress can never pair the scores with the wrong documents.
        self._index: Tuple[List[Dict[str, Any]], Optional[BM25Okapi]] = (documents, bm25)

    # ─── Persistence ───────────────────────────────────────────────────────────

    def _load(self):
        if os.path.exists(BM25_INDEX_PATH):
            try:
                with open(BM25_INDEX_PATH, "rb") as f:
                    data = pickle.load(f)
                # Indexes saved by earlier versions kept the original case
                corpus = [[t.lower() for t in tokens] for tokens in data["tokenized_corpus"]]
                self._set_index(data["documents"], corpus)
                logger.info(f"BM25 index loaded, document count: {len(self.documents)}")
            except Exception as e:
                logger.warning(f"BM25 index load failed, recreating: {e}")

    def _save(self):
        os.makedirs(os.path.dirname(BM25_INDEX_PATH), exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(
                {
                    "documents": self.documents,
                    "tokenized_corpus": self.tokenized_corpus,
                },
                f,
            )

    # ─── Write ─────────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: List[Chunk]) -> None:
        new_docs = [{"id": c.id, "content": c.content, "metadata": c.metadata} for c in chunks]
        new_tokens = [_tokenize(c.content) for c in chunks]
        with self._lock:
            self._set_index(self.documents + new_docs, self.tokenized_corpus + new_tokens)
            self._save()
        logger.info(f"BM25 added {len(chunks)} chunks, total: {len(self.documents)}")

    # ─── Query ─────────────────────────────────────────────────────────────────

    def query(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or settings.top_k
        documents, bm25 = self._index
        if bm25 is None:
            return []
        query_tokens = _tokenize(query)
        scores = bm25.get_scores(query_tokens)

        # Take top_k
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        results = []
        for idx, score in indexed:
            if score > 0:
                doc = documents[idx]
                results.append(
                    {
                        "content": doc["content"],
                        "metadata": doc["metadata"],
                        "score": float(score),
                    }
                )
        return results

    # ─── Delete ────────────────────────────────────────────────────────────────

    def delete_by_doc_id(self, doc_id: str) -> int:
        with self._lock:
            kept = [
                (doc, tokens)
                for doc, tokens in zip(self.documents, self.tokenized_corpus)
                if doc["metadata"].get("doc_id") != doc_id
            ]
            deleted = len(self.documents) - len(kept)
            self._set_index([doc for doc, _ in kept], [tokens for _, tokens in kept])
            self._save()
        logger.info(f"BM25 deleted doc_id={doc_id}, {deleted} chunks removed")
        return deleted
