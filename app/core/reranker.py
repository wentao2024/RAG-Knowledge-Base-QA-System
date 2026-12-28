"""
Cross-encoder reranker: re-scores RRF candidates with a bi-encoder-free approach.
Default model: BAAI/bge-reranker-base (Chinese + English).
Runs in a thread executor so it doesn't block the event loop.
"""
from typing import List, Dict, Any
from sentence_transformers import CrossEncoder
from loguru import logger
from app.config import settings


class Reranker:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        logger.info(f"Loading reranker model: {settings.reranker_model}")
        self.model = CrossEncoder(settings.reranker_model)
        self._initialized = True
        logger.info("Reranker loaded successfully")

    def rerank(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        top_k: int = None,
    ) -> List[Dict[str, Any]]:
        """
        Re-score and sort candidate documents.

        Called after RRF fusion; the input candidate set is typically top_k*3
        and the output is the final top_k results.
        """
        if not docs:
            return docs
        k = top_k or len(docs)
        pairs = [(query, doc["content"]) for doc in docs]
        scores = self.model.predict(pairs, show_progress_bar=False)

        ranked = sorted(
            zip(scores.tolist(), docs),
            key=lambda x: x[0],
            reverse=True,
        )
        results = []
        for rerank_score, doc in ranked[:k]:
            doc = doc.copy()
            doc["rerank_score"] = round(float(rerank_score), 6)
            doc["score"] = doc["rerank_score"]
            results.append(doc)

        if results:
            logger.debug(
                f"Reranker: {len(docs)} → {len(results)} results, "
                f"top_score={results[0]['rerank_score']:.4f}"
            )
        return results
