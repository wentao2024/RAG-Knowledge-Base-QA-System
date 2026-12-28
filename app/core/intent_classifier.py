"""
Query intent classifier — determines before retrieval whether RAG is needed.
Only two outputs: 'rag' (retrieval needed) or 'chat' (direct conversation).
"""
from loguru import logger
from app.core.llm_client import LLMClient

_SYSTEM = """You are an intent classifier. Decide whether the user's input requires consulting knowledge-base documents to answer.

Output exactly one word, no explanation:
- Output rag  → documents needed (professional knowledge, document content, specific data, etc.)
- Output chat → no documents needed (greetings, small talk, asking who you are/what you can do, thanks, etc.)"""


class IntentClassifier:
    def __init__(self):
        self.llm = LLMClient()

    async def classify(self, query: str) -> str:
        """Returns 'rag' or 'chat'; falls back conservatively to 'rag' on error."""
        try:
            result = await self.llm.complete(
                system=_SYSTEM,
                user=query,
                max_tokens=5,
                temperature=0.0,
            )
            intent = result.strip().lower()
            if "chat" in intent:
                logger.info(f"[Intent] '{query[:40]}' → chat (skip retrieval)")
                return "chat"
            logger.info(f"[Intent] '{query[:40]}' → rag")
            return "rag"
        except Exception as e:
            logger.warning(f"[Intent] Classification failed, falling back to rag: {e}")
            return "rag"
