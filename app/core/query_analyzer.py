"""
Combined query analyzer: intent classification + query rewriting in a single LLM call.
Replaces the separate IntentClassifier and QueryRewriter calls.
"""
import json
from typing import List, Optional
from loguru import logger
from app.core.llm_client import LLMClient
from app.models.schemas import Message

_SYSTEM = """You are a query analyzer for a document Q&A system.

Given the user's question and optional conversation history, output a JSON object with exactly two fields:
- "intent": "rag" if the question requires searching documents (specific knowledge, facts, analysis), or "chat" if it is purely conversational (greetings, asking who you are, small talk, thanks, etc.)
- "rewritten": if intent is "rag", rewrite/expand the query to improve retrieval — resolve pronouns using history, add synonyms, make it self-contained; if intent is "chat", use an empty string ""

CRITICAL: The rewritten query MUST be in the SAME language as the original question. Do NOT translate. If the user asks in Chinese, rewrite in Chinese. If the user asks in English, rewrite in English.

Output ONLY valid JSON, no markdown fences, no explanation.

Examples:
{"intent": "chat", "rewritten": ""}
{"intent": "rag", "rewritten": "中国美元债券的主要投资渠道有哪些，包括QDII和RQDII？"}
{"intent": "rag", "rewritten": "What are the main investment channels for USD bonds including QDII and RQDII?"}"""


class QueryAnalyzer:
    def __init__(self):
        self.llm = LLMClient()

    async def analyze(
        self,
        query: str,
        history: Optional[List[Message]] = None,
        enable_rewrite: bool = True,
    ) -> dict:
        """
        Returns {"intent": "rag"|"chat", "rewritten": str}.
        Falls back to {"intent": "rag", "rewritten": query} on any error.
        """
        history_text = ""
        if history:
            for m in history[-4:]:
                role = "User" if "user" in str(m.role).lower() else "Assistant"
                history_text += f"{role}: {m.content[:200]}\n"

        user_content = (
            f"Conversation history:\n{history_text}\nCurrent question: {query}"
            if history_text else f"Question: {query}"
        )

        try:
            raw = await self.llm.complete(
                system=_SYSTEM,
                user=user_content,
                max_tokens=200,
                temperature=0.0,
            )
            raw = raw.strip().lstrip("```json").lstrip("```").rstrip("```").strip()
            result = json.loads(raw)
            intent = "chat" if str(result.get("intent", "rag")).lower() == "chat" else "rag"
            rewritten = str(result.get("rewritten", "") or "").strip()
            if intent == "rag":
                rewritten = rewritten if (enable_rewrite and rewritten) else query
            else:
                rewritten = ""
            logger.info(f"[Analyzer] '{query[:40]}' → intent={intent}" +
                        (f", rewritten='{rewritten[:60]}'" if intent == "rag" else ""))
            return {"intent": intent, "rewritten": rewritten}
        except Exception as e:
            logger.warning(f"[Analyzer] Failed, falling back to rag: {e}")
            return {"intent": "rag", "rewritten": query}
