"""
Memory manager: schedules fact extraction and history compression.
All operations run asynchronously so they never block the main request path.
"""
import json
from typing import List, TYPE_CHECKING

from loguru import logger

from app.core.llm_client import LLMClient
from app.models.schemas import Message

if TYPE_CHECKING:
    from app.core.memory_store import MemoryStore
    from app.core.redis_session_manager import RedisSessionManager


_FACT_EXTRACT_PROMPT = """You are a memory extraction assistant. Analyse this conversation turn and extract 1-3 pieces of key information worth remembering long-term.

Focus on: user background/identity, current project, tech stack, specific problems encountered, explicit preferences.
Ignore: generic knowledge Q&A, simple questions with no personal information.

Return a JSON array; each item must be under 50 words. Return [] if nothing is worth remembering.
Return only JSON, no other content.

Example: ["User is building a PDF knowledge base RAG system", "User uses ChromaDB as the vector store", "User prefers concise technical answers"]

Conversation:
User: {user_msg}
Assistant: {assistant_msg}"""


_COMPRESS_PROMPT = """Compress the following conversation history into a concise background summary (under 150 words) for reference in future conversations.
Focus on: user's project background, key decisions, important preferences. Return only the summary text.

Conversation history:
{history_text}"""


class MemoryManager:
    def __init__(
        self,
        memory_store: "MemoryStore",
        session_manager: "RedisSessionManager",
    ):
        self.memory_store = memory_store
        self.session_manager = session_manager
        self.llm = LLMClient()

    async def process_turn_async(
        self,
        user_id: str,
        session_id: str,
        user_msg: str,
        assistant_msg: str,
        user_total_turns: int,
    ):
        """
        Triggered asynchronously after each conversation turn (via asyncio.create_task):
        - Every FACT_EXTRACT_EVERY turns: extract facts and store in MemoryStore.
        - Every COMPRESS_AFTER turns: compress session history into a summary.
        """
        from app.config import settings

        self.session_manager.increment_user_turns(user_id)

        if user_total_turns % settings.memory_fact_extract_every == 0:
            await self._extract_facts(user_id, session_id, user_msg, assistant_msg)

        if user_total_turns > 0 and user_total_turns % settings.memory_compress_after == 0:
            history = self.session_manager.get_history(session_id)
            if history:
                await self._compress_summary(user_id, history)

    async def _extract_facts(
        self, user_id: str, session_id: str, user_msg: str, assistant_msg: str
    ):
        try:
            raw = await self.llm.complete(
                system="You are a memory extraction assistant. Return only a JSON array.",
                user=_FACT_EXTRACT_PROMPT.format(
                    user_msg=user_msg[:600],
                    assistant_msg=assistant_msg[:600],
                ),
                max_tokens=300,
                temperature=0,
            )
            facts = json.loads(raw.strip())
            if isinstance(facts, list):
                for fact in facts[:3]:
                    if isinstance(fact, str) and fact.strip():
                        self.memory_store.store(user_id, fact.strip(), session_id, "fact")
                logger.info(f"[Memory] user={user_id} extracted {len(facts)} facts")
        except Exception as e:
            logger.warning(f"[Memory] Fact extraction failed: {e}")

    async def _compress_summary(self, user_id: str, history: List[Message]):
        try:
            history_text = "\n".join(
                f"{'User' if m.role == 'user' else 'Assistant'}: {m.content[:200]}"
                for m in history[-20:]
            )
            summary = await self.llm.complete(
                system="You are a conversation summary assistant. Output a concise background summary.",
                user=_COMPRESS_PROMPT.format(history_text=history_text),
                max_tokens=200,
                temperature=0,
            )
            summary = summary.strip()
            if summary:
                self.session_manager.set_user_summary(user_id, summary)
                self.memory_store.store(user_id, summary, memory_type="summary")
                logger.info(f"[Memory] user={user_id} summary compression complete")
        except Exception as e:
            logger.warning(f"[Memory] Summary compression failed: {e}")
