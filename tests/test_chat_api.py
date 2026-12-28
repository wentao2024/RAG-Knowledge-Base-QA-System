"""
接口测试：/api/chat 与 /api/chat/stream 的历史传递和相关性过滤（检索与 LLM 用替身）
"""
import json

import pytest
from fastapi.testclient import TestClient

from app.api import chat
from app.config import settings
from app.core.redis_session_manager import RedisSessionManager
from app.core.rrf import reciprocal_rank_fusion
from app.main import app  # 缺少任何一个被引用的模块都会在这里失败


class FakeAnalyzer:
    def __init__(self):
        self.histories = []

    async def analyze(self, query, history=None, enable_rewrite=True):
        self.histories.append([m.content for m in history or []])
        return {"intent": "rag", "rewritten": query}


class FakeRetriever:
    docs = []

    async def retrieve(self, query, top_k=None):
        return self.docs, {}


class FakeGenerator:
    async def generate(self, query, retrieved_docs, **_):
        return f"answer from {len(retrieved_docs)} docs"

    async def generate_no_context(self, query, history=None):
        return "no context"

    async def stream_generate(self, query, retrieved_docs, **_):
        yield f"answer from {len(retrieved_docs)} docs"


class FakeMemoryStore:
    def retrieve(self, user_id, query):
        return []


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr("app.core.redis_session_manager._make_redis", lambda url: None)
    monkeypatch.setattr(settings, "enable_user_memory", False)
    analyzer, retriever = FakeAnalyzer(), FakeRetriever()
    parts = (retriever, FakeGenerator(), None, RedisSessionManager(""), FakeMemoryStore(), None, analyzer)
    monkeypatch.setattr(chat, "get_components", lambda: parts)
    return analyzer, retriever


@pytest.fixture(params=["/api/chat", "/api/chat/stream"])
def ask(request):
    """返回 (sources 数量)，对两个接口行为一致"""
    client = TestClient(app)  # 不进入 lifespan，因此不会加载模型

    def _ask(query):
        resp = client.post(request.param, json={"query": query, "session_id": "s"})
        assert resp.status_code == 200
        if request.param.endswith("stream"):
            events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
            assert events[-1]["event"] == "done"
            return len(events[0]["sources"])
        return len(resp.json()["sources"])

    return _ask


def _doc(name, **scores):
    return {"content": name, "metadata": {"source": "a.pdf", "page": 1}, **scores}


def test_analyzer_receives_history(ask, fakes):
    """回归：曾经固定传 None，“它有什么优点”这类追问无法还原指代"""
    analyzer, _ = fakes
    ask("什么是 RAG？")
    ask("它有什么优点？")
    assert analyzer.histories[0] == []
    assert analyzer.histories[1][0] == "什么是 RAG？"


def test_results_survive_without_reranker(ask, fakes):
    """回归：RRF 分数最高约 0.016，曾被 0.15 的阈值全部过滤"""
    _, retriever = fakes
    docs = [_doc(f"doc{i}", score=1.0) for i in range(3)]
    retriever.docs = reciprocal_rank_fusion([docs, docs], weights=[0.6, 0.4])
    assert ask("q") == 3


def test_low_rerank_scores_are_dropped(ask, fakes):
    _, retriever = fakes
    retriever.docs = [_doc("good", score=0.9, rerank_score=0.9), _doc("bad", score=0.03, rerank_score=0.03)]
    assert ask("q") == 1
