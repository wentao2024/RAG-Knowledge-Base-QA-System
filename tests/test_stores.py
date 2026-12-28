"""
单元测试：BM25Store 与 ParentStore（共享实例、大小写、持久化）
"""
import pickle

import pytest

from app.config import settings
from app.core import bm25_store
from app.core.bm25_store import BM25Store
from app.core.document_processor import Chunk
from app.core.parent_store import ParentStore


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    """每个用例使用独立目录和全新的单例"""
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path))
    monkeypatch.setattr(bm25_store, "BM25_INDEX_PATH", str(tmp_path / "bm25_index.pkl"))
    monkeypatch.setattr(BM25Store, "_instance", None, raising=False)
    monkeypatch.setattr(ParentStore, "_instance", None, raising=False)


def _chunks(doc_id: str, *texts: str) -> list:
    return [Chunk(t, {"doc_id": doc_id, "source": f"{doc_id}.pdf", "page": 1}) for t in texts]


# 填充文档，避免语料太小时 BM25 的 IDF 为 0
FILLER = ["redis cache eviction", "java thread pool", "mysql index lookup", "kafka consumer group"]


def test_uploaded_chunks_are_visible_to_an_existing_retriever():
    """回归：检索器启动后再上传的文档，曾经要重启服务才能被 BM25 搜到"""
    retriever_side, retriever_parents = BM25Store(), ParentStore()
    parent = _chunks("new", "transformer attention mechanism")[0]
    BM25Store().add_chunks(_chunks("old", *FILLER) + [parent])
    ParentStore().add_parents([parent])

    assert [r["metadata"]["doc_id"] for r in retriever_side.query("attention")] == ["new"]
    assert retriever_parents.get(parent.id)["content"] == parent.content


def test_query_ignores_case():
    store = BM25Store()
    store.add_chunks(_chunks("d", "Transformer uses Attention", *FILLER))
    assert store.query("transformer ATTENTION")[0]["content"] == "Transformer uses Attention"


def test_index_saved_with_original_case_still_matches():
    """旧版本保存的索引没有转小写，加载后也要能搜到"""
    texts = ["Transformer uses Attention", *FILLER]
    docs = [{"id": str(i), "content": t, "metadata": {"doc_id": "d"}} for i, t in enumerate(texts)]
    with open(bm25_store.BM25_INDEX_PATH, "wb") as f:
        pickle.dump({"documents": docs, "tokenized_corpus": [t.split() for t in texts]}, f)
    assert BM25Store().query("attention")[0]["content"] == texts[0]


def test_delete_and_reload(monkeypatch):
    store = BM25Store()
    store.add_chunks(_chunks("a", "transformer attention") + _chunks("b", *FILLER))
    assert store.delete_by_doc_id("a") == 1
    assert store.query("attention") == []

    monkeypatch.setattr(BM25Store, "_instance", None)
    assert len(BM25Store().documents) == len(FILLER)
    assert BM25Store().delete_by_doc_id("b") == len(FILLER)
    assert BM25Store().query("redis") == []


def test_chunks_without_tokens_do_not_break_the_index():
    store = BM25Store()
    store.add_chunks(_chunks("d", "a", "。"))
    assert store.query("anything") == []
