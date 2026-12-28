"""
单元测试：reciprocal_rank_fusion 核心算法
"""
from app.core.rrf import reciprocal_rank_fusion


def _doc(content: str) -> dict:
    return {"content": content, "metadata": {}, "score": 1.0}


def test_single_list_ordering():
    docs = [_doc(f"doc{i}") for i in range(5)]
    result = reciprocal_rank_fusion([docs])
    assert len(result) == 5
    # 排名靠前的文档 rrf_score 应更高
    assert result[0]["rrf_score"] > result[-1]["rrf_score"]


def test_deduplication():
    shared = _doc("shared content")
    list1 = [shared, _doc("only in list1")]
    list2 = [shared, _doc("only in list2")]
    result = reciprocal_rank_fusion([list1, list2])
    shared_hits = [r for r in result if r["content"] == "shared content"]
    assert len(shared_hits) == 1, "同一文档应去重，不能重复出现"


def test_shared_doc_ranks_first():
    """两路检索都命中的文档应排在只命中一路的文档前面"""
    shared = _doc("shared content")
    exclusive1 = _doc("only list1")
    exclusive2 = _doc("only list2")
    result = reciprocal_rank_fusion([[shared, exclusive1], [shared, exclusive2]])
    assert result[0]["content"] == "shared content"


def test_custom_weights():
    """高权重列表的 top 文档应排名更靠前"""
    doc_a = _doc("doc_a")
    doc_b = _doc("doc_b")
    result = reciprocal_rank_fusion([[doc_a], [doc_b]], weights=[2.0, 1.0])
    assert result[0]["content"] == "doc_a"


def test_empty_lists():
    result = reciprocal_rank_fusion([[], []])
    assert result == []


def test_rrf_score_field_present():
    docs = [_doc("hello")]
    result = reciprocal_rank_fusion([docs])
    assert "rrf_score" in result[0]
    assert "score" in result[0]
    assert result[0]["score"] == result[0]["rrf_score"]


def test_weight_count_mismatch_raises():
    import pytest
    with pytest.raises(AssertionError):
        reciprocal_rank_fusion([[_doc("x")]], weights=[1.0, 2.0])
