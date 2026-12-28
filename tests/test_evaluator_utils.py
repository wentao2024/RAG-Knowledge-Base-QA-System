"""
单元测试：evaluator 工具函数 _extract_score 与 context recall
"""
from app.core.eval_utils import extract_score as _extract_score
from app.core.evaluator import RAGEvaluator


def test_plain_decimal():
    assert _extract_score("0.85") == 0.85


def test_score_embedded_in_text():
    assert _extract_score("评分结果为 0.7，基于以下理由") == 0.7


def test_integer_one():
    assert _extract_score("1") == 1.0


def test_integer_zero():
    assert _extract_score("0") == 0.0


def test_clamp_above_one():
    assert _extract_score("1.5") == 1.0


def test_no_number_returns_default():
    assert _extract_score("无法评估") == 0.5


def test_empty_string_returns_default():
    assert _extract_score("") == 0.5


def test_strips_whitespace():
    assert _extract_score("  0.9  ") == 0.9


async def test_context_recall_ignores_case():
    evaluator = RAGEvaluator()
    text = "Transformer uses Attention"
    assert await evaluator._eval_context_recall(text, text) == 1.0
    assert await evaluator._eval_context_recall(text, "transformer USES attention") == 1.0


async def test_context_recall_counts_missing_keywords():
    assert await RAGEvaluator()._eval_context_recall("Transformer Attention", "a transformer") == 0.5
