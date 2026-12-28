"""
单元测试：SessionManager（LRU 内存会话）
"""
from app.core.session_manager import SessionManager


def test_empty_session_returns_empty_list():
    mgr = SessionManager()
    assert mgr.get_history("nonexistent") == []


def test_add_turn_and_get_history():
    mgr = SessionManager()
    mgr.add_turn("s1", "hello", "hi there")
    history = mgr.get_history("s1")
    assert len(history) == 2
    assert history[0].content == "hello"
    assert history[0].role.value == "user"
    assert history[1].content == "hi there"
    assert history[1].role.value == "assistant"


def test_total_turns():
    mgr = SessionManager()
    mgr.add_turn("s2", "q1", "a1")
    mgr.add_turn("s2", "q2", "a2")
    assert mgr.total_turns("s2") == 2


def test_total_turns_nonexistent():
    mgr = SessionManager()
    assert mgr.total_turns("ghost") == 0


def test_clear_session():
    mgr = SessionManager()
    mgr.add_turn("s3", "q", "a")
    mgr.clear_session("s3")
    assert mgr.get_history("s3") == []


def test_clear_nonexistent_session_no_error():
    mgr = SessionManager()
    mgr.clear_session("does_not_exist")  # should not raise


def test_lru_eviction():
    mgr = SessionManager(max_sessions=2)
    mgr.add_turn("s1", "q", "a")
    mgr.add_turn("s2", "q", "a")
    mgr.add_turn("s3", "q", "a")  # s1 应被驱逐
    assert mgr.get_history("s1") == []
    assert mgr.get_history("s2") != []
    assert mgr.get_history("s3") != []


def test_history_truncation():
    mgr = SessionManager(max_history=2)
    for i in range(5):
        mgr.add_turn("s4", f"q{i}", f"a{i}")
    history = mgr.get_history("s4")
    assert len(history) <= mgr.max_history * 2


def test_multiple_sessions_isolated():
    mgr = SessionManager()
    mgr.add_turn("a", "question-a", "answer-a")
    mgr.add_turn("b", "question-b", "answer-b")
    assert mgr.get_history("a")[0].content == "question-a"
    assert mgr.get_history("b")[0].content == "question-b"
