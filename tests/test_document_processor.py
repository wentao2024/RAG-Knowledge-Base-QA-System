"""
单元测试：DocumentProcessor 的文本清洗和分块逻辑
"""
import pytest
from app.core.document_processor import DocumentProcessor


@pytest.fixture
def proc():
    return DocumentProcessor(chunk_size=100, chunk_overlap=20, child_chunk_size=40, child_chunk_overlap=10)


class TestCleanText:
    def test_removes_lone_page_numbers(self, proc):
        text = "Introduction\n42\nContent starts here"
        result = proc._clean_text(text)
        assert "\n42\n" not in result

    def test_merges_hyphen_linebreak(self, proc):
        text = "super-\nfluent"
        result = proc._clean_text(text)
        assert "superfluent" in result

    def test_collapses_multiple_blank_lines(self, proc):
        text = "para1\n\n\n\npara2"
        result = proc._clean_text(text)
        assert "\n\n\n" not in result

    def test_strips_control_chars(self, proc):
        text = "hello\x00world\x1f!"
        result = proc._clean_text(text)
        assert "\x00" not in result
        assert "\x1f" not in result

    def test_fullwidth_space_normalized(self, proc):
        text = "全角　空格"
        result = proc._clean_text(text)
        assert "　" not in result

    def test_english_line_wrap_keeps_words_apart(self, proc):
        text = "combines a retriever with a\nlanguage model"
        assert proc._clean_text(text) == "combines a retriever with a language model"

    def test_chinese_line_wrap_adds_no_space(self, proc):
        assert proc._clean_text("检索增强\n生成") == "检索增强生成"
        assert proc._clean_text("使用\nRedis\n缓存") == "使用Redis缓存"

    def test_whitespace_only_line_is_a_paragraph_break(self, proc):
        """PyMuPDF 常把空行输出成 ' \\n'，不能因此丢掉段落边界"""
        assert proc._clean_text("第一段 \n \n第二段") == "第一段\n\n第二段"


class TestSlidingWindow:
    def test_short_text_returns_one_chunk(self, proc):
        text = "short"
        chunks = proc._sliding_window(text)
        assert chunks == ["short"]

    def test_chunk_count(self, proc):
        # chunk_size=100, overlap=20, stride=80
        # 200 chars → 3 chunks: [0:100], [80:180], [160:200]
        text = "x" * 200
        chunks = proc._sliding_window(text)
        assert len(chunks) == 3

    def test_chunk_size_respected(self, proc):
        text = "a" * 300
        chunks = proc._sliding_window(text)
        assert all(len(c) <= proc.chunk_size for c in chunks)

    def test_overlap_content(self, proc):
        text = "a" * 200
        chunks = proc._sliding_window(text)
        # 第2块起始位置 = chunk_size - overlap = 80
        assert chunks[1] == text[80:180]

    def test_no_trailing_chunk_inside_previous_one(self, proc):
        # 190 字符：[0:100], [80:180], [160:190]；180 字符时第 2 块已到结尾，不应再切出 [160:180]
        assert len(proc._sliding_window("a" * 190)) == 3
        assert len(proc._sliding_window("a" * 180)) == 2

    def test_full_coverage(self, proc):
        text = "abcdefghij" * 20  # 200 chars
        chunks = proc._sliding_window(text)
        # 拼接不重叠部分应覆盖全文
        covered = chunks[0]
        for chunk in chunks[1:]:
            overlap = proc.chunk_overlap
            covered += chunk[overlap:]
        assert text in covered or len(covered) >= len(text)


class TestParentChildChunking:
    def test_child_chunk_size_respected(self, proc):
        # child_chunk_size=40
        text = "字" * 120
        children = proc._sliding_window_child(text)
        assert all(len(c) <= proc.child_chunk_size for c in children)

    def test_child_more_chunks_than_parent(self, proc):
        # 同样文本，子块更小，应该切出更多块
        text = "字" * 200
        parent_chunks = proc._sliding_window(text)
        child_chunks = proc._sliding_window_child(text)
        assert len(child_chunks) >= len(parent_chunks)

    def test_split_into_children_carries_parent_id(self, proc):
        from app.core.document_processor import Chunk
        parent = Chunk(
            content="这是一段用于测试的父块文本，长度超过子块大小，会被切分成多个子块。" * 3,
            metadata={"source": "test.pdf", "doc_id": "doc-1", "page": 1},
        )
        children = proc._split_into_children(parent)
        assert len(children) >= 1
        for child in children:
            assert child.metadata["parent_id"] == parent.id
            assert child.metadata["chunk_type"] == "child"
            assert child.metadata["source"] == "test.pdf"

    def test_split_into_children_no_empty(self, proc):
        from app.core.document_processor import Chunk
        parent = Chunk(
            content="短文本",
            metadata={"source": "test.pdf", "doc_id": "doc-1", "page": 1},
        )
        children = proc._split_into_children(parent)
        assert all(len(c.content) > 0 for c in children)
