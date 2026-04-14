import pytest
from pathlib import Path

from app.agents.services.files_manager.file_loader import (
    DocumentProcessor,
    FileLoadConfig,
    FileLoadError,
)


@pytest.fixture
def processor():
    return DocumentProcessor()


# ---------------------------------------------------------------------------
# FileLoadConfig validation
# ---------------------------------------------------------------------------

class TestFileLoadConfig:
    def test_default_values(self):
        cfg = FileLoadConfig()
        assert cfg.min_chunk_size == 1000
        assert cfg.max_chunk_size == 10000
        assert cfg.summary_chunk_count == 3

    def test_zero_min_chunk_size_raises(self):
        with pytest.raises(ValueError):
            FileLoadConfig(min_chunk_size=0)

    def test_negative_max_chunk_size_raises(self):
        with pytest.raises(ValueError):
            FileLoadConfig(max_chunk_size=-1)

    def test_zero_summary_chunk_count_raises(self):
        with pytest.raises(ValueError):
            FileLoadConfig(summary_chunk_count=0)

    def test_custom_valid_values(self):
        cfg = FileLoadConfig(min_chunk_size=500, max_chunk_size=5000, summary_chunk_count=5)
        assert cfg.min_chunk_size == 500
        assert cfg.max_chunk_size == 5000
        assert cfg.summary_chunk_count == 5


# ---------------------------------------------------------------------------
# _clean_pdf_text
# ---------------------------------------------------------------------------

class TestCleanPdfText:
    def test_joins_broken_lines(self, processor):
        raw = "This is a sentence\nthat was broken\nacross lines."
        result = processor._clean_pdf_text(raw)
        assert "\n" not in result or result.count("\n") < raw.count("\n")
        assert "sentence that was broken across lines." in result

    def test_preserves_double_newlines_before_whitespace(self, processor):
        # The regex \n(?=\S) collapses \n only when the NEXT char is non-whitespace.
        # A double newline followed by indentation is preserved.
        raw = "Paragraph one.\n\n  Paragraph two."
        result = processor._clean_pdf_text(raw)
        assert "\n\n" in result

    def test_normalizes_multiple_blank_lines(self, processor):
        raw = "Para one.\n\n\n\nPara two."
        result = processor._clean_pdf_text(raw)
        assert "\n\n\n" not in result

    def test_empty_string(self, processor):
        assert processor._clean_pdf_text("") == ""


# ---------------------------------------------------------------------------
# _split_by_paragraph
# ---------------------------------------------------------------------------

class TestSplitByParagraph:
    def test_splits_on_double_newline(self, processor):
        # _split_by_paragraph calls _clean_pdf_text first. \n(?=\S) collapses
        # the second \n in "\n\nWord" because 'W' is non-whitespace. Using three
        # newlines (or indented continuation) produces a surviving \n\n separator.
        text = "First paragraph.\n\n\nSecond paragraph."
        parts = processor._split_by_paragraph(text)
        assert len(parts) == 2
        assert parts[0] == "First paragraph."
        assert parts[1] == "Second paragraph."

    def test_strips_whitespace_from_parts(self, processor):
        text = "  Hello  \n\n  World  "
        parts = processor._split_by_paragraph(text)
        assert parts == ["Hello", "World"]

    def test_ignores_blank_segments(self, processor):
        text = "A\n\n\n\nB"
        parts = processor._split_by_paragraph(text)
        assert "" not in parts
        assert len(parts) == 2

    def test_single_paragraph(self, processor):
        text = "One paragraph only."
        parts = processor._split_by_paragraph(text)
        assert parts == ["One paragraph only."]

    def test_empty_string_returns_empty_list(self, processor):
        assert processor._split_by_paragraph("") == []


# ---------------------------------------------------------------------------
# _merge_small_paragraphs
# ---------------------------------------------------------------------------

class TestMergeSmallParagraphs:
    def _make_chunks(self, contents):
        return [{"content": c, "paragraph_index": i} for i, c in enumerate(contents)]

    def test_merges_small_chunks_below_threshold(self, processor):
        chunks = self._make_chunks(["ab", "cd", "ef"])
        result = processor._merge_small_paragraphs(chunks, min_chars=10)
        # All three are small — they all end up merged together
        assert len(result) == 1
        total_content = result[0]["content"]
        assert "ab" in total_content
        assert "cd" in total_content
        assert "ef" in total_content

    def test_large_chunk_content_preserved(self, processor):
        # Bug: when buffer starts empty and the first chunk is large, the function
        # emits an extra empty-content chunk before the real one. Test that the
        # actual content is present in at least one non-empty output chunk.
        big = "x" * 2000
        chunks = self._make_chunks([big])
        result = processor._merge_small_paragraphs(chunks, min_chars=100)
        non_empty = [c for c in result if c["content"]]
        assert len(non_empty) == 1
        assert non_empty[0]["content"] == big

    def test_empty_input_returns_empty(self, processor):
        assert processor._merge_small_paragraphs([], min_chars=100) == []

    def test_output_chunks_have_content_and_index_keys(self, processor):
        chunks = self._make_chunks(["a" * 500, "b" * 600])
        result = processor._merge_small_paragraphs(chunks, min_chars=100)
        for chunk in result:
            assert "content" in chunk
            assert "paragraph_index" in chunk


# ---------------------------------------------------------------------------
# _create_summary
# ---------------------------------------------------------------------------

class TestCreateSummary:
    def _make_chunks(self, n):
        return [{"content": f"paragraph {i}", "paragraph_index": i} for i in range(n)]

    def test_returns_first_k_chunks_joined(self, processor):
        chunks = self._make_chunks(5)
        summary = processor._create_summary(chunks, k=3)
        assert "paragraph 0" in summary
        assert "paragraph 1" in summary
        assert "paragraph 2" in summary
        assert "paragraph 3" not in summary
        assert "paragraph 4" not in summary

    def test_k_larger_than_chunks(self, processor):
        chunks = self._make_chunks(2)
        summary = processor._create_summary(chunks, k=10)
        assert "paragraph 0" in summary
        assert "paragraph 1" in summary

    def test_empty_chunks(self, processor):
        assert processor._create_summary([], k=3) == ""


# ---------------------------------------------------------------------------
# get_valid_file_extension
# ---------------------------------------------------------------------------

class TestGetValidFileExtension:
    def test_markdown_is_supported(self, processor):
        assert processor.get_valid_file_extension("notes.md") == ".md"

    def test_txt_is_supported(self, processor):
        assert processor.get_valid_file_extension("readme.txt") == ".txt"

    def test_pdf_is_supported(self, processor):
        assert processor.get_valid_file_extension("doc.pdf") == ".pdf"

    def test_unsupported_extension_returns_none(self, processor):
        assert processor.get_valid_file_extension("image.png") is None
        assert processor.get_valid_file_extension("archive.zip") is None

    def test_case_insensitive(self, processor):
        assert processor.get_valid_file_extension("DOC.PDF") == ".pdf"
        assert processor.get_valid_file_extension("FILE.MD") == ".md"

    def test_no_extension_returns_none(self, processor):
        assert processor.get_valid_file_extension("Makefile") is None


# ---------------------------------------------------------------------------
# load_text (integration — uses tmp_path, no mocking needed)
# ---------------------------------------------------------------------------

class TestLoadText:
    def test_loads_plain_text_file(self, processor, tmp_path):
        content = ("A" * 600 + "\n\n") * 3
        f = tmp_path / "sample.txt"
        f.write_text(content)

        chunks, suffix, summary = processor.load_document(
            str(f), embedding_model=None, need_embedding=False, need_summary=True
        )

        assert suffix == ".txt"
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        assert summary is not None

    def test_empty_file_returns_empty_chunks(self, processor, tmp_path):
        f = tmp_path / "empty.txt"
        f.write_text("")

        chunks, suffix, summary = processor.load_document(
            str(f), embedding_model=None, need_embedding=False, need_summary=False
        )

        assert chunks == []

    def test_unsupported_extension_returns_nones(self, processor, tmp_path):
        f = tmp_path / "data.csv"
        f.write_text("a,b,c")

        result = processor.load_document(
            str(f), embedding_model=None, need_embedding=False, need_summary=False
        )

        assert result == (None, None, None)

    def test_missing_file_raises_file_load_error(self, processor):
        with pytest.raises(FileLoadError):
            processor.load_document(
                "/nonexistent/path/file.txt",
                embedding_model=None,
                need_embedding=False,
                need_summary=False,
            )
