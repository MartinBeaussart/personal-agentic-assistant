"""
Integration tests for the file-management pipeline.

Tests create_file_chunks, retrieve_chunks_from_db, get_all_file_paths_in_db,
and remove_file_chunks_from_db against the real PostgreSQL / pgvector DB.

All embedding calls are handled by the fake embeddings configured in
tests/integration/conftest.py (zero-vector of dim 4096).
"""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

from app.agents.services.files_manager.file_summary import (
    create_file_chunks,
    get_all_file_paths_in_db,
    remove_file_chunks_from_db,
    retrieve_chunks_from_db,
)

FAKE_EMBEDDING = [0.0] * 4096

# Enough text for DocumentProcessor to produce at least one chunk after merging.
_LONG_TEXT = "This is a paragraph of content. " * 100


def _fake_embedding_model():
    """Return a mock embedding model that produces valid 4096-dim vectors."""
    mock = MagicMock()
    # Return one embedding per document so multi-chunk files are handled correctly
    mock.embed_documents.side_effect = lambda texts: [FAKE_EMBEDDING] * len(texts)
    mock.embed_query.return_value = FAKE_EMBEDDING
    mock.aembed_query = AsyncMock(return_value=FAKE_EMBEDDING)
    return mock


# ── create_file_chunks ────────────────────────────────────────────────────────

class TestCreateFileChunks:
    def test_new_text_file_inserts_chunks(self, db_manager, tmp_path):
        f = tmp_path / "note.txt"
        f.write_text(_LONG_TEXT)

        result = create_file_chunks(f, _fake_embedding_model())

        assert result is not None
        rows = db_manager.execute_query(
            "SELECT file_path FROM file_chunk WHERE file_path = %s",
            (str(f),),
            fetch=True,
        )
        assert len(rows) > 0

    def test_new_markdown_file_inserts_chunks(self, db_manager, tmp_path):
        f = tmp_path / "note.md"
        f.write_text("# Title\n\n" + _LONG_TEXT)

        result = create_file_chunks(f, _fake_embedding_model())

        assert result is not None
        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM file_chunk WHERE file_path = %s",
            (str(f),),
            fetch=True,
        )
        assert rows[0][0] > 0

    def test_result_contains_filename(self, tmp_path):
        f = tmp_path / "myfile.txt"
        f.write_text(_LONG_TEXT)

        result = create_file_chunks(f, _fake_embedding_model())

        assert str(f) in result

    def test_unsupported_extension_returns_none(self, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("irrelevant content")

        result = create_file_chunks(f, _fake_embedding_model())

        assert result is None

    def test_unsupported_extension_inserts_nothing(self, db_manager, tmp_path):
        f = tmp_path / "data.xyz"
        f.write_text("irrelevant content")

        create_file_chunks(f, _fake_embedding_model())

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM file_chunk WHERE file_path = %s",
            (str(f),),
            fetch=True,
        )
        assert rows[0][0] == 0

    def test_unchanged_file_skips_reembedding(self, db_manager, tmp_path):
        f = tmp_path / "stable.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)
        first_embed_count = emb.embed_documents.call_count

        # Second call with same mtime — should skip embedding
        create_file_chunks(f, emb)
        assert emb.embed_documents.call_count == first_embed_count

    def test_unchanged_file_returns_summary(self, tmp_path):
        f = tmp_path / "stable.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)
        result = create_file_chunks(f, emb)  # second call, skips embed

        # Summary is still returned even when skipping re-embedding
        assert result is not None

    def test_modified_file_replaces_old_chunks(self, db_manager, tmp_path):
        f = tmp_path / "changing.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)
        original_ids = {
            r[0]
            for r in db_manager.execute_query(
                "SELECT id FROM file_chunk WHERE file_path = %s", (str(f),), fetch=True
            )
        }

        # Modify the file (update content and ensure mtime changes)
        time.sleep(0.05)
        f.write_text("Completely different content. " * 100)

        create_file_chunks(f, emb)
        new_ids = {
            r[0]
            for r in db_manager.execute_query(
                "SELECT id FROM file_chunk WHERE file_path = %s", (str(f),), fetch=True
            )
        }

        assert original_ids != new_ids


# ── retrieve_chunks_from_db ───────────────────────────────────────────────────

class TestRetrieveChunksFromDb:
    def test_empty_db_returns_empty_list(self, db_manager):
        emb = _fake_embedding_model()
        results = asyncio.run(retrieve_chunks_from_db("anything", emb, k=5))
        assert results == []

    def test_returns_inserted_file_path(self, db_manager, tmp_path):
        f = tmp_path / "searchable.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)

        results = asyncio.run(retrieve_chunks_from_db("content", emb, k=10))
        file_paths = [r[0] for r in results]
        assert str(f) in file_paths

    def test_respects_k_limit(self, db_manager, tmp_path):
        emb = _fake_embedding_model()
        for i in range(4):
            f = tmp_path / f"doc_{i}.txt"
            f.write_text(_LONG_TEXT)
            create_file_chunks(f, emb)

        results = asyncio.run(retrieve_chunks_from_db("text", emb, k=2))
        assert len(results) <= 2

    def test_result_tuples_have_path_and_index(self, db_manager, tmp_path):
        f = tmp_path / "typed.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)

        results = asyncio.run(retrieve_chunks_from_db("text", emb, k=5))
        assert len(results) > 0
        file_path, chunk_index = results[0]
        assert isinstance(file_path, str)
        assert isinstance(chunk_index, int)


# ── get_all_file_paths_in_db ──────────────────────────────────────────────────

class TestGetAllFilePathsInDb:
    def test_empty_db_returns_empty_list(self, db_manager):
        assert get_all_file_paths_in_db() == []

    def test_returns_all_inserted_paths(self, db_manager, tmp_path):
        emb = _fake_embedding_model()
        inserted = []
        for i in range(3):
            f = tmp_path / f"doc_{i}.md"
            f.write_text("# Title\n\n" + _LONG_TEXT)
            create_file_chunks(f, emb)
            inserted.append(str(f))

        paths = get_all_file_paths_in_db()
        for p in inserted:
            assert p in paths

    def test_each_path_listed_once(self, db_manager, tmp_path):
        emb = _fake_embedding_model()
        f = tmp_path / "single.txt"
        f.write_text(_LONG_TEXT)
        create_file_chunks(f, emb)

        paths = get_all_file_paths_in_db()
        assert paths.count(str(f)) == 1


# ── remove_file_chunks_from_db ────────────────────────────────────────────────

class TestRemoveFileChunksFromDb:
    def test_removes_all_chunks_for_file(self, db_manager, tmp_path):
        f = tmp_path / "removable.txt"
        f.write_text(_LONG_TEXT)
        emb = _fake_embedding_model()

        create_file_chunks(f, emb)

        count_before = db_manager.execute_query(
            "SELECT COUNT(*) FROM file_chunk WHERE file_path = %s",
            (str(f),),
            fetch=True,
        )[0][0]
        assert count_before > 0

        remove_file_chunks_from_db(f)

        count_after = db_manager.execute_query(
            "SELECT COUNT(*) FROM file_chunk WHERE file_path = %s",
            (str(f),),
            fetch=True,
        )[0][0]
        assert count_after == 0

    def test_remove_only_targets_specified_file(self, db_manager, tmp_path):
        emb = _fake_embedding_model()
        keep = tmp_path / "keep.txt"
        remove = tmp_path / "remove.txt"
        keep.write_text(_LONG_TEXT)
        remove.write_text(_LONG_TEXT)

        create_file_chunks(keep, emb)
        create_file_chunks(remove, emb)

        remove_file_chunks_from_db(remove)

        kept_rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM file_chunk WHERE file_path = %s",
            (str(keep),),
            fetch=True,
        )
        assert kept_rows[0][0] > 0

    def test_remove_nonexistent_file_is_noop(self, tmp_path):
        fake = tmp_path / "ghost.txt"
        # Should not raise
        remove_file_chunks_from_db(fake)
