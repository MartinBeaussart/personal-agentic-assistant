"""
Integration test configuration.

Prerequisites: PostgreSQL must be running and reachable via the .env file.
Run only these tests with: pytest tests/integration/

All LLM / embedding calls are stubbed to return deterministic values so that
tests never hit Ollama.  Database operations hit the real PostgreSQL instance.
"""

import sys
from unittest.mock import AsyncMock, MagicMock
import pytest

# ── Mock embeddings BEFORE any app module is imported ─────────────────────────
# The parent conftest already injected a plain MagicMock as app.models.
# Configure it here so embed_query / embed_documents return valid 4096-dim
# vectors instead of nested MagicMock objects.

EMBEDDING_DIM = 4096
FAKE_EMBEDDING = [0.0] * EMBEDDING_DIM

_mock_models: MagicMock = sys.modules["app.models"]  # type: ignore[assignment]
_mock_models.embeddings.embed_query.return_value = FAKE_EMBEDDING
# Return one FAKE_EMBEDDING per document so chunk loops don't go out of bounds
_mock_models.embeddings.embed_documents.side_effect = lambda texts: [FAKE_EMBEDDING] * len(texts)
_mock_models.embeddings.aembed_query = AsyncMock(return_value=FAKE_EMBEDDING)
_mock_models.large_llm.invoke.return_value = "mock LLM response"
_mock_models.large_llm.ainvoke = AsyncMock(return_value="mock LLM response")
_mock_models.light_llm.invoke.return_value = "mock LLM response"
_mock_models.light_llm.ainvoke = AsyncMock(return_value="mock LLM response")

# ── DB fixtures ────────────────────────────────────────────────────────────────
from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager


@pytest.fixture(scope="session")
def db_manager():
    """Session-scoped DatabaseManager pointing at the real PostgreSQL instance."""
    # Reset the singleton so integration tests always get a fresh instance
    # wired to the env-var config (not to whatever unit tests may have left).
    DatabaseManager._instance = None
    return DatabaseManager(DatabaseConfig())


_TABLES_TO_CLEAN = [
    "child_parent_conversation",
    "structured_memory",
    "conversation_memory",
    "file_chunk",
    "folder_summary",
]


@pytest.fixture(autouse=True)
def clean_tables(db_manager):
    """Wipe all test tables before *and* after every integration test."""

    def _wipe():
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                for table in _TABLES_TO_CLEAN:
                    cur.execute(f"DELETE FROM {table}")
            conn.commit()

    _wipe()
    yield
    _wipe()
