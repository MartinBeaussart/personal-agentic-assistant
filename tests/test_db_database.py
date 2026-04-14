import pytest
from unittest.mock import patch, MagicMock

from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager


@pytest.fixture(autouse=True)
def reset_singleton():
    """Isolate every test by resetting the DatabaseManager singleton."""
    DatabaseManager._instance = None
    yield
    DatabaseManager._instance = None


# ---------------------------------------------------------------------------
# Singleton identity
# ---------------------------------------------------------------------------

class TestDatabaseManagerSingleton:
    def test_same_instance_returned_on_second_call(self):
        config = DatabaseConfig()
        m1 = DatabaseManager(config)
        m2 = DatabaseManager(config)
        assert m1 is m2

    def test_second_call_does_not_overwrite_config(self):
        config1 = DatabaseConfig()
        config1.host = "host-original"

        DatabaseManager(config1)

        config2 = DatabaseConfig()
        config2.host = "host-replacement"

        manager = DatabaseManager(config2)

        assert manager.config.host == "host-original"

    def test_none_config_does_not_overwrite_existing_config(self):
        config = DatabaseConfig()
        config.host = "myhost"

        DatabaseManager(config)
        manager = DatabaseManager(None)  # as AgentConversationsReminder calls it

        assert manager.config.host == "myhost"

    def test_first_call_stores_config(self):
        config = DatabaseConfig()
        config.dbname = "testdb"

        manager = DatabaseManager(config)

        assert manager.config.dbname == "testdb"

    def test_initialized_flag_set_after_first_call(self):
        config = DatabaseConfig()
        manager = DatabaseManager(config)
        assert hasattr(manager, '_initialized')
        assert manager._initialized is True


# ---------------------------------------------------------------------------
# DatabaseConfig
# ---------------------------------------------------------------------------

class TestDatabaseConfig:
    def test_default_port(self):
        with patch.dict("os.environ", {"DB_PORT": "5433"}):
            # DatabaseConfig default values are evaluated at class definition time,
            # so we verify the dataclass field contract rather than re-reading env.
            config = DatabaseConfig()
            # port field exists and is an int
            assert isinstance(config.port, int)

    def test_fields_exist(self):
        config = DatabaseConfig()
        for field in ("host", "port", "dbname", "user", "password"):
            assert hasattr(config, field)


# ---------------------------------------------------------------------------
# get_connection / execute_query (mocked psycopg2)
# ---------------------------------------------------------------------------

class TestDatabaseManagerOperations:
    def _make_manager(self):
        config = DatabaseConfig()
        return DatabaseManager(config)

    def test_execute_query_commits_on_write(self):
        manager = self._make_manager()

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_cursor.__enter__ = MagicMock(return_value=mock_cursor)
        mock_cursor.__exit__ = MagicMock(return_value=False)
        mock_conn.cursor.return_value = mock_cursor

        with patch("psycopg2.connect", return_value=mock_conn):
            manager.execute_query("INSERT INTO t VALUES (%s)", ("v",))

        mock_conn.commit.assert_called_once()
        mock_cursor.execute.assert_called_once_with("INSERT INTO t VALUES (%s)", ("v",))

    def test_execute_query_returns_rows_when_fetch_true(self):
        manager = self._make_manager()

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_cursor.fetchall.return_value = [("row1",), ("row2",)]
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_cursor.__enter__ = MagicMock(return_value=mock_cursor)
        mock_cursor.__exit__ = MagicMock(return_value=False)
        mock_conn.cursor.return_value = mock_cursor

        with patch("psycopg2.connect", return_value=mock_conn):
            result = manager.execute_query("SELECT * FROM t", fetch=True)

        assert result == [("row1",), ("row2",)]
        mock_conn.commit.assert_not_called()

    def test_execute_query_returns_none_when_fetch_false(self):
        manager = self._make_manager()

        mock_conn = MagicMock()
        mock_cursor = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_cursor.__enter__ = MagicMock(return_value=mock_cursor)
        mock_cursor.__exit__ = MagicMock(return_value=False)
        mock_conn.cursor.return_value = mock_cursor

        with patch("psycopg2.connect", return_value=mock_conn):
            result = manager.execute_query("DELETE FROM t")

        assert result is None

    def test_connection_closed_on_exception(self):
        import psycopg2
        manager = self._make_manager()

        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.cursor.side_effect = psycopg2.OperationalError("boom")

        with patch("psycopg2.connect", return_value=mock_conn):
            with pytest.raises(psycopg2.Error):
                manager.execute_query("SELECT 1")

        mock_conn.close.assert_called_once()
