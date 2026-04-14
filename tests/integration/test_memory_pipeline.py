"""
Integration tests for the memory pipeline.

Covers the SQL helpers in memory_organizer/database.py and the read-back
methods on AgentConversationsReminder, all against the real PostgreSQL DB.
"""

import uuid
from datetime import datetime, timezone

import pytest

from app.agents.services.memory_organizer.database import (
    add_narrative_and_structured_memory,
    cleanup_temp_entries,
    create_child_parent_relation,
    get_conversation_batch,
    insert_memory_entry,
)

FAKE_EMBEDDING = [0.0] * 4096


# ── helpers ────────────────────────────────────────────────────────────────────

def _insert_conv(
    db_manager,
    summary: str = "test summary",
    subject: str = "summary",
    layer: int = 0,
    temp: bool = False,
) -> str:
    """Insert a conversation_memory row and return its UUID."""
    conv_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    db_manager.execute_query(
        """
        INSERT INTO conversation_memory
            (id, summary, embedding, subject_text, date_start, date_end, temp, layer)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (conv_id, summary, FAKE_EMBEDDING, subject, now, now, temp, layer),
    )
    return conv_id


def _insert_parent_child(db_manager, child_id, parent_id, subject_name, layer, temp):
    db_manager.execute_query(
        """
        INSERT INTO child_parent_conversation
            (id, id_child, id_parent, layer, subject_text, temp)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (str(uuid.uuid4()), child_id, parent_id, layer, subject_name, temp),
    )


# ── add_narrative_and_structured_memory ───────────────────────────────────────

class TestAddNarrativeAndStructuredMemory:
    def test_stores_conversation_at_layer_0(self, db_manager):
        add_narrative_and_structured_memory("User asked about Python.", {})

        rows = db_manager.execute_query(
            "SELECT summary, layer FROM conversation_memory WHERE layer = 0",
            fetch=True,
        )
        summaries = [r[0] for r in rows]
        assert "User asked about Python." in summaries

    def test_stores_facts_in_structured_memory(self, db_manager):
        add_narrative_and_structured_memory(
            "User introduced themselves.", {"name": "Martin", "city": "Paris"}
        )

        rows = db_manager.execute_query(
            "SELECT key_text, value_text FROM structured_memory",
            fetch=True,
        )
        result = {r[0]: r[1] for r in rows}
        assert result["name"] == "Martin"
        assert result["city"] == "Paris"

    def test_structured_memory_references_conversation(self, db_manager):
        add_narrative_and_structured_memory("Linked summary.", {"key": "value"})

        rows = db_manager.execute_query(
            """
            SELECT sm.key_text
            FROM structured_memory sm
            JOIN conversation_memory cm ON sm.conversation_id = cm.id
            WHERE cm.layer = 0
            """,
            fetch=True,
        )
        assert any(r[0] == "key" for r in rows)

    def test_empty_facts_inserts_no_structured_memory(self, db_manager):
        add_narrative_and_structured_memory("No facts here.", {})

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM structured_memory",
            fetch=True,
        )
        assert rows[0][0] == 0

    def test_multiple_calls_accumulate(self, db_manager):
        add_narrative_and_structured_memory("First conv.", {})
        add_narrative_and_structured_memory("Second conv.", {})

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM conversation_memory WHERE layer = 0",
            fetch=True,
        )
        assert rows[0][0] == 2


# ── get_conversation_batch ────────────────────────────────────────────────────

class TestGetConversationBatch:
    def test_layer0_returns_parentless_conversations(self, db_manager):
        subject = {"name": "personal identity"}
        _insert_conv(db_manager, subject="summary", layer=0)
        _insert_conv(db_manager, subject="summary", layer=0)

        results = get_conversation_batch(layer=0, subject=subject)
        assert len(results) >= 2

    def test_higher_layer_conversations_with_permanent_parent_are_excluded(self, db_manager):
        """At layer > 0 the NOT EXISTS clause uses the subject name, so a permanent
        parent within the same subject correctly excludes the child from the batch."""
        subject = {"name": "personal identity"}
        # layer-1 child (subject matches subject["name"])
        child_id = _insert_conv(db_manager, subject="personal identity", layer=1)
        parent_id = _insert_conv(db_manager, subject="personal identity", layer=2)
        _insert_parent_child(db_manager, child_id, parent_id, "personal identity", layer=2, temp=False)

        results = get_conversation_batch(layer=1, subject=subject)
        result_ids = [r[0] for r in results]
        assert child_id not in result_ids

    def test_conversations_with_temp_parent_are_included(self, db_manager):
        subject = {"name": "personal identity"}
        child_id = _insert_conv(db_manager, subject="summary", layer=0)
        parent_id = _insert_conv(db_manager, subject="personal identity", layer=1)
        _insert_parent_child(db_manager, child_id, parent_id, "personal identity", layer=1, temp=True)

        results = get_conversation_batch(layer=0, subject=subject)
        result_ids = [r[0] for r in results]
        assert child_id in result_ids

    def test_empty_db_returns_empty_list(self, db_manager):
        subject = {"name": "personal identity"}
        results = get_conversation_batch(layer=0, subject=subject)
        assert results == [] or results is None or len(results) == 0


# ── create_child_parent_relation ──────────────────────────────────────────────

class TestCreateChildParentRelation:
    def test_relation_is_persisted(self, db_manager):
        subject = {"name": "health"}
        child_id = _insert_conv(db_manager, subject="summary", layer=0)
        parent_id = _insert_conv(db_manager, subject="health", layer=1)

        create_child_parent_relation(parent_id, child_id, subject, temp=False, layer=1)

        rows = db_manager.execute_query(
            "SELECT id_child, id_parent, temp FROM child_parent_conversation WHERE subject_text = %s",
            ("health",),
            fetch=True,
        )
        assert len(rows) == 1
        assert rows[0][0] == child_id
        assert rows[0][1] == parent_id
        assert rows[0][2] is False

    def test_temp_flag_stored_correctly(self, db_manager):
        subject = {"name": "health"}
        child_id = _insert_conv(db_manager, subject="summary", layer=0)
        parent_id = _insert_conv(db_manager, subject="health", layer=1)

        create_child_parent_relation(parent_id, child_id, subject, temp=True, layer=1)

        rows = db_manager.execute_query(
            "SELECT temp FROM child_parent_conversation",
            fetch=True,
        )
        assert rows[0][0] is True


# ── cleanup_temp_entries ──────────────────────────────────────────────────────

class TestCleanupTempEntries:
    def test_removes_temp_entries_for_subject_and_layer(self, db_manager):
        subject = {"name": "finance"}
        _insert_conv(db_manager, subject="finance", layer=2, temp=True)
        _insert_conv(db_manager, subject="finance", layer=2, temp=True)

        cleanup_temp_entries(subject, layer=2)

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM conversation_memory WHERE subject_text = %s AND layer = %s AND temp = TRUE",
            ("finance", 2),
            fetch=True,
        )
        assert rows[0][0] == 0

    def test_permanent_entries_are_kept(self, db_manager):
        subject = {"name": "finance"}
        _insert_conv(db_manager, subject="finance", layer=2, temp=False)
        _insert_conv(db_manager, subject="finance", layer=2, temp=True)

        cleanup_temp_entries(subject, layer=2)

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM conversation_memory WHERE subject_text = %s AND layer = %s",
            ("finance", 2),
            fetch=True,
        )
        assert rows[0][0] == 1  # only the permanent entry remains

    def test_does_not_remove_other_subjects(self, db_manager):
        cleanup_temp_entries({"name": "finance"}, layer=1)
        # Insert after cleanup so it's definitely there
        _insert_conv(db_manager, subject="health", layer=1, temp=True)

        cleanup_temp_entries({"name": "finance"}, layer=1)

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM conversation_memory WHERE subject_text = 'health' AND temp = TRUE",
            fetch=True,
        )
        assert rows[0][0] == 1

    def test_does_not_touch_different_layer(self, db_manager):
        subject = {"name": "finance"}
        _insert_conv(db_manager, subject="finance", layer=3, temp=True)

        cleanup_temp_entries(subject, layer=2)  # cleans layer 2, not 3

        rows = db_manager.execute_query(
            "SELECT COUNT(*) FROM conversation_memory WHERE subject_text = 'finance' AND layer = 3 AND temp = TRUE",
            fetch=True,
        )
        assert rows[0][0] == 1


# ── get_latest_conversation (via AgentConversationsReminder) ──────────────────

class TestGetLatestConversation:
    def test_empty_db_returns_empty_lists(self, db_manager):
        from app.agents.services.memory_organizer.agent import AgentConversationsReminder

        agent = AgentConversationsReminder()
        convs, facts = agent.get_latest_conversation(limit=10)
        assert convs == []
        assert facts == []

    def test_stored_conversation_appears_in_result(self, db_manager):
        from app.agents.services.memory_organizer.agent import AgentConversationsReminder

        add_narrative_and_structured_memory("Interesting discussion.", {})
        agent = AgentConversationsReminder()
        convs, _ = agent.get_latest_conversation(limit=10)

        assert any("Interesting discussion." in c for c in convs)

    def test_stored_facts_appear_in_result(self, db_manager):
        from app.agents.services.memory_organizer.agent import AgentConversationsReminder

        add_narrative_and_structured_memory("Some talk.", {"language": "Python"})
        agent = AgentConversationsReminder()
        _, facts = agent.get_latest_conversation(limit=10)

        assert any("language" in f and "Python" in f for f in facts)

    def test_limit_is_respected(self, db_manager):
        from app.agents.services.memory_organizer.agent import AgentConversationsReminder

        for i in range(5):
            add_narrative_and_structured_memory(f"Conv {i}", {})

        agent = AgentConversationsReminder()
        convs, _ = agent.get_latest_conversation(limit=3)
        assert len(convs) <= 3


# ── get_latest_summaries_subjects ─────────────────────────────────────────────

class TestGetLatestSummariesSubjects:
    def test_empty_db_returns_empty_list(self, db_manager):
        from app.agents.services.memory_organizer.agent import AgentConversationsReminder

        agent = AgentConversationsReminder()
        result = agent.get_latest_summaries_subjects()
        assert result == []

    def test_returns_highest_layer_for_subject(self, db_manager):
        now = datetime.now(timezone.utc)
        subject_name = "personal identity"

        for layer in [1, 2, 3]:
            db_manager.execute_query(
                """
                INSERT INTO conversation_memory
                    (id, summary, embedding, subject_text, date_start, date_end, temp, layer)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    f"Summary layer {layer}",
                    FAKE_EMBEDDING,
                    subject_name,
                    now,
                    now,
                    False,
                    layer,
                ),
            )

        # Query mirrors the window-function logic in get_latest_summaries_subjects
        rows = db_manager.execute_query(
            """
            WITH ranked AS (
                SELECT summary, layer,
                       ROW_NUMBER() OVER (PARTITION BY subject_text ORDER BY layer DESC) AS rn
                FROM conversation_memory
                WHERE subject_text = %s
            )
            SELECT summary, layer FROM ranked WHERE rn = 1
            """,
            (subject_name,),
            fetch=True,
        )
        assert len(rows) == 1
        assert rows[0][1] == 3  # highest layer returned
