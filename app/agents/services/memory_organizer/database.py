import uuid
from datetime import datetime
import logging
from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager
from app.models import embeddings

logger = logging.getLogger(__name__)

_db_manager = DatabaseManager(DatabaseConfig())


def get_conversation_batch(layer: int, subject: dict) -> list:
    """Retrieve a batch of conversations for the given layer and subject.

    First, select conversation in current layer that don't have a parent.
    Second, select conversations in current layer that have a parent but is temporary.
    """

    try:
        subject_no_parent = "summary" if layer == 0 else subject["name"]
        query = """
                SELECT cm.id,
                    cm.summary,
                    cm.embedding,
                    cm.date_start,
                    cm.date_end,
                    cm.subject_text
                FROM conversation_memory cm
                WHERE cm.layer = %s
                AND cm.subject_text = %s
                AND NOT EXISTS (
                    SELECT 1
                    FROM child_parent_conversation cpc
                    WHERE cpc.id_child = cm.id
                    AND cpc.subject_text = %s
                )

                UNION

                SELECT conversation_memory.id,
                       conversation_memory.summary,
                       conversation_memory.embedding,
                       conversation_memory.date_start,
                       conversation_memory.date_end,
                       conversation_memory.subject_text
                FROM conversation_memory
                LEFT JOIN child_parent_conversation
                    ON child_parent_conversation.id_child=conversation_memory.id
                WHERE child_parent_conversation.subject_text = %s
                  AND child_parent_conversation.layer = %s
                  AND child_parent_conversation.temp = TRUE;
            """
        params = (layer, subject_no_parent, subject_no_parent, subject["name"], layer + 1)
        return _db_manager.execute_query(query, params, fetch=True)
    except Exception as e:
        raise RuntimeError(f"Database query failed: {str(e)}")


def add_narrative_and_structured_memory(
    summary: str,
    facts_in_conversation: dict,
) -> None:
    """Store conversation summary and extracted facts in database.

    Args:
        summary (str): Conversation summary
        facts_in_conversation (dict): Extracted facts from conversation
    """
    embedding = embeddings.embed_query(summary)

    summary_id = str(uuid.uuid4())
    date = datetime.utcnow()

    query = """
        INSERT INTO conversation_memory (
            id, summary, embedding, subject_text, date_start, date_end, temp, layer
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = (summary_id, summary, embedding, "summary", date, date, False, 0)
    _db_manager.execute_query(query, params)

    for key, value in facts_in_conversation.items():
        embedding = embeddings.embed_query(f"{key}: {value}")
        query = """
            INSERT INTO structured_memory (
                id, key_text, value_text, embedding, conversation_id
            )
            VALUES (%s, %s, %s, %s, %s)
        """
        params = (str(uuid.uuid4()), key, value, embedding, summary_id)
        _db_manager.execute_query(query, params)


def cleanup_temp_entries(subject: dict, layer: int) -> None:
    """Remove temporary entries for the next layer."""
    query = """
        DELETE FROM conversation_memory
        WHERE subject_text = %s AND layer = %s AND temp = %s;
    """
    params = (subject['name'], layer, True)
    _db_manager.execute_query(query, params)


def create_child_parent_relation(
        parent_id: str,
        child_id: str,
        subject: dict,
        temp: bool,
        layer: int
    ) -> None:
    """Create a relationship between parent and child memories."""
    logger.info("Start: _create_child_parent_relation()")

    query = """
        INSERT INTO child_parent_conversation (
            id, id_child, id_parent, layer, subject_text, temp
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    params = (
        str(uuid.uuid4()),
        child_id,
        parent_id,
        layer,
        subject['name'],
        temp
    )
    _db_manager.execute_query(query, params)
    logger.info("End: _create_child_parent_relation()")


def insert_memory_entry(
        new_id: str,
        summary: str,
        embedding: str,
        subject: dict,
        date_start: str,
        date_end: str,
        temp: bool,
        layer: int
    ) -> None:
    """Insert a new memory entry into the database."""
    logger.info("Start: _insert_memory_entry()")

    query = """
        INSERT INTO conversation_memory (
            id, summary, embedding, subject_text,
            date_start, date_end, temp, layer
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """
    params = (
        new_id,
        summary,
        embedding,
        subject['name'],
        date_start,
        date_end,
        temp,
        layer
    )
    _db_manager.execute_query(query, params)
    logger.info("End: _insert_memory_entry()")
