from .file_loader import DocumentProcessor
import asyncio
import uuid
import datetime
from datetime import timezone
from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager
from pathlib import Path
from typing import Optional, List, Tuple


def _get_last_modified_date_if_file_exista_in_db(
    file_path: Path,
) -> Optional[datetime.datetime]:
    """Get the last modified date of a file if it exists in the database.

    Args:
        file_path: Path object representing the file path

    Returns:
        datetime.datetime: Last modified timestamp if file exists, None otherwise
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        SELECT file_path, last_modified
        FROM file_chunk
        WHERE file_path = %s
    """
    result = db_manager.execute_query(query, (str(file_path),), fetch=True)
    return result[0][1] if result else None


def get_all_file_paths_in_db() -> List[str]:
    """Retrieve all file paths stored in the database.

    Returns:
        List[str]: List of all file paths in the database
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        SELECT DISTINCT file_path
        FROM file_chunk
    """
    result = db_manager.execute_query(query, fetch=True)
    return [x[0] for x in result] if result else []


def remove_file_chunks_from_db(file_path: Path) -> None:
    """Remove all chunks associated with a file from the database.

    Args:
        file_path: Path object representing the file path to remove
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        DELETE FROM file_chunk
        WHERE file_path = %s
    """
    db_manager.execute_query(query, (str(file_path),))


async def retrieve_chunks_from_db(
    query: str, embedding, k: int = 10
) -> List[Tuple[str, int]]:
    """Retrieve similar chunks from the database based on query embedding.

    Args:
        query: Search query string
        embedding: Embedding model instance
        k: Number of similar chunks to retrieve (default: 10)

    Returns:
        List[Tuple[str, int]]: List of tuples containing (file_path, chunk_index)
    """
    query_embedding = await embedding.aembed_query(query)

    def _db_fetch():
        db_config = DatabaseConfig()
        db_manager = DatabaseManager(db_config)
        select_query = """
            SELECT file_path, chunk_index
            FROM file_chunk
            ORDER BY embedding <-> %s::vector
            LIMIT %s
        """
        return db_manager.execute_query(select_query, (query_embedding, k), fetch=True)

    rows = await asyncio.to_thread(_db_fetch)
    return rows or []


def create_file_chunks(file_path: Path, embedding_model, processor: DocumentProcessor = None) -> Optional[str]:
    """Process a file and create chunks for embedding.

    Args:
        file_path: Path object representing the file to process
        embedding_model: Embedding model instance for creating embeddings
        processor: DocumentProcessor instance to use; a default one is created if not provided

    Returns:
        Optional[str]: Summary of the file with filename, or None if invalid extension
    """
    if processor is None:
        processor = DocumentProcessor()

    # Check if file extension is valid
    if processor.get_valid_file_extension(str(file_path)) is None:
        return None

    # Get file's last modified timestamp
    last_modified = datetime.datetime.fromtimestamp(
        file_path.stat().st_mtime, tz=timezone.utc
    )

    # Check if file already exists in database
    old_last_modified = _get_last_modified_date_if_file_exista_in_db(file_path)

    # Determine if embedding is needed
    need_embedding = True
    if old_last_modified is not None:
        same_date = old_last_modified.astimezone(
            timezone.utc
        ) == last_modified.astimezone(timezone.utc)
        if not same_date:
            remove_file_chunks_from_db(file_path)
        if same_date:
            need_embedding = False

    # Load document chunks
    chunks, suffix, summary = processor.load_document(
        file_path, embedding_model, need_embedding=need_embedding
    )

    # Insert new chunks into database if needed
    if chunks and need_embedding:
        db_config = DatabaseConfig()
        db_manager = DatabaseManager(db_config)

        values = [
            (
                str(uuid.uuid4()),
                str(file_path),
                chunk["paragraph_index"],
                chunk["embedding"],
                last_modified,
            )
            for chunk in chunks
        ]

        insert_query = """
                INSERT INTO file_chunk (
                    id, file_path, chunk_index, embedding, last_modified
                )
                VALUES (%s, %s, %s, %s, %s)
            """

        db_manager.execute_many(insert_query, values)

    # Return summary with file name
    return f"File name: {str(file_path)}\n Beginning of the file: {summary}"
