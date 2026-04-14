import uuid
import datetime
from pathlib import Path
from typing import List, Optional, Tuple
from langchain_core.messages import HumanMessage, SystemMessage
from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager


def get_subfolder_summary(d: str) -> Optional[Tuple[str, str]]:
    """Retrieve summary for a specific folder path from database.
    
    Args:
        d: Folder path to retrieve summary for
        
    Returns:
        Tuple of (folder_path, summary) if found, None otherwise
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        SELECT folder_path, summary
        FROM folder_summary
        WHERE folder_path = %s
    """
    result = db_manager.execute_query(query, (d,), fetch=True)
    return result[0] if result else None


def get_folders_paths_in_db() -> List[str]:
    """Retrieve all folder paths currently stored in database.
    
    Returns:
        List of folder paths
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        SELECT DISTINCT folder_path
        FROM folder_summary
    """
    result = db_manager.execute_query(query, fetch=True)
    return [x[0] for x in result] if result else []


def remove_folder_from_db(folder_path: str) -> None:
    """Remove a folder entry from database.
    
    Args:
        folder_path: Path of folder to remove
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query = """
        DELETE FROM folder_summary
        WHERE folder_path = %s
    """
    db_manager.execute_query(query, (str(folder_path),))


def add_summary_to_db(d: Path, summary: str, embedding_model, current_depth: int) -> None:
    """Add folder summary to database.
    
    Args:
        d: Folder path
        summary: Summary text to store
        embedding_model: Embedding model for generating vector representation
        current_depth: Depth level of folder in directory structure
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    chunk_id = str(uuid.uuid4())
    last_modified = datetime.datetime.fromtimestamp(d.stat().st_mtime)

    insert_query = """
        INSERT INTO folder_summary (
            id, folder_path, summary, embedding, last_modified, depth
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """
    db_manager.execute_query(insert_query, (chunk_id, str(d), summary, embedding_model.embed_documents([summary])[0], last_modified, current_depth))


def retrieve_folders_from_db_based_on_depth(depth: int = 2) -> List[Tuple[str, str]]:
    """Retrieve folders from database based on depth threshold.
    
    Args:
        query: Search query (unused in this function but kept for interface consistency)
        depth: Maximum depth level to retrieve folders from
        
    Returns:
        List of tuples containing (folder_path, summary)
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    select_query = """
        SELECT folder_path, summary
        FROM folder_summary
        WHERE depth < %s
    """
    rows = db_manager.execute_query(select_query, (depth,), fetch=True)
    return rows


def retrieve_folders_from_db(query: str, embedding, k: int = 10) -> List[Tuple[str, str]]:
    """Retrieve folders from database based on similarity to query.
    
    Args:
        query: Search query string
        embedding: Embedding model for generating vector representation
        k: Number of results to return (default: 10)
        
    Returns:
        List of tuples containing (folder_path, summary)
    """
    db_config = DatabaseConfig()
    db_manager = DatabaseManager(db_config)

    query_embedding = embedding.embed_query(query)

    select_query = """
        SELECT folder_path, summary
        FROM folder_summary
        ORDER BY embedding <-> %s::vector
        LIMIT %s
    """
    rows = db_manager.execute_query(select_query, (query_embedding, k), fetch=True)
    return rows


def create_folder_summary(model, embedding, current_path: Path, subfolders_in_folder: List[str], files_in_folder: List[str], current_depth: int) -> str:
    """Create and store a summary of a folder.
    
    Args:
        model: Language model for generating summary
        embedding: Embedding model for vector representation
        current_path: Path of current folder
        subfolders_in_folder: List of subfolder names
        files_in_folder: List of file names
        current_depth: Current depth level in directory structure
        
    Returns:
        Generated summary text
    """
    # Create summary of the folder based on current_path, subfolders_in_folder and files_in_folder
    prompt = [
        SystemMessage(
            content=(
                "You are an AI agent designed to analyze and provide a comprehensive description of a folder. "
                "You leverage the folder's path name, the names of files contained within, "
                "and the descriptions of its subfolders to generate a summary of the folder without "
                "putting too much details about subfolders. Keep the summary concise and informative. \n"
            )
        ),
        HumanMessage(content=(f"*Folder's path {str(current_path)}*:\n" + "Files inside the folder:\n" + "\n".join(f"- {m}" for m in files_in_folder) + "\n\n*Subfolders*:\n" + "\n".join(f"- {m}" for m in subfolders_in_folder))),
    ]

    summary = model.invoke(prompt)

    add_summary_to_db(current_path, summary, embedding, current_depth)
    
    return summary