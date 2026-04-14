from app.agents.base import Embedding
from app.agents.base import ModelLLM
import asyncio
import os

import yaml
import logging
from app.tools.utils import repair_list_json
from .folder_summary import (
    get_subfolder_summary,
    create_folder_summary,
    get_folders_paths_in_db,
    remove_folder_from_db,
    retrieve_folders_from_db_based_on_depth,
)
from .file_summary import (
    create_file_chunks,
    get_all_file_paths_in_db,
    remove_file_chunks_from_db,
    retrieve_chunks_from_db,
)

from .file_loader import DocumentProcessor
from pathlib import Path
from typing import List, Dict
from app.agents.utils import singleton
from app.db.config import DatabaseConfig
from app.db.database import DatabaseManager

logger = logging.getLogger(__name__)


@singleton
class AgentFilesManager(ModelLLM, Embedding):
    """
    Agent responsible for managing files, organizing them and store them to easy found them when needed
    """

    def __init__(self):
        """
        Initialize the AgentFilesManager.

        Sets up database connection, loads agent configuration, and initializes
        parent classes (ModelLLM and Embedding).
        """
        ModelLLM.__init__(self)
        Embedding.__init__(self)

        # Initialize database manager
        db_config = DatabaseConfig()
        self.db_manager = DatabaseManager(db_config)

        # Load agent configuration
        with open("app/agents/services/files_manager/agent.yml", "r") as file:
            agent_yml = yaml.safe_load(file)

        self.paths: List[Dict] = agent_yml["paths"]
        self.max_depth: int = agent_yml["max_depth"]
        self.processor = DocumentProcessor()

    async def guess_if_need_rag(self, query: str, agent_files_knowledge: str) -> bool:
        """
        Determine if Retrieval-Augmented Generation (RAG) is needed for the query.

        Analyzes the query, agent knowledge, and external document summaries
        to decide whether information retrieval is necessary.

        Args:
            query (str): The user's query to analyze
            agent_files_knowledge (str): The agent's internal knowledge about files

        Returns:
            bool: True if RAG is needed, False otherwise
        """
        global_folders = retrieve_folders_from_db_based_on_depth(depth = 2)
        global_folders = "\n".join(
            [folder[1].replace("\n", "") for folder in global_folders]
        )

        prompt = (
            f"Agent's internal knowledge: {agent_files_knowledge}\n\n"
            "Summaries of external documents available for potential use:\n"
            f"{global_folders}\n\n"
            "**Task:**\n"
            f"Determine if answering the question '{query}' necessitates retrieving information from these external documents.\n\n"
            "**Response Guidelines:**\n"
            "Return only one word:\n"
            "- If retrieval is needed or the summary have the information, respond with 'RAG'.\n"
            "- If not, respond with 'DIRECT', ensuring summaries don't unduly influence this choice.\n"
        )

        response = (await self.large_llm.ainvoke(prompt)).lower()
        return response == "rag"

    def scan_folder(self, root_path: str) -> None:
        """
        Recursively scan a folder and create summaries for files and subfolders.

        Args:
            root_path (str): The root path to scan
        """
        try:
            root = Path(root_path).resolve()
        except Exception as e:
            logger.error(f"Error scanning folder {root_path}: {str(e)}")
            raise

        def _walk(current_path: Path, current_depth: int) -> None:
            """
            Recursively walk through directories.

            Args:
                current_path (Path): Current directory path
                current_depth (int): Current depth in the directory tree
            """
            if current_depth > self.max_depth:
                return

            # First go deeper (bottom first)
            subdirectories = []
            files = []

            for item in current_path.iterdir():
                if item.is_dir():
                    subdirectories.append(item)
                    _walk(item, current_depth + 1)
                else:
                    files.append(item)

            # Then process current folder (bottom → top)
            files_in_folder = []
            for f in files:
                logger.info(f"scaning: {str(f)}")
                file_summary = create_file_chunks(f, self.embeddings, self.processor)

                if file_summary:
                    files_in_folder.append(file_summary)

            subfolders_in_folder = []
            for d in subdirectories:
                logger.info(f"scaning: {str(d)}")

                subfolder_summary = get_subfolder_summary(str(d))

                if subfolder_summary:
                    subfolders_in_folder.append(subfolder_summary)

            # Summary of the folder
            create_folder_summary(
                self.large_llm,
                self.embeddings,
                current_path,
                subfolders_in_folder,
                files_in_folder,
                current_depth,
            )

        _walk(root, 0)

    def _remove_missing_files(self) -> None:
        """
        Remove database entries for files and folders that no longer exist on disk.

        This ensures the database stays in sync with the actual file system.
        """
        # Get list of files in the database
        db_file_paths = get_all_file_paths_in_db()

        # Get list of folders in the database
        db_folder_paths = get_folders_paths_in_db()

        # Get files and folders that do not exist anymore but are in DB
        db_file_paths_to_remove = [
            path for path in db_file_paths if not os.path.exists(path)
        ]
        db_folder_paths_to_remove = [
            path for path in db_folder_paths if not os.path.exists(path)
        ]

        # Remove from DB
        for path in db_file_paths_to_remove:
            remove_file_chunks_from_db(path) # TODO can be only one database call

        for path in db_folder_paths_to_remove:
            remove_folder_from_db(path)

    def sync_files(self) -> None:
        """
        Synchronize file system with database.

        This method checks for missing files/folders and scans specified paths
        to update the database with current file system state.
        """
        # Check that files/folders in db still exists and remove them from the database if they don't
        self._remove_missing_files()

        # Scan wanted folders
        for path in self.paths:
            self.scan_folder(path["path"])

    async def get_useful_chunks(self, query: str, agent_file_knowledge: str, agent_description: str) -> List:
        """
        Get useful chunks of files from database based on a query.
        """
        # Create queries to find potential good informations based on the query and agent_file_knowledge
        prompt = f"Return ONLY a JSON array of strings. No explanation, no extra text. Example: ['query1', 'query2', 'query3']. "\
            f"Knowing the current agent is: {agent_description}, and the agent has the following knowledge: {agent_file_knowledge}. "\
            f"Give a list of 4 RAG queries that could be needed to answer user query: {query}."

        # Run the prompt and get the queries
        rag_queries = repair_list_json(await self.large_llm.ainvoke(prompt))

        # Run all sub-queries in parallel
        chunk_id_lists = await asyncio.gather(*[
            retrieve_chunks_from_db(q, self.embeddings, k=10) for q in rag_queries
        ])

        # Flatten and remove duplicates
        chunks_ids = list(set(item for sublist in chunk_id_lists for item in sublist))

        if len(chunks_ids) == 0:
            return []

        needed_file_paths = list(set([file_name for file_name, _ in chunks_ids]))

        # Get needed files
        files = {}
        for path in needed_file_paths:
            data = self.processor.load_document(path, self.embeddings, need_embedding=False, need_summary=False)[0]
            files[path] = {item["paragraph_index"]: item["content"] for item in data}

        # Transform to the original texts
        chunks = []
        for chunk_path, chunk_id in chunks_ids:
            chunks.append(files[chunk_path][chunk_id])

        # Use a ranking model to get the top 10
        return self.ollama_rerank(query, chunks, top_k=10)
