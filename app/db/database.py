# Create database.py file with:
import psycopg2
from contextlib import contextmanager
from typing import Generator, Optional, List, Tuple
from app.db.config import DatabaseConfig
import logging

logger = logging.getLogger(__name__)

class DatabaseManager:
    _instance = None

    def __new__(cls, config: DatabaseConfig = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            if config:
                cls._instance.config = config
        return cls._instance

    def __init__(self, config: DatabaseConfig = None):
        if not hasattr(self, '_initialized'):
            self.config = config
            self._initialized = True
    
    @contextmanager
    def get_connection(self) -> Generator[psycopg2.extensions.connection, None, None]:
        conn = None
        try:
            conn = psycopg2.connect(
                host=self.config.host,
                port=self.config.port,
                dbname=self.config.dbname,
                user=self.config.user,
                password=self.config.password
            )
            yield conn
        except psycopg2.Error as e:
            logger.error(f"Database connection error: {e}")
            raise
        finally:
            if conn:
                conn.close()
    
    def execute_query(self, query: str, params: Optional[tuple] = None,
                     fetch: bool = False) -> Optional[List[Tuple]]:
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                if fetch:
                    return cur.fetchall()
                conn.commit()
        return None

    def execute_many(self, query: str, params_list: List[tuple]) -> None:
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(query, params_list)
                conn.commit()