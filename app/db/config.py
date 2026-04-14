from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass
class DatabaseConfig:
    host: str = os.getenv("DB_HOST")
    port: int = int(os.getenv("DB_PORT", 5432))
    dbname: str = os.getenv("DB_NAME")
    user: str = os.getenv("DB_USER")
    password: str = os.getenv("DB_PASSWORD")