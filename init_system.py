import subprocess
import time
import yaml
import psycopg2
from app.db.config import DatabaseConfig

DOCKER_IMAGE = "ankane/pgvector"
CONTAINER_NAME = "my_postgres"

DB_CONFIG = DatabaseConfig()


def run_command(cmd):
    print(f"👉 Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        raise Exception(f"Command failed: {cmd}")


def docker_setup():
    # Pull image
    run_command(f"docker pull {DOCKER_IMAGE}")

    # Remove existing container if exists
    subprocess.run(f"docker rm -f {CONTAINER_NAME}", shell=True)

    # Run container
    run_command(f"""
    docker run -d \
        --name {CONTAINER_NAME} \
        -e POSTGRES_USER={DB_CONFIG.user} \
        -e POSTGRES_PASSWORD={DB_CONFIG.password} \
        -e POSTGRES_DB={DB_CONFIG.dbname} \
        -p {DB_CONFIG.port}:5432 \
        {DOCKER_IMAGE}
    """)


def wait_for_db():
    print("⏳ Waiting for PostgreSQL to be ready...")
    for _ in range(30):
        try:
            conn = psycopg2.connect(
                host=DB_CONFIG.host,
                port=DB_CONFIG.port,
                dbname=DB_CONFIG.dbname,
                user=DB_CONFIG.user,
                password=DB_CONFIG.password
            )
            conn.close()
            print("✅ PostgreSQL is ready!")
            return
        except psycopg2.OperationalError:
            time.sleep(2)
    raise Exception("Database did not become ready in time")


def init_db():
    conn = psycopg2.connect(
                host=DB_CONFIG.host,
                port=DB_CONFIG.port,
                dbname=DB_CONFIG.dbname,
                user=DB_CONFIG.user,
                password=DB_CONFIG.password
            )
    conn.autocommit = True
    cur = conn.cursor()

    print("📦 Creating extensions...")
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")

    print("📦 Creating tables...")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS conversation_memory (
        id UUID PRIMARY KEY,
        summary TEXT NOT NULL,
        embedding VECTOR(4096) NOT NULL,
        subject_text TEXT NOT NULL,
        date_start TIMESTAMPTZ NOT NULL DEFAULT now(),
        date_end TIMESTAMPTZ NOT NULL DEFAULT now(),
        temp BOOLEAN NOT NULL DEFAULT false,
        layer INTEGER NOT NULL CHECK (layer >= 0)
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS structured_memory (
        id UUID PRIMARY KEY,
        key_text TEXT NOT NULL,
        value_text TEXT NOT NULL,
        embedding VECTOR(4096) NOT NULL,
        conversation_id UUID NOT NULL,
        CONSTRAINT fk_conversation
            FOREIGN KEY (conversation_id)
            REFERENCES conversation_memory(id)
            ON DELETE CASCADE
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS child_parent_conversation (
        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
        id_child UUID NOT NULL,
        id_parent UUID NOT NULL,
        layer INTEGER NOT NULL CHECK (layer >= 0),
        subject_text TEXT NOT NULL,
        temp BOOLEAN NOT NULL DEFAULT false,

        CONSTRAINT fk_child
            FOREIGN KEY (id_child)
            REFERENCES conversation_memory(id)
            ON DELETE CASCADE,

        CONSTRAINT fk_parent
            FOREIGN KEY (id_parent)
            REFERENCES conversation_memory(id)
            ON DELETE CASCADE,

        CONSTRAINT no_self_relation
            CHECK (id_child <> id_parent)
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS file_chunk (
        id UUID PRIMARY KEY,
        file_path TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        embedding VECTOR(4096) NOT NULL,
        last_modified TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS folder_summary (
        id UUID PRIMARY KEY,
        folder_path TEXT NOT NULL,
        summary TEXT NOT NULL,
        embedding VECTOR(4096) NOT NULL,
        depth INTEGER NOT NULL,
        last_modified TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    """)

    cur.close()
    conn.close()
    print("✅ Database initialized successfully!")

def update_yaml_path():
    new_path = input("Enter folder path to use for the RAG: ")
    file_path = "app/agents/services/files_manager/agent.yml"

    # Load YAML file
    with open(file_path, "r") as f:
        data = yaml.safe_load(f)

    # Update the path (assuming first item in list)
    if "paths" in data and len(data["paths"]) > 0:
        data["paths"][0]["path"] = new_path

    # Write back to file
    with open(file_path, "w") as f:
        yaml.safe_dump(data, f, default_flow_style=False)

    print("Path updated successfully!")


def main():
    docker_setup()
    wait_for_db()
    init_db()
    update_yaml_path()


if __name__ == "__main__":
    main()
