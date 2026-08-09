import os
import psycopg2
from dotenv import load_dotenv

# Reads the .env file and makes its values available via os.getenv(...)
load_dotenv()


def get_connection():
    """Opens a fresh connection to PostgreSQL using credentials from .env."""
    return psycopg2.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        sslmode=os.getenv("DB_SSLMODE", "prefer"),
    )


def create_session(session_id: str):
    """Inserts a new row into the sessions table."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO sessions (id) VALUES (%s)", (session_id,))
    conn.commit()
    cur.close()
    conn.close()


def save_message(session_id: str, role: str, content: str):
    """Adds one message (a question or an answer) to the messages table."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO messages (session_id, role, content) VALUES (%s, %s, %s)",
        (session_id, role, content),
    )
    conn.commit()
    cur.close()
    conn.close()


def get_history(session_id: str):
    """Fetches the full conversation for a session, in chronological order,
    formatted exactly how our LLM function expects it."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content FROM messages WHERE session_id = %s ORDER BY created_at ASC",
        (session_id,),
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()

    # Convert database rows into the [{"role": ..., "content": ...}, ...]
    # format our LLM function has expected from the very beginning.
    return [{"role": role, "content": content} for role, content in rows]


def session_exists(session_id: str) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM sessions WHERE id = %s", (session_id,))
    result = cur.fetchone()
    cur.close()
    conn.close()
    return result is not None