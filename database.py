"""
database.py
-----------
Responsible for all SQLite database work:
- Creating the database and tables (if they do not already exist)
- Saving a completed experiment and its individual responses
- Loading experiment history
- Loading a single experiment (used as a baseline for drift analysis)

Keeping all database code in one file makes it easy to explain in a viva:
"app.py never talks to SQLite directly, it always goes through database.py"
"""

import sqlite3
from datetime import datetime

DB_PATH = "llm_monitor.db"


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """
    Create (or open) the SQLite database file and return a connection.
    check_same_thread=False is needed because Streamlit can call this
    from different internal threads.
    """
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """
    Create the 'experiments' and 'responses' tables if they do not exist yet.
    This is safe to call every time the app starts.
    """
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            prompt TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature REAL NOT NULL,
            num_runs INTEGER NOT NULL,
            consistency_score REAL NOT NULL,
            avg_word_count REAL NOT NULL,
            avg_sentence_count REAL NOT NULL,
            avg_response_time REAL NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id INTEGER NOT NULL,
            run_number INTEGER NOT NULL,
            response_text TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            sentence_count INTEGER NOT NULL,
            response_time REAL NOT NULL,
            FOREIGN KEY (experiment_id) REFERENCES experiments (id)
        )
    """)

    conn.commit()


def save_experiment(conn: sqlite3.Connection, experiment_data: dict) -> int:
    """
    Save one experiment summary row into the 'experiments' table.
    experiment_data must contain the keys used in the INSERT statement below.
    Returns the new experiment's id (used to link individual responses to it).
    """
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO experiments (
            timestamp, prompt, prompt_version, model, temperature,
            num_runs, consistency_score, avg_word_count,
            avg_sentence_count, avg_response_time
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        experiment_data["timestamp"],
        experiment_data["prompt"],
        experiment_data["prompt_version"],
        experiment_data["model"],
        experiment_data["temperature"],
        experiment_data["num_runs"],
        experiment_data["consistency_score"],
        experiment_data["avg_word_count"],
        experiment_data["avg_sentence_count"],
        experiment_data["avg_response_time"],
    ))
    conn.commit()
    return cursor.lastrowid


def save_responses(conn: sqlite3.Connection, experiment_id: int, responses: list) -> None:
    """
    Save each individual run's response for a given experiment.
    'responses' is a list of dicts, one per run, each containing:
    run_number, response_text, word_count, sentence_count, response_time
    """
    cursor = conn.cursor()
    for r in responses:
        cursor.execute("""
            INSERT INTO responses (
                experiment_id, run_number, response_text,
                word_count, sentence_count, response_time
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            experiment_id,
            r["run_number"],
            r["response_text"],
            r["word_count"],
            r["sentence_count"],
            r["response_time"],
        ))
    conn.commit()


def get_all_experiments(conn: sqlite3.Connection) -> list:
    """
    Return every saved experiment, most recent first, as a list of dicts.
    Used for the 'Historical Experiments' table and the baseline dropdown.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM experiments ORDER BY id DESC")
    rows = cursor.fetchall()
    return [dict(row) for row in rows]


def get_experiment_by_id(conn: sqlite3.Connection, experiment_id: int) -> dict:
    """
    Return a single experiment's summary row as a dict, or None if not found.
    Used when the user picks a baseline experiment for drift analysis.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
    row = cursor.fetchone()
    return dict(row) if row else None


def get_responses_by_experiment(conn: sqlite3.Connection, experiment_id: int) -> list:
    """
    Return every individual response row belonging to one experiment.
    Used in the 'Response Analysis' table.
    """
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM responses WHERE experiment_id = ? ORDER BY run_number ASC",
        (experiment_id,)
    )
    rows = cursor.fetchall()
    return [dict(row) for row in rows]


def now_timestamp() -> str:
    """Helper: current timestamp as a readable string, used when saving experiments."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
