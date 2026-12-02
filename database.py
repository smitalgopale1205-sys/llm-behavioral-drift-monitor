
"""
database.py
-----------
Handles all PostgreSQL database operations using Supabase.
- Creates experiments and responses tables
- Saves completed experiments and individual responses
- Loads experiment history
- Loads a single experiment for baseline drift analysis
"""

import os
from datetime import datetime

import psycopg
from psycopg.rows import dict_row


def get_database_url():
    """Get the database URL from Streamlit Secrets or local environment."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        try:
            import streamlit as st
            database_url = st.secrets.get("DATABASE_URL")
        except Exception:
            database_url = None

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Configure it in Streamlit Secrets."
        )

    return database_url


def get_connection():
    """Connect to the Supabase PostgreSQL database."""
    return psycopg.connect(
        get_database_url(),
        row_factory=dict_row
    )


def init_db(conn):
    """Create the required tables if they do not exist."""
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            id BIGSERIAL PRIMARY KEY,
            timestamp TEXT NOT NULL,
            prompt TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            model TEXT NOT NULL,
            temperature DOUBLE PRECISION NOT NULL,
            num_runs INTEGER NOT NULL,
            consistency_score DOUBLE PRECISION NOT NULL,
            avg_word_count DOUBLE PRECISION NOT NULL,
            avg_sentence_count DOUBLE PRECISION NOT NULL,
            avg_response_time DOUBLE PRECISION NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS responses (
            id BIGSERIAL PRIMARY KEY,
            experiment_id BIGINT NOT NULL REFERENCES experiments(id)
                ON DELETE CASCADE,
            run_number INTEGER NOT NULL,
            response_text TEXT NOT NULL,
            word_count INTEGER NOT NULL,
            sentence_count INTEGER NOT NULL,
            response_time DOUBLE PRECISION NOT NULL
        )
    """)

    conn.commit()


def save_experiment(conn, experiment_data: dict) -> int:
    """Save an experiment and return its generated ID."""
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO experiments (
            timestamp, prompt, prompt_version, model, temperature,
            num_runs, consistency_score, avg_word_count,
            avg_sentence_count, avg_response_time
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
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

    experiment_id = cursor.fetchone()["id"]
    conn.commit()

    return experiment_id


def save_responses(conn, experiment_id: int, responses: list) -> None:
    """Save all individual responses belonging to an experiment."""
    cursor = conn.cursor()

    for response in responses:
        cursor.execute("""
            INSERT INTO responses (
                experiment_id, run_number, response_text,
                word_count, sentence_count, response_time
            ) VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            experiment_id,
            response["run_number"],
            response["response_text"],
            response["word_count"],
            response["sentence_count"],
            response["response_time"],
        ))

    conn.commit()


def get_all_experiments(conn) -> list:
    """Return all experiments, newest first."""
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM experiments ORDER BY id DESC")
    return cursor.fetchall()


def get_experiment_by_id(conn, experiment_id: int) -> dict:
    """Return one experiment or None."""
    cursor = conn.cursor()

    cursor.execute(
        "SELECT * FROM experiments WHERE id = %s",
        (experiment_id,)
    )

    return cursor.fetchone()


def get_responses_by_experiment(conn, experiment_id: int) -> list:
    """Return all responses for an experiment."""
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM responses
        WHERE experiment_id = %s
        ORDER BY run_number ASC
    """, (experiment_id,))

    return cursor.fetchall()


def now_timestamp() -> str:
    """Return the current readable timestamp."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
