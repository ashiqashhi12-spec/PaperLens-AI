
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path("data/paperlens.db")


def initialize_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    pdf_path TEXT NOT NULL,
                    pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    collection TEXT NOT NULL,
                    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)


def save_document(
    document_id: str,
    filename: str,
    pdf_path: str,
    pages: int,
    chunks: int,
    collection: str,
):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute("""
                INSERT INTO documents (
                    document_id,
                    filename,
                    pdf_path,
                    pages,
                    chunks,
                    collection
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                document_id,
                filename,
                pdf_path,
                pages,
                chunks,
                collection,
            ))


def get_all_documents():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT *
                FROM documents
                ORDER BY uploaded_at DESC
            """).fetchall()

            return [dict(row) for row in rows]


def get_document(document_id: str):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.row_factory = sqlite3.Row

            row = conn.execute("""
                SELECT *
                FROM documents
                WHERE document_id = ?
            """, (document_id,)).fetchone()

            return dict(row) if row else None
