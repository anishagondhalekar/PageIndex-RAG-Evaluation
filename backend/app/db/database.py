"""SQLite connection management and schema initialization."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from app.core.exceptions import DatabaseError
from app.db.schema import SCHEMA_SQL


class Database:
    """Thread-safe per-call SQLite database helper."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def initialize(self) -> None:
        """Create database parent directories, initialize tables, and migrate legacy constraints."""
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self.connection() as conn:
                conn.executescript(SCHEMA_SQL)
                self._migrate_index_records_status(conn)
                self._migrate_eval_columns(conn)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Failed to initialize database: {exc}") from exc

    @staticmethod
    def _migrate_eval_columns(conn: sqlite3.Connection) -> None:
        """Add extended evaluation columns safely when upgrading an existing SQLite DB."""
        migrations: dict[str, list[tuple[str, str]]] = {
            "eval_runs": [
                ("repetitions", "INTEGER NOT NULL DEFAULT 1"),
                ("experiment_group_id", "TEXT"),
                ("langsmith_dataset_id", "TEXT"),
            ],
            "eval_scores": [
                ("category", "TEXT"),
                ("repetition", "INTEGER NOT NULL DEFAULT 1"),
                ("relevance_score", "REAL"),
                ("page_f1", "REAL"),
                ("citation_accuracy", "REAL"),
                ("retrieval_latency_ms", "REAL"),
                ("prompt_tokens", "INTEGER"),
                ("completion_tokens", "INTEGER"),
                ("indexing_time_ms", "REAL"),
                ("storage_bytes", "INTEGER"),
                ("langsmith_experiment_name", "TEXT"),
            ],
        }
        for table, cols in migrations.items():
            existing = {
                str(r["name"])
                for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in cols:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    @staticmethod
    def _migrate_index_records_status(conn: sqlite3.Connection) -> None:
        """Migrate legacy index_records CHECK constraint ('pending'/'building'/'ready') if present."""
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'index_records'"
        ).fetchone()
        if not row or not row["sql"]:
            return
        ddl = str(row["sql"])
        if "'queued'" in ddl:
            return

        conn.execute("PRAGMA foreign_keys = OFF;")
        try:
            conn.executescript(
                """
                CREATE TABLE index_records_new (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    architecture TEXT NOT NULL CHECK (architecture IN ('vector', 'hierarchical', 'pageindex')),
                    status TEXT NOT NULL CHECK (status IN ('queued', 'processing', 'completed', 'failed')),
                    artifact_path TEXT,
                    external_doc_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    build_time_ms REAL,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (document_id, architecture)
                );
                INSERT INTO index_records_new
                SELECT
                    id, document_id, architecture,
                    CASE status
                        WHEN 'pending' THEN 'queued'
                        WHEN 'building' THEN 'processing'
                        WHEN 'ready' THEN 'completed'
                        ELSE status
                    END,
                    artifact_path, external_doc_id, metadata_json,
                    build_time_ms, error_message, created_at, updated_at
                FROM index_records;
                DROP TABLE index_records;
                ALTER TABLE index_records_new RENAME TO index_records;
                CREATE INDEX IF NOT EXISTS idx_index_records_doc ON index_records(document_id);
                """
            )
        finally:
            conn.execute("PRAGMA foreign_keys = ON;")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Yield an open SQLite connection with foreign keys enabled and automatic commit/rollback."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"SQLite operation failed: {exc}") from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
