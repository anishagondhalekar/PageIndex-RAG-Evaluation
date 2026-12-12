"""Parameterized SQLite repositories for all application tables."""

from datetime import datetime, timezone
import json
import sqlite3
from typing import Any
import uuid

from app.core.exceptions import NotFoundError
from app.db.database import Database
from app.schemas.models import (
    AnswerRecord,
    ArchitectureName,
    ContextItemRecord,
    DocumentRecord,
    EvalRunRecord,
    EvalScoreRecord,
    IndexRecord,
    PageContent,
    QueryMode,
    QueryRecord,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_uuid() -> str:
    """Generate a random UUID4 string."""
    return str(uuid.uuid4())


class DocumentRepository:
    """CRUD operations for uploaded documents and 1-based page texts."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def create_document(
        self,
        *,
        document_id: str,
        original_filename: str,
        stored_filename: str,
        storage_path: str,
        sha256: str,
        file_size_bytes: int,
        page_count: int,
        pages: list[PageContent],
        status: str = "uploaded",
    ) -> DocumentRecord:
        """Persist a document record and its 1-based page texts in one transaction."""
        now = utc_now_iso()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, original_filename, stored_filename, storage_path,
                    sha256, file_size_bytes, page_count, status, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    document_id,
                    original_filename,
                    stored_filename,
                    storage_path,
                    sha256,
                    file_size_bytes,
                    page_count,
                    status,
                    now,
                ),
            )
            conn.executemany(
                """
                INSERT INTO document_pages (document_id, page_number, text, char_count)
                VALUES (?, ?, ?, ?)
                """,
                [(document_id, p.page_number, p.text, p.char_count) for p in pages],
            )
        return self.get_document(document_id)

    def get_document(self, document_id: str) -> DocumentRecord:
        """Fetch a document by ID or raise NotFoundError."""
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
        if row is None:
            raise NotFoundError(f"Document '{document_id}' not found")
        return self._row_to_document(row)

    def list_documents(self, limit: int = 100, offset: int = 0) -> list[DocumentRecord]:
        """List uploaded documents ordered newest first."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def get_pages(self, document_id: str) -> list[PageContent]:
        """Return 1-based extracted page texts ordered by page_number ascending."""
        # Verify document exists first
        self.get_document(document_id)
        with self._db.connection() as conn:
            rows = conn.execute(
                """
                SELECT page_number, text, char_count
                FROM document_pages
                WHERE document_id = ?
                ORDER BY page_number ASC
                """,
                (document_id,),
            ).fetchall()
        return [
            PageContent(
                page_number=int(r["page_number"]),
                text=str(r["text"]),
                char_count=int(r["char_count"]),
            )
            for r in rows
        ]

    def update_status(
        self,
        document_id: str,
        status: str,
        error_message: str | None = None,
    ) -> DocumentRecord:
        """Update document processing status."""
        with self._db.connection() as conn:
            cursor = conn.execute(
                "UPDATE documents SET status = ?, error_message = ? WHERE id = ?",
                (status, error_message, document_id),
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Document '{document_id}' not found")
        return self.get_document(document_id)

    def delete_document(self, document_id: str) -> DocumentRecord:
        """Delete a document (cascading to pages, indexes, queries, evals) and return its record."""
        record = self.get_document(document_id)
        with self._db.connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return record

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            original_filename=row["original_filename"],
            stored_filename=row["stored_filename"],
            storage_path=row["storage_path"],
            sha256=row["sha256"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            status=row["status"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )


class IndexRecordRepository:
    """CRUD operations for index_records."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def upsert_index(
        self,
        *,
        document_id: str,
        architecture: ArchitectureName,
        status: str,
        artifact_path: str | None = None,
        external_doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        build_time_ms: float | None = None,
        error_message: str | None = None,
    ) -> IndexRecord:
        """Insert or update an index record for (document_id, architecture)."""
        now = utc_now_iso()
        record_id = new_uuid()
        metadata_json = json.dumps(metadata or {})
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO index_records (
                    id, document_id, architecture, status, artifact_path,
                    external_doc_id, metadata_json, build_time_ms, error_message,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id, architecture) DO UPDATE SET
                    status = excluded.status,
                    artifact_path = excluded.artifact_path,
                    external_doc_id = excluded.external_doc_id,
                    metadata_json = excluded.metadata_json,
                    build_time_ms = excluded.build_time_ms,
                    error_message = excluded.error_message,
                    updated_at = excluded.updated_at
                """,
                (
                    record_id,
                    document_id,
                    architecture,
                    status,
                    artifact_path,
                    external_doc_id,
                    metadata_json,
                    build_time_ms,
                    error_message,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM index_records WHERE document_id = ? AND architecture = ?",
                (document_id, architecture),
            ).fetchone()
        assert row is not None
        return self._row_to_index(row)

    def list_for_document(self, document_id: str) -> list[IndexRecord]:
        """List all index records for a document."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM index_records WHERE document_id = ? ORDER BY architecture ASC",
                (document_id,),
            ).fetchall()
        return [self._row_to_index(r) for r in rows]

    def get_index(self, document_id: str, architecture: ArchitectureName) -> IndexRecord | None:
        """Return the index record for a document and architecture, or None."""
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM index_records WHERE document_id = ? AND architecture = ?",
                (document_id, architecture),
            ).fetchone()
        return self._row_to_index(row) if row is not None else None

    @staticmethod
    def _row_to_index(row: sqlite3.Row) -> IndexRecord:
        return IndexRecord(
            id=row["id"],
            document_id=row["document_id"],
            architecture=row["architecture"],
            status=row["status"],
            artifact_path=row["artifact_path"],
            external_doc_id=row["external_doc_id"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            build_time_ms=row["build_time_ms"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class QueryRepository:
    """CRUD operations for queries, answers, and context_items."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def create_query(
        self,
        *,
        document_id: str,
        query_text: str,
        mode: QueryMode,
        query_id: str | None = None,
    ) -> QueryRecord:
        """Persist a new query record."""
        qid = query_id or new_uuid()
        now = utc_now_iso()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO queries (id, document_id, query_text, mode, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (qid, document_id, query_text, mode, now),
            )
            row = conn.execute("SELECT * FROM queries WHERE id = ?", (qid,)).fetchone()
        assert row is not None
        return QueryRecord(
            id=row["id"],
            document_id=row["document_id"],
            query_text=row["query_text"],
            mode=row["mode"],
            created_at=row["created_at"],
        )

    def create_answer(
        self,
        *,
        query_id: str,
        architecture: ArchitectureName,
        status: str,
        answer_text: str | None = None,
        cited_pages: list[int] | None = None,
        retrieval_time_ms: float | None = None,
        generation_time_ms: float | None = None,
        total_time_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        context_tokens: int | None = None,
        model_name: str | None = None,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
        context_items: list[dict[str, Any]] | None = None,
        answer_id: str | None = None,
    ) -> AnswerRecord:
        """Persist an answer and its associated retrieved context items."""
        aid = answer_id or new_uuid()
        now = utc_now_iso()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO answers (
                    id, query_id, architecture, status, answer_text, cited_pages_json,
                    retrieval_time_ms, generation_time_ms, total_time_ms,
                    prompt_tokens, completion_tokens, total_tokens, context_tokens,
                    model_name, error_message, metadata_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    query_id,
                    architecture,
                    status,
                    answer_text,
                    json.dumps(cited_pages or []),
                    retrieval_time_ms,
                    generation_time_ms,
                    total_time_ms,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    context_tokens,
                    model_name,
                    error_message,
                    json.dumps(metadata or {}),
                    now,
                ),
            )
            if context_items:
                conn.executemany(
                    """
                    INSERT INTO context_items (
                        id, answer_id, rank, page_start, page_end,
                        title, node_id, score, text, token_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            item.get("id") or new_uuid(),
                            aid,
                            item["rank"],
                            item["page_start"],
                            item["page_end"],
                            item.get("title"),
                            item.get("node_id"),
                            item.get("score"),
                            item["text"],
                            item["token_count"],
                        )
                        for item in context_items
                    ],
                )
            row = conn.execute("SELECT * FROM answers WHERE id = ?", (aid,)).fetchone()
        assert row is not None
        return self._row_to_answer(row)

    def get_context_items(self, answer_id: str) -> list[ContextItemRecord]:
        """Fetch ordered context items for an answer."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM context_items WHERE answer_id = ? ORDER BY rank ASC",
                (answer_id,),
            ).fetchall()
        return [
            ContextItemRecord(
                id=r["id"],
                answer_id=r["answer_id"],
                rank=r["rank"],
                page_start=r["page_start"],
                page_end=r["page_end"],
                title=r["title"],
                node_id=r["node_id"],
                score=r["score"],
                text=r["text"],
                token_count=r["token_count"],
            )
            for r in rows
        ]

    def list_answers_for_query(self, query_id: str) -> list[AnswerRecord]:
        """List all answers linked to a query."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM answers WHERE query_id = ? ORDER BY created_at ASC",
                (query_id,),
            ).fetchall()
        return [self._row_to_answer(r) for r in rows]

    def get_query(self, query_id: str) -> QueryRecord:
        """Fetch a query by ID or raise NotFoundError."""
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM queries WHERE id = ?", (query_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"Query '{query_id}' not found")
        return QueryRecord(
            id=row["id"],
            document_id=row["document_id"],
            query_text=row["query_text"],
            mode=row["mode"],
            created_at=row["created_at"],
        )

    def list_queries(
        self,
        *,
        document_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[QueryRecord]:
        """List persisted queries newest first, optionally filtered by document_id."""
        with self._db.connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM queries WHERE document_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (document_id, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM queries ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
        return [
            QueryRecord(
                id=r["id"],
                document_id=r["document_id"],
                query_text=r["query_text"],
                mode=r["mode"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_answer(row: sqlite3.Row) -> AnswerRecord:
        return AnswerRecord(
            id=row["id"],
            query_id=row["query_id"],
            architecture=row["architecture"],
            status=row["status"],
            answer_text=row["answer_text"],
            cited_pages=json.loads(row["cited_pages_json"] or "[]"),
            retrieval_time_ms=row["retrieval_time_ms"],
            generation_time_ms=row["generation_time_ms"],
            total_time_ms=row["total_time_ms"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            context_tokens=row["context_tokens"],
            model_name=row["model_name"],
            error_message=row["error_message"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=row["created_at"],
        )


class EvalRepository:
    """CRUD operations for eval_runs and eval_scores."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def create_eval_run(
        self,
        *,
        document_id: str,
        dataset_name: str,
        architectures: list[ArchitectureName],
        judge_model: str,
        generation_model: str,
        question_count: int = 0,
        repetitions: int = 1,
        experiment_group_id: str | None = None,
        langsmith_dataset_id: str | None = None,
        langsmith_experiment_prefix: str | None = None,
        eval_run_id: str | None = None,
    ) -> EvalRunRecord:
        """Create a new evaluation run."""
        rid = eval_run_id or new_uuid()
        now = utc_now_iso()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    id, document_id, dataset_name, architectures_json,
                    judge_model, generation_model, status, question_count,
                    repetitions, experiment_group_id, langsmith_dataset_id,
                    langsmith_experiment_prefix, summary_json, error_message,
                    started_at, completed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, '{}', NULL, ?, NULL)
                """,
                (
                    rid,
                    document_id,
                    dataset_name,
                    json.dumps(architectures),
                    judge_model,
                    generation_model,
                    question_count,
                    repetitions,
                    experiment_group_id,
                    langsmith_dataset_id,
                    langsmith_experiment_prefix,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (rid,)).fetchone()
        assert row is not None
        return self._row_to_run(row)

    def create_eval_score(
        self,
        *,
        eval_run_id: str,
        question_id: str,
        question_text: str,
        architecture: ArchitectureName,
        status: str,
        category: str | None = None,
        repetition: int = 1,
        reference_answer: str | None = None,
        expected_pages: list[int] | None = None,
        answer_id: str | None = None,
        correctness_score: float | None = None,
        relevance_score: float | None = None,
        faithfulness_score: float | None = None,
        context_relevance: float | None = None,
        citation_precision: float | None = None,
        citation_recall: float | None = None,
        page_f1: float | None = None,
        citation_accuracy: float | None = None,
        retrieval_latency_ms: float | None = None,
        latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
        indexing_time_ms: float | None = None,
        storage_bytes: int | None = None,
        judge_reasoning: str | None = None,
        langsmith_experiment_name: str | None = None,
        langsmith_run_id: str | None = None,
        error_message: str | None = None,
        score_id: str | None = None,
    ) -> EvalScoreRecord:
        """Persist a single question-repetition-architecture evaluation score."""
        sid = score_id or new_uuid()
        now = utc_now_iso()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO eval_scores (
                    id, eval_run_id, question_id, category, repetition,
                    question_text, reference_answer, expected_pages_json,
                    architecture, answer_id, status,
                    correctness_score, relevance_score, faithfulness_score,
                    context_relevance, citation_precision, citation_recall,
                    page_f1, citation_accuracy, retrieval_latency_ms, latency_ms,
                    prompt_tokens, completion_tokens, total_tokens,
                    indexing_time_ms, storage_bytes, judge_reasoning,
                    langsmith_experiment_name, langsmith_run_id, error_message, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    eval_run_id,
                    question_id,
                    category,
                    repetition,
                    question_text,
                    reference_answer,
                    json.dumps(expected_pages or []),
                    architecture,
                    answer_id,
                    status,
                    correctness_score,
                    relevance_score,
                    faithfulness_score,
                    context_relevance,
                    citation_precision,
                    citation_recall,
                    page_f1,
                    citation_accuracy,
                    retrieval_latency_ms,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    indexing_time_ms,
                    storage_bytes,
                    judge_reasoning,
                    langsmith_experiment_name,
                    langsmith_run_id,
                    error_message,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM eval_scores WHERE id = ?", (sid,)).fetchone()
        assert row is not None
        return self._row_to_score(row)

    def list_scores(self, eval_run_id: str) -> list[EvalScoreRecord]:
        """List all evaluation scores belonging to an evaluation run."""
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_scores WHERE eval_run_id = ? ORDER BY created_at ASC",
                (eval_run_id,),
            ).fetchall()
        return [self._row_to_score(r) for r in rows]

    def get_latest_score_for_answer(
        self,
        *,
        answer_id: str,
        document_id: str,
        question_text: str,
        architecture: ArchitectureName,
    ) -> EvalScoreRecord | None:
        """Fetch latest successful eval score linked to an answer or matching document+question."""
        with self._db.connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM eval_scores
                WHERE answer_id = ? AND status = 'success'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (answer_id,),
            ).fetchone()
            if row is None:
                normalized_q = " ".join(question_text.strip().lower().split())
                rows = conn.execute(
                    """
                    SELECT es.*
                    FROM eval_scores es
                    JOIN eval_runs er ON er.id = es.eval_run_id
                    WHERE er.document_id = ?
                      AND es.architecture = ?
                      AND es.status = 'success'
                    ORDER BY es.created_at DESC
                    LIMIT 50
                    """,
                    (document_id, architecture),
                ).fetchall()
                for candidate in rows:
                    cand_q = " ".join(str(candidate["question_text"]).strip().lower().split())
                    if cand_q == normalized_q:
                        row = candidate
                        break
        return self._row_to_score(row) if row is not None else None

    def get_eval_run(self, eval_run_id: str) -> EvalRunRecord:
        """Fetch an evaluation run by ID or raise NotFoundError."""
        with self._db.connection() as conn:
            row = conn.execute("SELECT * FROM eval_runs WHERE id = ?", (eval_run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"EvalRun '{eval_run_id}' not found")
        return self._row_to_run(row)

    def list_eval_runs(self, *, document_id: str | None = None, limit: int = 50) -> list[EvalRunRecord]:
        """List evaluation runs newest first."""
        with self._db.connection() as conn:
            if document_id:
                rows = conn.execute(
                    "SELECT * FROM eval_runs WHERE document_id = ? ORDER BY started_at DESC LIMIT ?",
                    (document_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM eval_runs ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_eval_run(
        self,
        eval_run_id: str,
        *,
        status: str,
        summary: dict[str, Any] | None = None,
        error_message: str | None = None,
        langsmith_dataset_id: str | None = None,
        completed: bool = False,
    ) -> EvalRunRecord:
        """Update status, summary, dataset id, and completion timestamp for an eval run."""
        completed_at = utc_now_iso() if completed else None
        summary_json = json.dumps(summary or {})
        with self._db.connection() as conn:
            cursor = conn.execute(
                """
                UPDATE eval_runs
                SET status = ?, summary_json = ?, error_message = ?,
                    langsmith_dataset_id = COALESCE(?, langsmith_dataset_id),
                    completed_at = COALESCE(?, completed_at)
                WHERE id = ?
                """,
                (
                    status,
                    summary_json,
                    error_message,
                    langsmith_dataset_id,
                    completed_at,
                    eval_run_id,
                ),
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"EvalRun '{eval_run_id}' not found")
        return self.get_eval_run(eval_run_id)

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> EvalRunRecord:
        keys = set(row.keys())
        return EvalRunRecord(
            id=row["id"],
            document_id=row["document_id"],
            dataset_name=row["dataset_name"],
            architectures=json.loads(row["architectures_json"]),
            judge_model=row["judge_model"],
            generation_model=row["generation_model"],
            status=row["status"],
            question_count=row["question_count"],
            repetitions=int(row["repetitions"]) if "repetitions" in keys and row["repetitions"] is not None else 1,
            experiment_group_id=row["experiment_group_id"] if "experiment_group_id" in keys else None,
            langsmith_dataset_id=row["langsmith_dataset_id"] if "langsmith_dataset_id" in keys else None,
            langsmith_experiment_prefix=row["langsmith_experiment_prefix"],
            summary=json.loads(row["summary_json"] or "{}"),
            error_message=row["error_message"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_score(row: sqlite3.Row) -> EvalScoreRecord:
        keys = set(row.keys())
        return EvalScoreRecord(
            id=row["id"],
            eval_run_id=row["eval_run_id"],
            question_id=row["question_id"],
            category=row["category"] if "category" in keys else None,
            repetition=int(row["repetition"]) if "repetition" in keys and row["repetition"] is not None else 1,
            question_text=row["question_text"],
            reference_answer=row["reference_answer"],
            expected_pages=json.loads(row["expected_pages_json"] or "[]"),
            architecture=row["architecture"],
            answer_id=row["answer_id"],
            status=row["status"],
            correctness_score=row["correctness_score"],
            relevance_score=row["relevance_score"] if "relevance_score" in keys else None,
            faithfulness_score=row["faithfulness_score"],
            context_relevance=row["context_relevance"],
            citation_precision=row["citation_precision"],
            citation_recall=row["citation_recall"],
            page_f1=row["page_f1"] if "page_f1" in keys else None,
            citation_accuracy=row["citation_accuracy"] if "citation_accuracy" in keys else None,
            retrieval_latency_ms=row["retrieval_latency_ms"] if "retrieval_latency_ms" in keys else None,
            latency_ms=row["latency_ms"],
            prompt_tokens=row["prompt_tokens"] if "prompt_tokens" in keys else None,
            completion_tokens=row["completion_tokens"] if "completion_tokens" in keys else None,
            total_tokens=row["total_tokens"],
            indexing_time_ms=row["indexing_time_ms"] if "indexing_time_ms" in keys else None,
            storage_bytes=row["storage_bytes"] if "storage_bytes" in keys else None,
            judge_reasoning=row["judge_reasoning"],
            langsmith_experiment_name=row["langsmith_experiment_name"] if "langsmith_experiment_name" in keys else None,
            langsmith_run_id=row["langsmith_run_id"],
            error_message=row["error_message"],
            created_at=row["created_at"],
        )
