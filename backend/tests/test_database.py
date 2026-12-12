"""Unit tests for SQLite schema initialization and parameterized repositories."""

import sqlite3

import pytest

from app.core.exceptions import DatabaseError, NotFoundError
from app.db.database import Database
from app.db.repositories import (
    DocumentRepository,
    EvalRepository,
    IndexRecordRepository,
    QueryRepository,
)
from app.schemas.models import PageContent


def test_all_expected_tables_created(db: Database) -> None:
    """Verify all required tables are created in SQLite."""
    expected_tables = {
        "documents",
        "document_pages",
        "index_records",
        "queries",
        "answers",
        "context_items",
        "eval_runs",
        "eval_scores",
    }
    with db.connection() as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    existing = {row["name"] for row in rows}
    assert expected_tables.issubset(existing)


def test_document_and_pages_crud_preserves_one_based_pages(db: Database) -> None:
    """Verify document and 1-based page persistence and retrieval."""
    repo = DocumentRepository(db)
    pages = [
        PageContent(page_number=1, text="Page one text", char_count=13),
        PageContent(page_number=2, text="Page two text", char_count=13),
    ]
    created = repo.create_document(
        document_id="doc-1",
        original_filename="paper.pdf",
        stored_filename="doc-1.pdf",
        storage_path="/tmp/doc-1.pdf",
        sha256="abc123",
        file_size_bytes=2048,
        page_count=2,
        pages=pages,
    )
    assert created.id == "doc-1"
    assert created.page_count == 2

    fetched_pages = repo.get_pages("doc-1")
    assert [p.page_number for p in fetched_pages] == [1, 2]
    assert fetched_pages[0].text == "Page one text"

    with pytest.raises(NotFoundError):
        repo.get_document("missing-doc")


def test_zero_based_page_rejected_by_db_constraint(db: Database) -> None:
    """Verify SQLite CHECK constraint rejects page_number < 1."""
    repo = DocumentRepository(db)
    with pytest.raises(DatabaseError):
        repo.create_document(
            document_id="doc-bad",
            original_filename="bad.pdf",
            stored_filename="doc-bad.pdf",
            storage_path="/tmp/doc-bad.pdf",
            sha256="abc",
            file_size_bytes=100,
            page_count=1,
            pages=[PageContent.model_construct(page_number=0, text="bad", char_count=3)],
        )


def test_index_query_answer_context_and_eval_repositories(db: Database) -> None:
    """Verify full relational flow across IndexRecords, Queries, Answers, ContextItems, EvalRuns, EvalScores."""
    doc_repo = DocumentRepository(db)
    doc_repo.create_document(
        document_id="doc-rel",
        original_filename="attention.pdf",
        stored_filename="doc-rel.pdf",
        storage_path="/tmp/doc-rel.pdf",
        sha256="deadbeef",
        file_size_bytes=4096,
        page_count=1,
        pages=[PageContent(page_number=1, text="Attention is all you need.", char_count=26)],
    )

    idx_repo = IndexRecordRepository(db)
    idx = idx_repo.upsert_index(
        document_id="doc-rel",
        architecture="vector",
        status="completed",
        metadata={"chunks": 12},
        build_time_ms=42.5,
    )
    assert idx.status == "completed"
    assert len(idx_repo.list_for_document("doc-rel")) == 1

    q_repo = QueryRepository(db)
    query = q_repo.create_query(
        document_id="doc-rel",
        query_text="What is scaled dot-product attention?",
        mode="compare",
    )
    answer = q_repo.create_answer(
        query_id=query.id,
        architecture="vector",
        status="success",
        answer_text="It scales by 1/sqrt(d_k) [p. 4].",
        cited_pages=[4],
        retrieval_time_ms=10.2,
        generation_time_ms=120.5,
        total_time_ms=130.7,
        prompt_tokens=200,
        completion_tokens=40,
        total_tokens=240,
        context_tokens=150,
        model_name="openai/gpt-oss-20b",
        context_items=[
            {
                "rank": 1,
                "page_start": 4,
                "page_end": 4,
                "title": "Section 3.2.1",
                "score": 0.91,
                "text": "Scaled Dot-Product Attention...",
                "token_count": 150,
            }
        ],
    )
    assert answer.cited_pages == [4]
    items = q_repo.get_context_items(answer.id)
    assert len(items) == 1
    assert items[0].page_start == 4

    eval_repo = EvalRepository(db)
    eval_run = eval_repo.create_eval_run(
        document_id="doc-rel",
        dataset_name="attention-30q",
        architectures=["vector", "hierarchical", "pageindex"],
        judge_model="openai/gpt-oss-120b",
        generation_model="openai/gpt-oss-20b",
        question_count=30,
    )
    score = eval_repo.create_eval_score(
        eval_run_id=eval_run.id,
        question_id="q01",
        question_text="What is the scaling factor?",
        reference_answer="1/sqrt(d_k)",
        expected_pages=[4],
        architecture="vector",
        answer_id=answer.id,
        status="success",
        correctness_score=1.0,
        faithfulness_score=1.0,
        citation_precision=1.0,
        citation_recall=1.0,
        context_relevance=0.95,
        latency_ms=130.7,
        total_tokens=240,
    )
    assert score.correctness_score == 1.0
    assert len(eval_repo.list_scores(eval_run.id)) == 1


def test_legacy_index_records_constraint_migrates_cleanly(tmp_path) -> None:
    """Verify Database.initialize migrates legacy index_records statuses cleanly."""
    legacy_db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db_path))
    conn.executescript(
        """
        CREATE TABLE documents (
            id TEXT PRIMARY KEY, original_filename TEXT NOT NULL, stored_filename TEXT NOT NULL UNIQUE,
            storage_path TEXT NOT NULL, sha256 TEXT NOT NULL, file_size_bytes INTEGER NOT NULL,
            page_count INTEGER NOT NULL, status TEXT NOT NULL, error_message TEXT, created_at TEXT NOT NULL
        );
        CREATE TABLE index_records (
            id TEXT PRIMARY KEY, document_id TEXT NOT NULL, architecture TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'building', 'ready', 'failed')),
            artifact_path TEXT, external_doc_id TEXT, metadata_json TEXT NOT NULL DEFAULT '{}',
            build_time_ms REAL, error_message TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            UNIQUE (document_id, architecture)
        );
        INSERT INTO documents VALUES ('d1','a.pdf','d1.pdf','/tmp/d1.pdf','h',10,1,'uploaded',NULL,'2026-01-01');
        INSERT INTO index_records VALUES ('i1','d1','vector','ready',NULL,NULL,'{}',1.0,NULL,'2026-01-01','2026-01-01');
        """
    )
    conn.commit()
    conn.close()

    migrated = Database(legacy_db_path)
    migrated.initialize()
    idx_repo = IndexRecordRepository(migrated)
    assert idx_repo.get_index("d1", "vector").status == "completed"
    queued = idx_repo.upsert_index(document_id="d1", architecture="hierarchical", status="queued")
    assert queued.status == "queued"
