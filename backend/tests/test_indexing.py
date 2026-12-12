"""Unit and API tests for independent per-architecture document indexing."""

from pathlib import Path
from typing import Callable

from fastapi.testclient import TestClient

from app.db.database import Database
from app.db.repositories import DocumentRepository, IndexRecordRepository
from app.schemas.models import PageContent
from app.services.indexing import IndexBuildResult, IndexingService


def test_independent_indexing_isolates_architecture_failures(db: Database) -> None:
    """Verify one failing architecture does not prevent others from completing."""
    doc_repo = DocumentRepository(db)
    doc_repo.create_document(
        document_id="doc-iso",
        original_filename="paper.pdf",
        stored_filename="doc-iso.pdf",
        storage_path="/tmp/doc-iso.pdf",
        sha256="hash123",
        file_size_bytes=1024,
        page_count=2,
        pages=[
            PageContent(page_number=1, text="Page 1 content", char_count=14),
            PageContent(page_number=2, text="Page 2 content", char_count=14),
        ],
    )

    def ok_vector(doc, pages):
        return IndexBuildResult(artifact_path="vec.faiss", metadata={"chunks": len(pages)})

    def failing_hierarchical(doc, pages):
        raise RuntimeError("Simulated hierarchical summarization failure")

    def ok_pageindex(doc, pages):
        return IndexBuildResult(external_doc_id="pi-doc-99", metadata={"nodes": 3})

    service = IndexingService(
        db,
        builders={
            "vector": ok_vector,
            "hierarchical": failing_hierarchical,
            "pageindex": ok_pageindex,
        },
    )

    queued = service.queue_indexes("doc-iso")
    assert [r.status for r in queued] == ["queued", "queued", "queued"]

    results = service.run_indexing_jobs("doc-iso")
    by_arch = {r.architecture: r for r in results}

    assert by_arch["vector"].status == "completed"
    assert by_arch["vector"].artifact_path == "vec.faiss"
    assert by_arch["vector"].metadata["chunks"] == 2

    assert by_arch["hierarchical"].status == "failed"
    assert "Simulated hierarchical summarization failure" in (by_arch["hierarchical"].error_message or "")

    assert by_arch["pageindex"].status == "completed"
    assert by_arch["pageindex"].external_doc_id == "pi-doc-99"

    # Document becomes indexed because at least one architecture succeeded
    assert doc_repo.get_document("doc-iso").status == "indexed"


def test_index_endpoints_and_delete_document(
    client: TestClient,
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """Verify upload queues indexes, /index updates statuses, and DELETE removes file & DB rows."""
    pdf_bytes = make_pdf_bytes(["First page", "Second page"])
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_resp.status_code == 201
    doc_id = upload_resp.json()["id"]

    # Initial upload queues all 3 architectures
    idx_resp = client.get(f"/api/documents/{doc_id}/indexes")
    assert idx_resp.status_code == 200
    assert {r["architecture"]: r["status"] for r in idx_resp.json()} == {
        "vector": "queued",
        "hierarchical": "queued",
        "pageindex": "queued",
    }

    # Register a working builder for vector only on app's indexing_service; others stay unregistered
    app_service: IndexingService = client.app.state.indexing_service
    app_service.register_builder(
        "vector",
        lambda doc, pages: IndexBuildResult(artifact_path="vec.faiss", metadata={"pages": len(pages)}),
    )

    run_resp = client.post(
        f"/api/documents/{doc_id}/index",
        json={"background": False},
    )
    assert run_resp.status_code == 200
    statuses = {r["architecture"]: r["status"] for r in run_resp.json()}
    assert statuses["vector"] == "completed"
    assert statuses["hierarchical"] == "failed"
    assert statuses["pageindex"] == "failed"

    # Delete removes DB record and stored PDF on disk
    stored_path = Path(client.app.state.settings.upload_dir) / f"{doc_id}.pdf"
    assert stored_path.exists()
    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 204
    assert not stored_path.exists()
    assert client.get(f"/api/documents/{doc_id}").status_code == 404
    assert IndexRecordRepository(client.app.state.db).list_for_document(doc_id) == []
