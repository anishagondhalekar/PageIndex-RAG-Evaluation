"""Integration tests for Phase 1 FastAPI startup, health, and document upload routes."""

from typing import Callable

from fastapi.testclient import TestClient


def test_health_endpoints_do_not_expose_secrets(client: TestClient) -> None:
    """Verify /health and /api/health succeed without exposing API keys."""
    for path in ("/health", "/api/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database"] == "ok"
        assert "gsk_test_secret" not in resp.text
        assert "lsv2_test_secret" not in resp.text
        assert "pi_test_secret" not in resp.text


def test_upload_and_read_document_pages(
    client: TestClient,
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """Upload a valid multi-page PDF and verify persisted 1-based pages."""
    pdf_bytes = make_pdf_bytes(["Page One Content", "Page Two Content"])
    resp = client.post(
        "/api/documents/upload",
        files={"file": ("attention.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    doc = resp.json()
    assert doc["original_filename"] == "attention.pdf"
    assert doc["page_count"] == 2
    assert "storage_path" not in doc

    list_resp = client.get("/api/documents")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1

    pages_resp = client.get(f"/api/documents/{doc['id']}/pages")
    assert pages_resp.status_code == 200
    pages = pages_resp.json()
    assert [p["page_number"] for p in pages] == [1, 2]
    assert "Page One Content" in pages[0]["text"]
    assert "Page Two Content" in pages[1]["text"]


def test_upload_rejects_invalid_and_oversized_files(
    client: TestClient,
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """Verify upload endpoint rejects bad extensions, corrupted PDFs, and excess pages."""
    bad_ext = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")},
    )
    assert bad_ext.status_code == 400

    corrupt = client.post(
        "/api/documents/upload",
        files={"file": ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")},
    )
    assert corrupt.status_code == 400

    # temp_settings limits pages to 10
    too_many_pages = make_pdf_bytes([f"Page {i}" for i in range(1, 12)])
    oversized = client.post(
        "/api/documents/upload",
        files={"file": ("long.pdf", too_many_pages, "application/pdf")},
    )
    assert oversized.status_code == 413
