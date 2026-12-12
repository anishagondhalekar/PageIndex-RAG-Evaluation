"""Shared pytest fixtures for Phase 1 backend foundation tests."""

from pathlib import Path
from typing import Callable, Iterator

from fastapi.testclient import TestClient
import pymupdf
import pytest

from app.core.config import Settings, reset_settings_cache
from app.db.database import Database
from app.main import create_app


@pytest.fixture()
def temp_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings backed by a temporary directory."""
    reset_settings_cache()
    return Settings(
        app_env="test",
        database_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        index_dir=tmp_path / "indexes",
        max_upload_size_mb=1,
        max_upload_pages=10,
        groq_api_key="gsk_test_secret_1234567890",
        pageindex_api_key="pi_test_secret_1234567890",
        langsmith_api_key="lsv2_test_secret_1234567890",
    )


@pytest.fixture()
def db(temp_settings: Settings) -> Database:
    """Initialize an isolated SQLite database for testing."""
    database = Database(temp_settings.database_path)
    database.initialize()
    return database


@pytest.fixture()
def make_pdf_bytes() -> Callable[[list[str]], bytes]:
    """Return a factory creating real in-memory multi-page PDF bytes via PyMuPDF."""

    def _build(page_texts: list[str]) -> bytes:
        doc = pymupdf.open()
        try:
            for text in page_texts:
                page = doc.new_page()
                page.insert_text((72, 72), text)
            return doc.tobytes()
        finally:
            doc.close()

    return _build


@pytest.fixture()
def client(temp_settings: Settings) -> Iterator[TestClient]:
    """Provide a FastAPI TestClient running full startup/shutdown lifespan."""
    app = create_app(temp_settings)
    with TestClient(app) as test_client:
        yield test_client
