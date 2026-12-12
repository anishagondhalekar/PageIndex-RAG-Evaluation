"""Document upload, ingestion, indexing status, and inspection endpoints."""

from pathlib import Path
import shutil

from fastapi import APIRouter, BackgroundTasks, Body, Depends, File, UploadFile, status

from app.api.dependencies import (
    get_app_settings,
    get_document_repo,
    get_index_repo,
    get_indexing_service,
)
from app.core.config import Settings
from app.db.repositories import DocumentRepository, IndexRecordRepository
from app.pdf.validator import validate_and_store_pdf
from app.schemas.models import (
    DocumentRecord,
    DocumentResponse,
    IndexRecord,
    IndexTriggerRequest,
    PageContent,
)
from app.services.indexing import ALL_ARCHITECTURES, IndexingService

router = APIRouter(prefix="/api/documents", tags=["documents"])


def _to_public_response(record: DocumentRecord) -> DocumentResponse:
    """Strip internal filesystem paths before returning document metadata."""
    return DocumentResponse(
        id=record.id,
        original_filename=record.original_filename,
        sha256=record.sha256,
        file_size_bytes=record.file_size_bytes,
        page_count=record.page_count,
        status=record.status,
        error_message=record.error_message,
        created_at=record.created_at,
    )


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    repo: DocumentRepository = Depends(get_document_repo),
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> DocumentResponse:
    """Validate, store, clean, and extract 1-based page text for an uploaded PDF."""
    payload = await file.read()
    stored = validate_and_store_pdf(
        filename=file.filename,
        payload=payload,
        upload_dir=settings.upload_dir,
        max_size_bytes=settings.max_upload_size_bytes,
        max_pages=settings.max_upload_pages,
    )
    record = repo.create_document(
        document_id=stored.document_id,
        original_filename=stored.original_filename,
        stored_filename=stored.stored_filename,
        storage_path=str(stored.storage_path),
        sha256=stored.sha256,
        file_size_bytes=stored.file_size_bytes,
        page_count=stored.extracted.page_count,
        pages=stored.extracted.pages,
    )
    indexing_service.queue_indexes(record.id, ALL_ARCHITECTURES)
    return _to_public_response(record)


@router.get("", response_model=list[DocumentResponse])
def list_documents(
    repo: DocumentRepository = Depends(get_document_repo),
) -> list[DocumentResponse]:
    """List uploaded documents newest first."""
    return [_to_public_response(doc) for doc in repo.list_documents()]


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(
    document_id: str,
    repo: DocumentRepository = Depends(get_document_repo),
) -> DocumentResponse:
    """Return metadata for a single document."""
    return _to_public_response(repo.get_document(document_id))


@router.get("/{document_id}/pages", response_model=list[PageContent])
def get_document_pages(
    document_id: str,
    repo: DocumentRepository = Depends(get_document_repo),
) -> list[PageContent]:
    """Return 1-based extracted page text for a document."""
    return repo.get_pages(document_id)


@router.get("/{document_id}/indexes", response_model=list[IndexRecord])
def get_document_indexes(
    document_id: str,
    repo: DocumentRepository = Depends(get_document_repo),
    index_repo: IndexRecordRepository = Depends(get_index_repo),
) -> list[IndexRecord]:
    """Return independent indexing statuses for Vector, Hierarchical, and PageIndex."""
    repo.get_document(document_id)
    return index_repo.list_for_document(document_id)


@router.post("/{document_id}/index", response_model=list[IndexRecord])
def trigger_document_indexing(
    document_id: str,
    background_tasks: BackgroundTasks,
    payload: IndexTriggerRequest = Body(default_factory=IndexTriggerRequest),
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> list[IndexRecord]:
    """Queue and run independent indexing jobs for each selected architecture."""
    targets = tuple(payload.architectures or ALL_ARCHITECTURES)
    queued = indexing_service.queue_indexes(document_id, targets)
    if payload.background:
        for arch in targets:
            background_tasks.add_task(
                indexing_service.run_single_architecture,
                document_id,
                arch,
            )
        return queued
    return indexing_service.run_indexing_jobs(document_id, targets)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: str,
    settings: Settings = Depends(get_app_settings),
    repo: DocumentRepository = Depends(get_document_repo),
) -> None:
    """Delete a document record, its stored PDF file, and its index directory."""
    deleted = repo.delete_document(document_id)
    pdf_path = Path(deleted.storage_path)
    if pdf_path.exists() and pdf_path.is_file():
        pdf_path.unlink()
    doc_index_dir = Path(settings.index_dir) / document_id
    if doc_index_dir.exists() and doc_index_dir.is_dir():
        shutil.rmtree(doc_index_dir, ignore_errors=True)
