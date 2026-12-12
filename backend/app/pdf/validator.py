"""Secure PDF upload validation and safe disk storage."""

from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import uuid

import pymupdf

from app.core.exceptions import FileTooLargeError, InvalidPDFError
from app.pdf.extractor import ExtractedDocument, extract_pages_from_bytes

logger = logging.getLogger(__name__)

PDF_MAGIC_BYTES = b"%PDF-"


@dataclass(frozen=True, slots=True)
class StoredPDF:
    """Validated and safely stored PDF metadata and extracted 1-based pages."""

    document_id: str
    original_filename: str
    stored_filename: str
    storage_path: Path
    sha256: str
    file_size_bytes: int
    extracted: ExtractedDocument


def sanitize_filename(filename: str | None) -> str:
    """Normalize an uploaded filename to a safe basename without path traversal."""
    if not filename or "\x00" in filename:
        raise InvalidPDFError("Invalid filename")

    # Strip both POSIX and Windows directory components
    normalized = filename.replace("\\", "/").split("/")[-1].strip()
    if not normalized or normalized in {".", ".."}:
        raise InvalidPDFError("Invalid filename")
    if not normalized.lower().endswith(".pdf"):
        raise InvalidPDFError("Only .pdf files are accepted")
    return normalized


def validate_pdf_bytes(
    payload: bytes,
    *,
    max_size_bytes: int,
    max_pages: int,
) -> ExtractedDocument:
    """Validate PDF size, magic bytes, integrity, and page limits, then extract pages."""
    if not payload:
        raise InvalidPDFError("Uploaded file is empty")
    if len(payload) > max_size_bytes:
        raise FileTooLargeError(
            f"PDF exceeds maximum allowed size of {max_size_bytes // (1024 * 1024)} MB"
        )
    if not payload.startswith(PDF_MAGIC_BYTES):
        raise InvalidPDFError("File signature does not match a valid PDF (%PDF-)")

    # Verify structural readability and page count before extracting
    try:
        with pymupdf.open(stream=payload, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InvalidPDFError("Encrypted or password-protected PDFs are not supported")
            page_count = len(doc)
            if page_count < 1:
                raise InvalidPDFError("PDF contains zero pages")
            if page_count > max_pages:
                raise FileTooLargeError(
                    f"PDF has {page_count} pages, exceeding the limit of {max_pages} pages"
                )
    except (InvalidPDFError, FileTooLargeError):
        raise
    except Exception as exc:
        raise InvalidPDFError(f"Corrupted or unreadable PDF: {exc}") from exc

    return extract_pages_from_bytes(payload)


def validate_and_store_pdf(
    *,
    filename: str | None,
    payload: bytes,
    upload_dir: Path,
    max_size_bytes: int,
    max_pages: int,
) -> StoredPDF:
    """Validate an uploaded PDF and write it under a generated UUID filename outside web roots."""
    safe_name = sanitize_filename(filename)
    extracted = validate_pdf_bytes(
        payload,
        max_size_bytes=max_size_bytes,
        max_pages=max_pages,
    )

    document_id = str(uuid.uuid4())
    stored_filename = f"{document_id}.pdf"
    resolved_dir = Path(upload_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    destination = (resolved_dir / stored_filename).resolve()

    if destination.parent != resolved_dir:
        raise InvalidPDFError("Invalid storage destination")

    destination.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    logger.info(
        "Stored validated PDF document_id=%s pages=%d size_bytes=%d",
        document_id,
        extracted.page_count,
        len(payload),
    )

    return StoredPDF(
        document_id=document_id,
        original_filename=safe_name,
        stored_filename=stored_filename,
        storage_path=destination,
        sha256=digest,
        file_size_bytes=len(payload),
        extracted=extracted,
    )
