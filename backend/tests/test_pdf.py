"""Unit tests for PDF security validation and 1-based page text extraction."""

from pathlib import Path
from typing import Callable

import pymupdf
import pytest

from app.core.exceptions import FileTooLargeError, InvalidPDFError
from app.pdf.cleaner import clean_extracted_pages, dehyphenate_text, normalize_whitespace
from app.pdf.extractor import extract_pages_from_file
from app.pdf.validator import sanitize_filename, validate_and_store_pdf, validate_pdf_bytes


def test_extract_preserves_one_based_page_mapping(
    make_pdf_bytes: Callable[[list[str]], bytes],
    tmp_path: Path,
) -> None:
    """Verify PyMuPDF extraction maps each page accurately to 1-based page numbers."""
    pdf_bytes = make_pdf_bytes([
        "Alpha section on first page",
        "Beta section on second page",
        "Gamma section on third page",
    ])
    stored = validate_and_store_pdf(
        filename="sample.pdf",
        payload=pdf_bytes,
        upload_dir=tmp_path / "uploads",
        max_size_bytes=5 * 1024 * 1024,
        max_pages=20,
    )

    assert stored.storage_path.exists()
    assert stored.storage_path.name == f"{stored.document_id}.pdf"
    assert stored.extracted.page_count == 3
    assert [p.page_number for p in stored.extracted.pages] == [1, 2, 3]
    assert "Alpha section" in stored.extracted.pages[0].text
    assert "Beta section" in stored.extracted.pages[1].text
    assert "Gamma section" in stored.extracted.pages[2].text

    reextracted = extract_pages_from_file(stored.storage_path)
    assert reextracted.page_count == 3
    assert "Beta section" in reextracted.pages[1].text


def test_filename_sanitization_blocks_traversal_and_non_pdf() -> None:
    """Reject non-.pdf extensions, empty names, and null bytes; strip directories."""
    assert sanitize_filename("../../evil/paper.pdf") == "paper.pdf"
    assert sanitize_filename(r"C:\fakepath\report.PDF") == "report.PDF"

    with pytest.raises(InvalidPDFError):
        sanitize_filename("notes.txt")
    with pytest.raises(InvalidPDFError):
        sanitize_filename("bad\x00.pdf")
    with pytest.raises(InvalidPDFError):
        sanitize_filename("")


def test_rejects_empty_wrong_magic_and_corrupted_pdfs() -> None:
    """Reject empty payloads, bad magic bytes, and corrupted PDF structures."""
    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"", max_size_bytes=1024 * 1024, max_pages=10)

    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(b"NOT_A_PDF_HEADER", max_size_bytes=1024 * 1024, max_pages=10)

    with pytest.raises(InvalidPDFError):
        validate_pdf_bytes(
            b"%PDF-1.4\n%%corrupted-garbage-payload",
            max_size_bytes=1024 * 1024,
            max_pages=10,
        )


def test_rejects_encrypted_pdf(make_pdf_bytes: Callable[[list[str]], bytes]) -> None:
    """Reject password-protected PDFs cleanly."""
    plain = make_pdf_bytes(["Secret page"])
    doc = pymupdf.open(stream=plain, filetype="pdf")
    encrypted_bytes = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner123",
        user_pw="user123",
    )
    doc.close()

    with pytest.raises(InvalidPDFError, match="Encrypted"):
        validate_pdf_bytes(encrypted_bytes, max_size_bytes=1024 * 1024, max_pages=10)


def test_rejects_oversized_and_too_many_pages(
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """Reject PDFs exceeding byte size or page count limits."""
    pdf_bytes = make_pdf_bytes(["Page 1", "Page 2", "Page 3"])

    with pytest.raises(FileTooLargeError):
        validate_pdf_bytes(pdf_bytes, max_size_bytes=50, max_pages=10)

    with pytest.raises(FileTooLargeError):
        validate_pdf_bytes(pdf_bytes, max_size_bytes=1024 * 1024, max_pages=2)


def test_cleaner_normalizes_whitespace_dehyphenates_and_strips_headers_footers() -> None:
    """Verify repeated headers/footers, hyphenation breaks, and extra whitespace are cleaned."""
    raw_pages = [
        "Journal Header 2026\nFirst page   intro\nrepre-\nsentation learning.\n\n\n\n1",
        "Journal Header 2026\nSecond page   methods\ntransfor-\nmation block.\n2",
        "Journal Header 2026\nThird page   results\nmulti-head attention.\n3",
        "Journal Header 2026\nFourth page   conclusion\nconclu-\nsion text.\n4",
    ]
    cleaned = clean_extracted_pages(raw_pages)
    assert len(cleaned) == 4
    for idx, page in enumerate(cleaned, start=1):
        assert "Journal Header 2026" not in page
        assert not page.endswith(f"\n{idx}")

    assert "representation learning." in cleaned[0]
    assert "transformation block." in cleaned[1]
    assert "multi-head attention." in cleaned[2]
    assert "conclusion text." in cleaned[3]
    assert "   " not in cleaned[0]
    assert "\n\n\n" not in cleaned[0]


def test_dehyphenate_and_normalize_whitespace_helpers() -> None:
    """Verify dehyphenate_text and normalize_whitespace handle line artifacts cleanly."""
    assert dehyphenate_text("atten-\ntion is all you need") == "attention is all you need"
    assert normalize_whitespace("hello\u00a0  world\r\n\r\n\r\nnext") == "hello world\n\nnext"
