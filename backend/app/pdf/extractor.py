"""Page-wise PDF text extraction using PyMuPDF with 1-based page numbering."""

from dataclasses import dataclass
from pathlib import Path
import pymupdf

from app.core.exceptions import InvalidPDFError
from app.pdf.cleaner import clean_extracted_pages
from app.schemas.models import PageContent


@dataclass(frozen=True, slots=True)
class ExtractedDocument:
    """Result of extracting 1-based page-mapped text from a PDF file."""

    page_count: int
    pages: list[PageContent]


def extract_pages_from_bytes(payload: bytes) -> ExtractedDocument:
    """Extract 1-based page-mapped text from validated PDF bytes."""
    try:
        with pymupdf.open(stream=payload, filetype="pdf") as doc:
            return _extract_from_pdf_doc(doc)
    except InvalidPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError(f"Unable to parse PDF content: {exc}") from exc


def extract_pages_from_file(pdf_path: Path) -> ExtractedDocument:
    """Extract 1-based page-mapped text from a PDF file on disk."""
    if not pdf_path.exists() or not pdf_path.is_file():
        raise InvalidPDFError("Stored PDF file does not exist")
    try:
        with pymupdf.open(str(pdf_path)) as doc:
            return _extract_from_pdf_doc(doc)
    except InvalidPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError(f"Unable to read PDF file: {exc}") from exc


def _extract_from_pdf_doc(doc: pymupdf.Document) -> ExtractedDocument:
    """Iterate PyMuPDF pages and construct 1-based PageContent records."""
    if doc.needs_pass:
        raise InvalidPDFError("Encrypted or password-protected PDFs are not supported")

    page_count = len(doc)
    if page_count < 1:
        raise InvalidPDFError("PDF contains zero pages")

    raw_pages = [
        doc.load_page(zero_based_idx).get_text("text") or ""
        for zero_based_idx in range(page_count)
    ]
    cleaned_pages = clean_extracted_pages(raw_pages)

    pages: list[PageContent] = [
        PageContent(
            page_number=zero_based_idx + 1,
            text=cleaned_text,
            char_count=len(cleaned_text),
        )
        for zero_based_idx, cleaned_text in enumerate(cleaned_pages)
    ]

    return ExtractedDocument(page_count=page_count, pages=pages)
