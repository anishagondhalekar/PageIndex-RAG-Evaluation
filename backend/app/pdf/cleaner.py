"""Normalization and artifact removal for page-extracted PDF text."""

from collections import Counter
import math
import re

_DEHYPHENATE_RE = re.compile(r"([A-Za-z])-\s*\r?\n\s*([a-z])")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_DIGITS_RE = re.compile(r"\d+")


def _normalize_line_signature(line: str) -> str:
    """Normalize a header/footer candidate line so varying page numbers match."""
    collapsed = _MULTI_SPACE_RE.sub(" ", line.strip()).lower()
    return _DIGITS_RE.sub("<NUM>", collapsed)


def remove_repeated_headers_footers(pages: list[str]) -> list[str]:
    """Strip top/bottom lines that repeat across many pages (e.g., running headers, page numbers)."""
    if len(pages) < 3:
        return list(pages)

    threshold = max(3, math.ceil(len(pages) * 0.4))
    page_lines: list[list[str]] = [p.replace("\r\n", "\n").replace("\r", "\n").splitlines() for p in pages]

    first_sigs: list[str | None] = []
    last_sigs: list[str | None] = []
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        first_sigs.append(_normalize_line_signature(non_empty[0]) if non_empty else None)
        last_sigs.append(_normalize_line_signature(non_empty[-1]) if len(non_empty) >= 2 else None)

    first_counts = Counter(s for s in first_sigs if s is not None)
    last_counts = Counter(s for s in last_sigs if s is not None)

    repeated_headers = {sig for sig, cnt in first_counts.items() if cnt >= threshold and len(sig) <= 120}
    repeated_footers = {sig for sig, cnt in last_counts.items() if cnt >= threshold and len(sig) <= 120}

    cleaned_pages: list[str] = []
    for lines, f_sig, l_sig in zip(page_lines, first_sigs, last_sigs):
        working = list(lines)

        if f_sig in repeated_headers:
            for idx, ln in enumerate(working):
                if ln.strip():
                    working.pop(idx)
                    break

        if l_sig in repeated_footers:
            for idx in range(len(working) - 1, -1, -1):
                if working[idx].strip():
                    working.pop(idx)
                    break

        cleaned_pages.append("\n".join(working))

    return cleaned_pages


def dehyphenate_text(text: str) -> str:
    """Rejoin words split across line breaks with a trailing hyphen."""
    return _DEHYPHENATE_RE.sub(r"\1\2", text)


def normalize_whitespace(text: str) -> str:
    """Normalize line endings, spaces, and excessive blank lines."""
    unified = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in unified.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def clean_extracted_pages(raw_pages: list[str]) -> list[str]:
    """Remove repeated headers/footers, fix line-break hyphenation, and normalize whitespace."""
    without_headers = remove_repeated_headers_footers(raw_pages)
    return [normalize_whitespace(dehyphenate_text(page_text)) for page_text in without_headers]
