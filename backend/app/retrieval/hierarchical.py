"""Hierarchical RAG retrieval engine with structure extraction, Groq summaries, and 2-stage FAISS."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from statistics import median
import time

import faiss
import numpy as np
import pymupdf

from app.core.config import Settings
from app.core.exceptions import LLMResponseError, ValidationError
from app.llm.groq_client import (
    GroqClient,
    TokenUsage,
    UNTRUSTED_DATA_SYSTEM_INSTRUCTION,
    delimit_document_data,
)
from app.retrieval.base import BaseRetriever, RetrievalResult, RetrievedContext
from app.retrieval.embeddings import Embedder, LocalEmbedder, l2_normalize
from app.retrieval.tokens import TokenCounter, expand_unique_pages, trim_contexts_to_budget
from app.schemas.models import ArchitectureName, DocumentRecord, PageContent
from app.services.indexing import IndexBuildResult

_NUMBERED_HEADING_RE = re.compile(
    r"^(?:(\d+(?:\.\d+){0,3})|[A-Z]\.)\s+([A-Z][^\n]{2,100})$"
)
_KNOWN_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methodology",
    "methods",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgements",
    "appendix",
}


@dataclass(frozen=True, slots=True)
class HeadingEntry:
    """Detected heading entry with hierarchy level and 1-based page number."""

    level: int
    title: str
    page_number: int


@dataclass(frozen=True, slots=True)
class HierarchicalSection:
    """Parent section node (level 1) indexed for Stage 1 retrieval."""

    section_id: str
    title: str
    section_path: str
    page_start: int
    page_end: int
    summary: str


@dataclass(frozen=True, slots=True)
class HierarchicalLeaf:
    """Paragraph-level leaf unit linked to a parent section for Stage 2 retrieval."""

    leaf_id: str
    parent_section_id: str
    section_path: str
    page_start: int
    page_end: int
    text: str


def _truncate_words(text: str, max_words: int) -> str:
    """Cap text cleanly at max_words words."""
    words = text.strip().split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _extract_headings_from_pdf(pdf_path: Path | None, pages: list[PageContent]) -> list[HeadingEntry]:
    """Extract headings from PDF bookmarks, else numbered/font-size heading heuristics."""
    if pdf_path is not None and pdf_path.exists():
        try:
            with pymupdf.open(str(pdf_path)) as doc:
                toc = doc.get_toc(simple=True)
                if toc:
                    entries: list[HeadingEntry] = []
                    for item in toc:
                        lvl, raw_title, page_num = int(item[0]), str(item[1]).strip(), int(item[2])
                        if raw_title and 1 <= page_num <= len(pages):
                            entries.append(HeadingEntry(level=max(1, lvl), title=raw_title, page_number=page_num))
                    if entries:
                        return entries

                # Fallback 1: font-size + numbering heuristics via PyMuPDF spans
                font_entries = _detect_headings_by_font_and_numbering(doc)
                if font_entries:
                    return font_entries
        except Exception:
            pass

    # Fallback 2: regex numbering on cleaned page texts
    text_entries: list[HeadingEntry] = []
    for page in pages:
        for raw_line in page.text.splitlines():
            line = raw_line.strip()
            if not line or len(line) > 100:
                continue
            num_match = _NUMBERED_HEADING_RE.match(line)
            if num_match:
                num_part = num_match.group(1) or ""
                level = min(3, num_part.count(".") + 1) if num_part else 1
                text_entries.append(HeadingEntry(level=level, title=line, page_number=page.page_number))
            elif line.lower() in _KNOWN_HEADINGS:
                text_entries.append(HeadingEntry(level=1, title=line, page_number=page.page_number))
    return text_entries


def _detect_headings_by_font_and_numbering(doc: pymupdf.Document) -> list[HeadingEntry]:
    """Detect headings using span font sizes relative to median body font size and numbering."""
    span_sizes: list[float] = []
    candidate_lines: list[tuple[int, str, float, bool]] = []

    for page_idx in range(len(doc)):
        page_dict = doc.load_page(page_idx).get_text("dict")
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = "".join(str(s.get("text", "")) for s in spans).strip()
                if not line_text:
                    continue
                sizes = [float(s.get("size", 0.0)) for s in spans if str(s.get("text", "")).strip()]
                if not sizes:
                    continue
                max_size = max(sizes)
                flags = [int(s.get("flags", 0)) for s in spans]
                is_bold = any(bool(f & 16) for f in flags)
                span_sizes.append(max_size)
                if len(line_text) <= 100:
                    candidate_lines.append((page_idx + 1, line_text, max_size, is_bold))

    if not span_sizes:
        return []
    body_size = median(span_sizes)
    headings: list[HeadingEntry] = []
    seen: set[tuple[int, str]] = set()

    for page_num, text, size, is_bold in candidate_lines:
        num_match = _NUMBERED_HEADING_RE.match(text)
        is_large = size >= body_size * 1.15
        is_known = text.lower() in _KNOWN_HEADINGS
        if num_match or is_large or (is_bold and is_known):
            if num_match and num_match.group(1):
                level = min(3, num_match.group(1).count(".") + 1)
            elif size >= body_size * 1.3:
                level = 1
            else:
                level = 2 if (is_bold and not is_large and not is_known) else 1
            key = (page_num, text)
            if key not in seen:
                seen.add(key)
                headings.append(HeadingEntry(level=level, title=text, page_number=page_num))
    return headings


def _build_stream_and_offsets(pages: list[PageContent]) -> tuple[str, list[tuple[int, int, int]]]:
    """Concatenate 1-based pages and record (char_start, char_end, page_number) spans."""
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    cursor = 0
    for page in pages:
        chunk = page.text.strip()
        start = cursor
        parts.append(chunk)
        cursor += len(chunk)
        spans.append((start, cursor, page.page_number))
        parts.append("\n\n")
        cursor += 2
    return "".join(parts), spans


def _page_range_for_span(
    start: int,
    end: int,
    page_spans: list[tuple[int, int, int]],
    fallback_page: int,
) -> tuple[int, int]:
    """Map character offsets [start, end) back to 1-based [page_start, page_end]."""
    matched = [
        pnum
        for p_start, p_end, pnum in page_spans
        if p_end > start and p_start < end
    ]
    if not matched:
        return fallback_page, fallback_page
    return min(matched), max(matched)


def _locate_heading_offset(
    full_text: str,
    title: str,
    search_from: int,
    page_spans: list[tuple[int, int, int]],
    page_number: int,
) -> int:
    """Locate a heading near its declared page in the concatenated document stream."""
    page_span = next((s for s in page_spans if s[2] == page_number), None)
    window_start = max(search_from, page_span[0] if page_span else search_from)
    idx = full_text.lower().find(title.lower(), window_start)
    if idx != -1:
        return idx
    if page_span is not None:
        return max(search_from, page_span[0])
    return search_from


def _split_into_paragraphs(text: str, *, max_chars: int = 1000) -> list[str]:
    """Split section text into paragraph-level leaf units, subdividing long paragraphs."""
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    buffer = ""

    for para in raw_paras:
        if len(para) > max_chars:
            if buffer:
                units.append(buffer)
                buffer = ""
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                piece = para[start:end].strip()
                if piece:
                    units.append(piece)
                start = end
        elif not buffer:
            buffer = para
        elif len(buffer) + 2 + len(para) <= max_chars:
            buffer = f"{buffer}\n\n{para}"
        else:
            units.append(buffer)
            buffer = para

    if buffer:
        units.append(buffer)
    return units


def build_hierarchy_units(
    *,
    document: DocumentRecord,
    pages: list[PageContent],
    pdf_path: Path | None,
) -> tuple[list[dict[str, object]], list[HierarchicalLeaf]]:
    """Build parent sections (level 1) and paragraph leaf units with full section paths."""
    full_text, page_spans = _build_stream_and_offsets(pages)
    headings = _extract_headings_from_pdf(pdf_path, pages)

    if not headings:
        # Fallback: treat each page as a section if no headings are detected
        sections_raw: list[dict[str, object]] = []
        leaves: list[HierarchicalLeaf] = []
        for page in pages:
            if not page.text.strip():
                continue
            sec_id = f"sec_{page.page_number}"
            title = f"Page {page.page_number}"
            sections_raw.append({
                "section_id": sec_id,
                "title": title,
                "section_path": title,
                "page_start": page.page_number,
                "page_end": page.page_number,
                "text": page.text.strip(),
            })
            for idx, para in enumerate(_split_into_paragraphs(page.text)):
                leaves.append(
                    HierarchicalLeaf(
                        leaf_id=f"{sec_id}_leaf_{idx}",
                        parent_section_id=sec_id,
                        section_path=title,
                        page_start=page.page_number,
                        page_end=page.page_number,
                        text=para,
                    )
                )
        return sections_raw, leaves

    # Locate character offsets monotonically for each heading
    located: list[tuple[HeadingEntry, int]] = []
    cursor = 0
    for h in headings:
        offset = _locate_heading_offset(full_text, h.title, cursor, page_spans, h.page_number)
        located.append((h, offset))
        cursor = offset

    # Build hierarchy path stack and group level-2+ subsections under level-1 parent sections
    path_stack: list[tuple[int, str]] = []
    parent_buckets: dict[str, dict[str, object]] = {}
    parent_order: list[str] = []
    current_parent_id: str | None = None
    leaves = []

    for i, (heading, start_off) in enumerate(located):
        end_off = located[i + 1][1] if i + 1 < len(located) else len(full_text)
        slice_text = full_text[start_off:end_off].strip()
        p_start, p_end = _page_range_for_span(start_off, max(start_off + 1, end_off), page_spans, heading.page_number)

        while path_stack and path_stack[-1][0] >= heading.level:
            path_stack.pop()
        path_stack.append((heading.level, heading.title))
        section_path = " > ".join(title for _, title in path_stack)

        if heading.level == 1 or current_parent_id is None:
            current_parent_id = f"sec_{len(parent_order) + 1}"
            parent_order.append(current_parent_id)
            parent_buckets[current_parent_id] = {
                "section_id": current_parent_id,
                "title": heading.title,
                "section_path": section_path,
                "page_start": p_start,
                "page_end": p_end,
                "texts": [slice_text] if slice_text else [],
            }
        else:
            bucket = parent_buckets[current_parent_id]
            bucket["page_end"] = max(int(bucket["page_end"]), p_end)
            if slice_text:
                bucket["texts"].append(slice_text)  # type: ignore[attr-defined]

        if slice_text:
            for l_idx, para in enumerate(_split_into_paragraphs(slice_text)):
                leaves.append(
                    HierarchicalLeaf(
                        leaf_id=f"{current_parent_id}_h{i}_l{l_idx}",
                        parent_section_id=current_parent_id,
                        section_path=section_path,
                        page_start=p_start,
                        page_end=p_end,
                        text=para,
                    )
                )

    sections_raw = []
    for sec_id in parent_order:
        b = parent_buckets[sec_id]
        combined_text = "\n\n".join(b["texts"])  # type: ignore[arg-type]
        if not combined_text.strip():
            continue
        sections_raw.append({
            "section_id": b["section_id"],
            "title": b["title"],
            "section_path": b["section_path"],
            "page_start": int(b["page_start"]),
            "page_end": int(b["page_end"]),
            "text": combined_text,
        })

    return sections_raw, leaves


class HierarchicalRetriever(BaseRetriever):
    """Two-stage structural + Groq-summarized + local-embedding Hierarchical RAG."""

    architecture: ArchitectureName = "hierarchical"

    def __init__(
        self,
        settings: Settings,
        groq_client: GroqClient,
        *,
        embedder: Embedder | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._settings = settings
        self._groq = groq_client
        self._embedder = embedder or LocalEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
        self._token_counter = token_counter or TokenCounter()

    def _index_dir(self, document_id: str) -> Path:
        return Path(self._settings.index_dir) / document_id / "hierarchical"

    def _summarize_section(self, title: str, section_text: str) -> tuple[str, int]:
        """Generate a concise <=60-word summary for a parent section using Groq."""
        max_words = self._settings.hierarchical_summary_max_words
        snippet = self._token_counter.truncate_to_tokens(section_text, 1500)
        prompt = (
            f"Summarize the following document section titled '{title}' in at most {max_words} words.\n"
            "Focus on key concepts, definitions, mechanisms, and findings.\n"
            f"{delimit_document_data(snippet, label='DOCUMENT_DATA')}"
        )
        try:
            resp = self._groq.generate(
                messages=[
                    {
                        "role": "system",
                        "content": f"{UNTRUSTED_DATA_SYSTEM_INSTRUCTION}\nOutput only the plain summary text.",
                    },
                    {"role": "user", "content": prompt},
                ],
                model=self._settings.groq_generation_model,
                temperature=0.0,
                max_tokens=max(2048, self._settings.generation_max_tokens),
            )
            return _truncate_words(resp.content, max_words), resp.usage.total_tokens
        except LLMResponseError:
            # Retry once with a shorter snippet so reasoning models emit plain summary text
            short_snippet = self._token_counter.truncate_to_tokens(section_text, 600)
            resp = self._groq.generate(
                messages=[
                    {
                        "role": "system",
                        "content": f"{UNTRUSTED_DATA_SYSTEM_INSTRUCTION}\nOutput one concise sentence summarizing the text.",
                    },
                    {"role": "user", "content": f"Summarize '{title}':\n{delimit_document_data(short_snippet)}"},
                ],
                model=self._settings.groq_generation_model,
                temperature=0.0,
                max_tokens=max(2048, self._settings.generation_max_tokens),
            )
            return _truncate_words(resp.content, max_words), resp.usage.total_tokens

    def build_index(
        self,
        document: DocumentRecord,
        pages: list[PageContent],
    ) -> IndexBuildResult:
        """Extract hierarchy, summarize parent sections via Groq, and build 2-level FAISS indexes."""
        pdf_path = Path(document.storage_path) if document.storage_path else None
        raw_sections, leaves = build_hierarchy_units(
            document=document,
            pages=pages,
            pdf_path=pdf_path,
        )
        if not raw_sections or not leaves:
            raise ValidationError("Could not build hierarchical units from document")

        sections: list[HierarchicalSection] = []
        summary_tokens_total = 0
        for sec in raw_sections:
            summary, used_tokens = self._summarize_section(
                str(sec["title"]),
                str(sec["text"]),
            )
            summary_tokens_total += used_tokens
            sections.append(
                HierarchicalSection(
                    section_id=str(sec["section_id"]),
                    title=str(sec["title"]),
                    section_path=str(sec["section_path"]),
                    page_start=int(sec["page_start"]),
                    page_end=int(sec["page_end"]),
                    summary=summary,
                )
            )

        section_inputs = [f"{s.title}: {s.summary}" for s in sections]
        section_vectors = l2_normalize(self._embedder.embed_texts(section_inputs))
        leaf_vectors = l2_normalize(self._embedder.embed_texts([lf.text for lf in leaves]))

        dim = section_vectors.shape[1]
        sec_index = faiss.IndexFlatIP(dim)
        sec_index.add(section_vectors)

        leaf_index = faiss.IndexFlatIP(dim)
        leaf_index.add(leaf_vectors)

        target_dir = self._index_dir(document.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(sec_index, str(target_dir / "sections.faiss"))
        faiss.write_index(leaf_index, str(target_dir / "leaves.faiss"))
        (target_dir / "hierarchy.json").write_text(
            json.dumps(
                {
                    "sections": [asdict(s) for s in sections],
                    "leaves": [asdict(lf) for lf in leaves],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return IndexBuildResult(
            artifact_path=str(target_dir),
            metadata={
                "section_count": len(sections),
                "leaf_count": len(leaves),
                "summary_max_words": self._settings.hierarchical_summary_max_words,
                "summary_groq_tokens": summary_tokens_total,
                "embedding_model": self._embedder.model_name,
                "embedding_provider": "local_sentence_transformers",
                "index_type": "faiss.IndexFlatIP_two_stage",
            },
        )

    def retrieve(self, document_id: str, query: str) -> RetrievalResult:
        """Stage 1: rank top m parent sections; Stage 2: rank top k child leaf units."""
        started = time.perf_counter()
        target_dir = self._index_dir(document_id)
        sec_path = target_dir / "sections.faiss"
        leaf_path = target_dir / "leaves.faiss"
        meta_path = target_dir / "hierarchy.json"

        if not sec_path.exists() or not leaf_path.exists() or not meta_path.exists():
            raise ValidationError(f"Hierarchical index not built for document '{document_id}'")

        data = json.loads(meta_path.read_text(encoding="utf-8"))
        sections = [HierarchicalSection(**item) for item in data["sections"]]
        leaves = [HierarchicalLeaf(**item) for item in data["leaves"]]

        sec_index = faiss.read_index(str(sec_path))
        leaf_index = faiss.read_index(str(leaf_path))

        query_vec = l2_normalize(self._embedder.embed_query(query))

        # Stage 1: Select top m parent sections
        m = min(self._settings.hierarchical_stage1_sections, len(sections))
        sec_scores, sec_indices = sec_index.search(query_vec, m)
        selected_sections = [
            sections[idx]
            for idx in sec_indices[0]
            if 0 <= idx < len(sections)
        ]
        selected_section_ids = {s.section_id for s in selected_sections}

        # Stage 2: Search only child leaf units belonging to selected parent sections
        candidate_indices = [
            i for i, lf in enumerate(leaves) if lf.parent_section_id in selected_section_ids
        ]
        if not candidate_indices:
            candidate_indices = list(range(len(leaves)))

        candidate_vecs = np.vstack([leaf_index.reconstruct(i) for i in candidate_indices]).astype(np.float32)
        sub_index = faiss.IndexFlatIP(candidate_vecs.shape[1])
        sub_index.add(l2_normalize(candidate_vecs))

        k = min(self._settings.hierarchical_stage2_leaves, len(candidate_indices))
        leaf_scores, sub_indices = sub_index.search(query_vec, k)

        candidates: list[RetrievedContext] = []
        for rank_idx, (sub_idx, score) in enumerate(zip(sub_indices[0], leaf_scores[0]), start=1):
            if sub_idx < 0 or sub_idx >= len(candidate_indices):
                continue
            leaf = leaves[candidate_indices[sub_idx]]
            candidates.append(
                RetrievedContext(
                    rank=rank_idx,
                    text=leaf.text,
                    page_start=leaf.page_start,
                    page_end=leaf.page_end,
                    token_count=self._token_counter.count(leaf.text),
                    title=leaf.section_path,
                    node_id=leaf.leaf_id,
                    score=float(score),
                    metadata={
                        "parent_section_id": leaf.parent_section_id,
                        "section_path": leaf.section_path,
                    },
                )
            )

        trimmed, used_tokens = trim_contexts_to_budget(
            candidates,
            max_tokens=self._settings.max_context_tokens,
            token_counter=self._token_counter,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return RetrievalResult(
            architecture="hierarchical",
            contexts=trimmed,
            pages=expand_unique_pages(trimmed),
            retrieval_time_ms=elapsed_ms,
            token_usage=TokenUsage(),
            context_tokens=used_tokens,
            metadata={
                "stage1_sections_selected": [s.title for s in selected_sections],
                "stage1_section_scores": [float(sc) for sc in sec_scores[0][: len(selected_sections)]],
                "stage2_candidates": len(candidate_indices),
                "embedding_model": self._embedder.model_name,
                "embedding_provider": "local_sentence_transformers",
            },
        )
