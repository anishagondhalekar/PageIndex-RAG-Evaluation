"""Shared grounded answer generator used identically across all three RAG architectures."""

from dataclasses import dataclass
import re

from app.core.config import Settings
from app.llm.groq_client import (
    GroqClient,
    UNTRUSTED_DATA_SYSTEM_INSTRUCTION,
    delimit_document_data,
)
from app.retrieval.base import RetrievalResult, RetrievedContext

SHARED_ANSWER_SYSTEM_PROMPT = (
    "You are a precise academic and technical research assistant.\n"
    f"{UNTRUSTED_DATA_SYSTEM_INSTRUCTION}\n"
    "Rules:\n"
    "1. Answer the user's question using ONLY the provided retrieved context passages.\n"
    "2. Cite supporting pages inline using [p. N] for single pages or [pp. N-M] for ranges.\n"
    "3. If the retrieved context does not contain sufficient evidence to answer the question, "
    "explicitly state that the provided context does not contain enough information to answer reliably.\n"
    "4. Do not fabricate citations, page numbers, or facts not present in the context."
)

_PAGE_SINGLE_RE = re.compile(r"\[(?:p\.?|page)\s*(\d+)\]", re.IGNORECASE)
_PAGE_RANGE_RE = re.compile(r"\[(?:pp\.?|pages?)\s*(\d+)\s*[-–]\s*(\d+)\]", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    """Final cited answer and token/latency metrics for one architecture."""

    answer_text: str
    cited_pages: list[int]
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    generation_time_ms: float
    context_tokens: int


def format_contexts_prompt(contexts: list[RetrievedContext]) -> str:
    """Format retrieved contexts into a numbered, page-labeled block."""
    if not contexts:
        return "(No context passages were retrieved.)"

    blocks: list[str] = []
    for ctx in contexts:
        page_label = (
            f"p. {ctx.page_start}"
            if ctx.page_start == ctx.page_end
            else f"pp. {ctx.page_start}-{ctx.page_end}"
        )
        title_part = f" | {ctx.title}" if ctx.title else ""
        node_part = f" | node={ctx.node_id}" if ctx.node_id else ""
        header = f"[Source {ctx.rank} | {page_label}{title_part}{node_part}]"
        blocks.append(f"{header}\n{ctx.text}")
    return "\n\n".join(blocks)


def extract_cited_pages(answer_text: str, *, max_page: int | None = None) -> list[int]:
    """Extract sorted unique 1-based cited page numbers from answer citations."""
    pages: set[int] = set()

    for match in _PAGE_SINGLE_RE.finditer(answer_text):
        page_num = int(match.group(1))
        if page_num >= 1 and (max_page is None or page_num <= max_page):
            pages.add(page_num)

    for match in _PAGE_RANGE_RE.finditer(answer_text):
        start, end = int(match.group(1)), int(match.group(2))
        if start > end:
            start, end = end, start
        for p in range(max(1, start), end + 1):
            if max_page is None or p <= max_page:
                pages.add(p)

    return sorted(pages)


class AnswerGenerator:
    """Generates cited answers from any RetrievalResult using one identical Groq prompt & config."""

    def __init__(self, groq_client: GroqClient, settings: Settings) -> None:
        self._groq = groq_client
        self._settings = settings

    def generate_answer(
        self,
        *,
        query: str,
        retrieval: RetrievalResult,
        max_page: int | None = None,
    ) -> GeneratedAnswer:
        """Run the shared Groq generation call on retrieved contexts."""
        formatted_context = format_contexts_prompt(retrieval.contexts)
        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Retrieved Context:\n{delimit_document_data(formatted_context, label='DOCUMENT_DATA')}\n\n"
            "Provide a clear, concise, grounded answer with inline page citations ([p. N] or [pp. N-M])."
        )

        response = self._groq.generate(
            messages=[
                {"role": "system", "content": SHARED_ANSWER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=self._settings.groq_generation_model,
            temperature=self._settings.generation_temperature,
            max_tokens=self._settings.generation_max_tokens,
        )

        cited = extract_cited_pages(response.content, max_page=max_page)
        return GeneratedAnswer(
            answer_text=response.content,
            cited_pages=cited,
            model_name=response.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            generation_time_ms=response.latency_ms,
            context_tokens=retrieval.context_tokens,
        )
