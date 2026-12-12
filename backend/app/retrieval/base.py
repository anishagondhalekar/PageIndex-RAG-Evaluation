"""Common retriever interface and data models shared by all three RAG engines."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.llm.groq_client import TokenUsage
from app.schemas.models import ArchitectureName, DocumentRecord, PageContent
from app.services.indexing import IndexBuildResult


@dataclass(frozen=True, slots=True)
class RetrievedContext:
    """Single retrieved context unit carrying 1-based page bounds."""

    rank: int
    text: str
    page_start: int
    page_end: int
    token_count: int
    title: str | None = None
    node_id: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Standard output returned by every BaseRetriever implementation."""

    architecture: ArchitectureName
    contexts: list[RetrievedContext]
    pages: list[int]
    retrieval_time_ms: float
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    context_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRetriever(ABC):
    """Abstract base class implemented by Vector, Hierarchical, and PageIndex retrievers."""

    architecture: ArchitectureName

    @abstractmethod
    def build_index(
        self,
        document: DocumentRecord,
        pages: list[PageContent],
    ) -> IndexBuildResult:
        """Build and persist the index artifacts for a document."""

    @abstractmethod
    def retrieve(self, document_id: str, query: str) -> RetrievalResult:
        """Retrieve ranked, page-mapped contexts within the shared token budget."""
