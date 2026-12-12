"""Vector RAG retrieval engine using local sentence-transformers + FAISS IndexFlatIP."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import faiss

from app.core.config import Settings
from app.core.exceptions import ValidationError
from app.llm.groq_client import TokenUsage
from app.retrieval.base import BaseRetriever, RetrievalResult, RetrievedContext
from app.retrieval.embeddings import Embedder, LocalEmbedder, l2_normalize
from app.retrieval.tokens import TokenCounter, expand_unique_pages, trim_contexts_to_budget
from app.schemas.models import ArchitectureName, DocumentRecord, PageContent
from app.services.indexing import IndexBuildResult


@dataclass(frozen=True, slots=True)
class VectorChunk:
    """Single fixed-size overlapping chunk mapped to a 1-based PDF page."""

    chunk_id: str
    page_number: int
    chunk_index_on_page: int
    char_start: int
    char_end: int
    text: str


def chunk_pages(
    pages: list[PageContent],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[VectorChunk]:
    """Split 1-based extracted pages into overlapping character chunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")

    step = chunk_size - chunk_overlap
    chunks: list[VectorChunk] = []

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        if len(text) <= chunk_size:
            chunks.append(
                VectorChunk(
                    chunk_id=f"p{page.page_number}_c0",
                    page_number=page.page_number,
                    chunk_index_on_page=0,
                    char_start=0,
                    char_end=len(text),
                    text=text,
                )
            )
            continue

        start = 0
        local_idx = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    VectorChunk(
                        chunk_id=f"p{page.page_number}_c{local_idx}",
                        page_number=page.page_number,
                        chunk_index_on_page=local_idx,
                        char_start=start,
                        char_end=end,
                        text=piece,
                    )
                )
                local_idx += 1
            if end >= len(text):
                break
            start += step

    return chunks


class VectorRetriever(BaseRetriever):
    """Flat chunking + local embedding + FAISS IndexFlatIP cosine similarity retriever."""

    architecture: ArchitectureName = "vector"

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._settings = settings
        self._embedder = embedder or LocalEmbedder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
        self._token_counter = token_counter or TokenCounter()

    def _index_dir(self, document_id: str) -> Path:
        return Path(self._settings.index_dir) / document_id / "vector"

    def build_index(
        self,
        document: DocumentRecord,
        pages: list[PageContent],
    ) -> IndexBuildResult:
        """Chunk pages, compute local L2-normalized embeddings, and save FAISS IndexFlatIP."""
        chunks = chunk_pages(
            pages,
            chunk_size=self._settings.vector_chunk_size,
            chunk_overlap=self._settings.vector_chunk_overlap,
        )
        if not chunks:
            raise ValidationError("Document contains no extractable text to index")

        vectors = l2_normalize(self._embedder.embed_texts([c.text for c in chunks]))
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        target_dir = self._index_dir(document.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = target_dir / "index.faiss"
        chunks_path = target_dir / "chunks.json"

        faiss.write_index(index, str(faiss_path))
        chunks_path.write_text(
            json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return IndexBuildResult(
            artifact_path=str(target_dir),
            metadata={
                "chunk_count": len(chunks),
                "chunk_size": self._settings.vector_chunk_size,
                "chunk_overlap": self._settings.vector_chunk_overlap,
                "embedding_model": self._embedder.model_name,
                "embedding_provider": "local_sentence_transformers",
                "embedding_dim": dim,
                "index_type": "faiss.IndexFlatIP",
            },
        )

    def retrieve(self, document_id: str, query: str) -> RetrievalResult:
        """Retrieve top-K chunks via cosine similarity within the shared token budget."""
        started = time.perf_counter()
        target_dir = self._index_dir(document_id)
        faiss_path = target_dir / "index.faiss"
        chunks_path = target_dir / "chunks.json"

        if not faiss_path.exists() or not chunks_path.exists():
            raise ValidationError(f"Vector index not built for document '{document_id}'")

        index = faiss.read_index(str(faiss_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [VectorChunk(**item) for item in raw_chunks]

        query_vec = l2_normalize(self._embedder.embed_query(query))
        k = min(self._settings.vector_top_k, len(chunks))
        scores, indices = index.search(query_vec, k)

        candidates: list[RetrievedContext] = []
        for rank_idx, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0 or idx >= len(chunks):
                continue
            chunk = chunks[idx]
            candidates.append(
                RetrievedContext(
                    rank=rank_idx,
                    text=chunk.text,
                    page_start=chunk.page_number,
                    page_end=chunk.page_number,
                    token_count=self._token_counter.count(chunk.text),
                    title=f"Chunk {chunk.chunk_id}",
                    node_id=chunk.chunk_id,
                    score=float(score),
                    metadata={
                        "chunk_id": chunk.chunk_id,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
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
            architecture="vector",
            contexts=trimmed,
            pages=expand_unique_pages(trimmed),
            retrieval_time_ms=elapsed_ms,
            token_usage=TokenUsage(),
            context_tokens=used_tokens,
            metadata={
                "top_k": self._settings.vector_top_k,
                "candidates_scored": len(chunks),
                "embedding_model": self._embedder.model_name,
                "embedding_provider": "local_sentence_transformers",
                "index_type": "faiss.IndexFlatIP",
            },
        )
