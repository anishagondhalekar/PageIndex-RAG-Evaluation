"""Single-architecture QA and parallel side-by-side comparison service."""

from concurrent.futures import ThreadPoolExecutor
import logging
import time
from typing import Sequence

from app.core.config import Settings
from app.db.database import Database
from app.db.repositories import DocumentRepository, EvalRepository, QueryRepository
from app.retrieval.answer_generator import AnswerGenerator
from app.retrieval.base import BaseRetriever
from app.schemas.models import (
    AnswerWithContexts,
    ArchitectureName,
    CompareResponse,
    QueryRecord,
)
from app.services.indexing import ALL_ARCHITECTURES

logger = logging.getLogger(__name__)


class QueryService:
    """Runs single or parallel comparative RAG queries using the common retriever & generator."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        retrievers: dict[ArchitectureName, BaseRetriever],
        answer_generator: AnswerGenerator,
    ) -> None:
        self._doc_repo = DocumentRepository(db)
        self._query_repo = QueryRepository(db)
        self._eval_repo = EvalRepository(db)
        self._settings = settings
        self._retrievers = retrievers
        self._generator = answer_generator

    def _run_one_architecture(
        self,
        *,
        query_id: str,
        document_id: str,
        page_count: int,
        query_text: str,
        architecture: ArchitectureName,
    ) -> AnswerWithContexts:
        """Execute retrieval + shared generation for one architecture with full failure isolation."""
        started = time.perf_counter()
        retriever = self._retrievers.get(architecture)
        if retriever is None:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            answer = self._query_repo.create_answer(
                query_id=query_id,
                architecture=architecture,
                status="failed",
                total_time_ms=elapsed_ms,
                error_message=f"Retriever '{architecture}' is not configured",
            )
            return AnswerWithContexts(answer=answer, contexts=[])

        try:
            retrieval = retriever.retrieve(document_id, query_text)
            generated = self._generator.generate_answer(
                query=query_text,
                retrieval=retrieval,
                max_page=page_count,
            )
            total_ms = (time.perf_counter() - started) * 1000.0

            prompt_tokens = generated.prompt_tokens + retrieval.token_usage.prompt_tokens
            completion_tokens = generated.completion_tokens + retrieval.token_usage.completion_tokens
            total_tokens = generated.total_tokens + retrieval.token_usage.total_tokens

            context_payloads = [
                {
                    "rank": ctx.rank,
                    "page_start": ctx.page_start,
                    "page_end": ctx.page_end,
                    "title": ctx.title,
                    "node_id": ctx.node_id,
                    "score": ctx.score,
                    "text": ctx.text,
                    "token_count": ctx.token_count,
                }
                for ctx in retrieval.contexts
            ]

            metadata = dict(retrieval.metadata)
            metadata.update({
                "retrieved_pages": retrieval.pages,
                "retrieval_tokens": retrieval.token_usage.total_tokens,
                "generation_tokens": generated.total_tokens,
                "answer_provider": "groq_openai_compatible",
            })

            answer = self._query_repo.create_answer(
                query_id=query_id,
                architecture=architecture,
                status="success",
                answer_text=generated.answer_text,
                cited_pages=generated.cited_pages,
                retrieval_time_ms=retrieval.retrieval_time_ms,
                generation_time_ms=generated.generation_time_ms,
                total_time_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                context_tokens=retrieval.context_tokens,
                model_name=generated.model_name,
                metadata=metadata,
                context_items=context_payloads,
            )
            contexts = self._query_repo.get_context_items(answer.id)
            eval_score = self._eval_repo.get_latest_score_for_answer(
                answer_id=answer.id,
                document_id=document_id,
                question_text=query_text,
                architecture=architecture,
            )
            return AnswerWithContexts(answer=answer, contexts=contexts, eval_score=eval_score)

        except Exception as exc:
            total_ms = (time.perf_counter() - started) * 1000.0
            logger.exception(
                "Architecture execution failed query_id=%s arch=%s",
                query_id,
                architecture,
            )
            answer = self._query_repo.create_answer(
                query_id=query_id,
                architecture=architecture,
                status="failed",
                total_time_ms=total_ms,
                model_name=self._settings.groq_generation_model,
                error_message=str(exc),
            )
            return AnswerWithContexts(answer=answer, contexts=[])

    def answer_single(
        self,
        *,
        document_id: str,
        query_text: str,
        architecture: ArchitectureName,
    ) -> tuple[QueryRecord, AnswerWithContexts]:
        """Run single-architecture QA and persist query, answer, and contexts."""
        doc = self._doc_repo.get_document(document_id)
        query_rec = self._query_repo.create_query(
            document_id=document_id,
            query_text=query_text,
            mode="single",
        )
        result = self._run_one_architecture(
            query_id=query_rec.id,
            document_id=document_id,
            page_count=doc.page_count,
            query_text=query_text,
            architecture=architecture,
        )
        return query_rec, result

    def compare_parallel(
        self,
        *,
        document_id: str,
        query_text: str,
        architectures: Sequence[ArchitectureName] | None = None,
    ) -> CompareResponse:
        """Execute selected architectures in parallel with isolated failure recording."""
        doc = self._doc_repo.get_document(document_id)
        targets = tuple(architectures or ALL_ARCHITECTURES)
        query_rec = self._query_repo.create_query(
            document_id=document_id,
            query_text=query_text,
            mode="compare",
        )

        results: dict[ArchitectureName, AnswerWithContexts] = {}
        with ThreadPoolExecutor(max_workers=len(targets)) as executor:
            futures = {
                arch: executor.submit(
                    self._run_one_architecture,
                    query_id=query_rec.id,
                    document_id=document_id,
                    page_count=doc.page_count,
                    query_text=query_text,
                    architecture=arch,
                )
                for arch in targets
            }
            for arch, future in futures.items():
                results[arch] = future.result()

        return CompareResponse(query=query_rec, results=results)
