"""Benchmark evaluation execution, dataset catalog, and reporting endpoints."""

from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_app_settings, get_eval_repo, get_eval_service
from app.benchmarks.attention_rag_benchmark_v1 import (
    ATTENTION_BENCHMARK_QUESTIONS,
    BENCHMARK_CATEGORIES,
    DATASET_DESCRIPTION,
    DATASET_NAME,
)
from app.core.config import Settings
from app.db.repositories import EvalRepository
from app.schemas.models import (
    EvalRunDetailResponse,
    EvalRunRecord,
    EvalRunRequest,
)
from app.services.evaluation import EvalService
from app.services.langsmith_eval import ensure_langsmith_dataset

router = APIRouter(prefix="/api/evaluations", tags=["evaluations"])


@router.get("/benchmarks/attention-v1")
def get_attention_benchmark_dataset() -> dict[str, Any]:
    """Return the 30-question, 10-category attention-rag-benchmark-v1 dataset."""
    return {
        "dataset_name": DATASET_NAME,
        "description": DATASET_DESCRIPTION,
        "categories": list(BENCHMARK_CATEGORIES),
        "question_count": len(ATTENTION_BENCHMARK_QUESTIONS),
        "questions": [q.model_dump() for q in ATTENTION_BENCHMARK_QUESTIONS],
    }


@router.post("/benchmarks/attention-v1/sync-langsmith")
def sync_attention_benchmark_to_langsmith(
    settings: Settings = Depends(get_app_settings),
) -> dict[str, Any]:
    """Upload or synchronize attention-rag-benchmark-v1 to LangSmith."""
    dataset_id = ensure_langsmith_dataset(
        settings=settings,
        dataset_name=DATASET_NAME,
        questions=ATTENTION_BENCHMARK_QUESTIONS,
        description=DATASET_DESCRIPTION,
    )
    return {
        "dataset_name": DATASET_NAME,
        "dataset_id": dataset_id,
        "question_count": len(ATTENTION_BENCHMARK_QUESTIONS),
        "categories": list(BENCHMARK_CATEGORIES),
    }


@router.post("/run", response_model=EvalRunDetailResponse)
def run_evaluation(
    payload: EvalRunRequest,
    eval_service: EvalService = Depends(get_eval_service),
) -> EvalRunDetailResponse:
    """Execute a benchmark evaluation run across selected RAG architectures."""
    return eval_service.run_evaluation(
        document_id=payload.document_id,
        dataset_name=payload.dataset_name,
        questions=payload.questions,
        architectures=payload.architectures,
        repetitions=payload.repetitions,
        use_langsmith=payload.use_langsmith,
    )


@router.get("", response_model=list[EvalRunRecord])
def list_evaluations(
    document_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    repo: EvalRepository = Depends(get_eval_repo),
) -> list[EvalRunRecord]:
    """List persisted evaluation runs."""
    return repo.list_eval_runs(document_id=document_id, limit=limit)


@router.get("/{eval_run_id}", response_model=EvalRunDetailResponse)
def get_evaluation_detail(
    eval_run_id: str,
    repo: EvalRepository = Depends(get_eval_repo),
) -> EvalRunDetailResponse:
    """Fetch a single evaluation run and all its per-question scores."""
    run = repo.get_eval_run(eval_run_id)
    scores = repo.list_scores(eval_run_id)
    return EvalRunDetailResponse(run=run, scores=scores)
