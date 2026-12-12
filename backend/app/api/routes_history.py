"""Query history endpoints."""

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_eval_repo, get_query_repo
from app.db.repositories import EvalRepository, QueryRepository
from app.schemas.models import AnswerWithContexts, HistoryItemResponse

router = APIRouter(prefix="/api/history", tags=["history"])


def _bundle_answers(
    *,
    query_repo: QueryRepository,
    eval_repo: EvalRepository,
    document_id: str,
    query_id: str,
    query_text: str,
) -> list[AnswerWithContexts]:
    answers = query_repo.list_answers_for_query(query_id)
    return [
        AnswerWithContexts(
            answer=a,
            contexts=query_repo.get_context_items(a.id),
            eval_score=eval_repo.get_latest_score_for_answer(
                answer_id=a.id,
                document_id=document_id,
                question_text=query_text,
                architecture=a.architecture,
            ),
        )
        for a in answers
    ]


@router.get("", response_model=list[HistoryItemResponse])
def list_history(
    document_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    repo: QueryRepository = Depends(get_query_repo),
    eval_repo: EvalRepository = Depends(get_eval_repo),
) -> list[HistoryItemResponse]:
    """List past queries with their persisted answers and context items."""
    queries = repo.list_queries(document_id=document_id, limit=limit, offset=offset)
    history: list[HistoryItemResponse] = []
    for q in queries:
        bundled = _bundle_answers(
            query_repo=repo,
            eval_repo=eval_repo,
            document_id=q.document_id,
            query_id=q.id,
            query_text=q.query_text,
        )
        history.append(HistoryItemResponse(query=q, answers=bundled))
    return history


@router.get("/{query_id}", response_model=HistoryItemResponse)
def get_history_item(
    query_id: str,
    repo: QueryRepository = Depends(get_query_repo),
    eval_repo: EvalRepository = Depends(get_eval_repo),
) -> HistoryItemResponse:
    """Fetch a single persisted query with its answers and retrieved contexts."""
    q = repo.get_query(query_id)
    bundled = _bundle_answers(
        query_repo=repo,
        eval_repo=eval_repo,
        document_id=q.document_id,
        query_id=q.id,
        query_text=q.query_text,
    )
    return HistoryItemResponse(query=q, answers=bundled)
