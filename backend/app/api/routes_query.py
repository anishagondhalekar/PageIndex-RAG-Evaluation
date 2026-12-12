"""Question answering and parallel comparison endpoints."""

from fastapi import APIRouter, Depends

from app.api.dependencies import get_query_service
from app.schemas.models import (
    CompareRequest,
    CompareResponse,
    HistoryItemResponse,
    QueryRequest,
)
from app.services.query_service import QueryService

router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=HistoryItemResponse)
def ask_single_architecture(
    payload: QueryRequest,
    query_service: QueryService = Depends(get_query_service),
) -> HistoryItemResponse:
    """Run retrieval and grounded answer generation for one architecture."""
    query_rec, result = query_service.answer_single(
        document_id=payload.document_id,
        query_text=payload.query,
        architecture=payload.architecture,
    )
    return HistoryItemResponse(query=query_rec, answers=[result])


@router.post("/compare", response_model=CompareResponse)
def compare_architectures(
    payload: CompareRequest,
    query_service: QueryService = Depends(get_query_service),
) -> CompareResponse:
    """Run all selected architectures in parallel and compare their cited answers."""
    return query_service.compare_parallel(
        document_id=payload.document_id,
        query_text=payload.query,
        architectures=payload.architectures,
    )
