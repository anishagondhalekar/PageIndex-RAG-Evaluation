"""Dashboard metrics endpoint."""

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_dashboard_service
from app.schemas.models import DashboardMetricsResponse
from app.services.dashboard import DashboardService

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/metrics", response_model=DashboardMetricsResponse)
def get_dashboard_metrics(
    document_id: str | None = Query(default=None),
    eval_run_id: str | None = Query(default=None),
    dashboard_service: DashboardService = Depends(get_dashboard_service),
) -> DashboardMetricsResponse:
    """Return real aggregated query, latency, token, and evaluation metrics."""
    return dashboard_service.get_metrics(
        document_id=document_id,
        eval_run_id=eval_run_id,
    )
