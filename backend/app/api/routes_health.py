"""Health check endpoints."""

from typing import Any

from fastapi import APIRouter, Depends

from app.api.dependencies import get_app_settings, get_database
from app.core.config import Settings
from app.db.database import Database

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/api/health")
def health_check(
    settings: Settings = Depends(get_app_settings),
    db: Database = Depends(get_database),
) -> dict[str, Any]:
    """Verify service readiness, database connectivity, and non-secret config."""
    with db.connection() as conn:
        conn.execute("SELECT 1").fetchone()

    return {
        "status": "ok",
        "database": "ok",
        "config": settings.safe_summary(),
    }
