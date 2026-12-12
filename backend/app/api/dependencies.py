"""FastAPI dependency providers."""

from fastapi import Request

from app.core.config import Settings
from app.db.database import Database
from app.db.repositories import (
    DocumentRepository,
    EvalRepository,
    IndexRecordRepository,
    QueryRepository,
)
from app.llm.groq_client import GroqClient
from app.services.dashboard import DashboardService
from app.services.evaluation import EvalService
from app.services.indexing import IndexingService
from app.services.query_service import QueryService


def get_app_settings(request: Request) -> Settings:
    """Return Settings attached to application state."""
    return request.app.state.settings


def get_database(request: Request) -> Database:
    """Return Database attached to application state."""
    return request.app.state.db


def get_document_repo(request: Request) -> DocumentRepository:
    """Return DocumentRepository backed by the application database."""
    return DocumentRepository(request.app.state.db)


def get_index_repo(request: Request) -> IndexRecordRepository:
    """Return IndexRecordRepository backed by the application database."""
    return IndexRecordRepository(request.app.state.db)


def get_query_repo(request: Request) -> QueryRepository:
    """Return QueryRepository backed by the application database."""
    return QueryRepository(request.app.state.db)


def get_eval_repo(request: Request) -> EvalRepository:
    """Return EvalRepository backed by the application database."""
    return EvalRepository(request.app.state.db)


def get_indexing_service(request: Request) -> IndexingService:
    """Return IndexingService attached to application state."""
    return request.app.state.indexing_service


def get_groq_client(request: Request) -> GroqClient:
    """Return shared GroqClient attached to application state."""
    return request.app.state.groq_client


def get_query_service(request: Request) -> QueryService:
    """Return QueryService attached to application state."""
    return request.app.state.query_service


def get_dashboard_service(request: Request) -> DashboardService:
    """Return DashboardService attached to application state."""
    return request.app.state.dashboard_service


def get_eval_service(request: Request) -> EvalService:
    """Return EvalService attached to application state."""
    return request.app.state.eval_service
