"""FastAPI application factory and lifecycle setup."""

from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes_dashboard import router as dashboard_router
from app.api.routes_documents import router as documents_router
from app.api.routes_eval import router as eval_router
from app.api.routes_health import router as health_router
from app.api.routes_history import router as history_router
from app.api.routes_query import router as query_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging
from app.db.database import Database
from app.llm.groq_client import GroqClient
from app.retrieval.answer_generator import AnswerGenerator
from app.retrieval.base import BaseRetriever
from app.retrieval.embeddings import Embedder, LocalEmbedder
from app.retrieval.hierarchical import HierarchicalRetriever
from app.retrieval.pageindex_rag import PageIndexRetriever
from app.retrieval.tokens import TokenCounter
from app.retrieval.vector import VectorRetriever
from app.schemas.models import ArchitectureName
from app.services.dashboard import DashboardService
from app.services.evaluation import EvalService
from app.services.indexing import IndexingService
from app.services.query_service import QueryService

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    groq_client: GroqClient | None = None,
    embedder: Embedder | None = None,
    retrievers: dict[ArchitectureName, BaseRetriever] | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        secrets=resolved_settings.secret_values(),
    )

    db = Database(resolved_settings.database_path)
    resolved_groq = groq_client or GroqClient(resolved_settings)
    resolved_embedder = embedder or LocalEmbedder(
        model_name=resolved_settings.embedding_model,
        dimension=resolved_settings.embedding_dim,
    )
    token_counter = TokenCounter()

    resolved_retrievers: dict[ArchitectureName, BaseRetriever] = retrievers or {
        "vector": VectorRetriever(
            resolved_settings,
            embedder=resolved_embedder,
            token_counter=token_counter,
        ),
        "hierarchical": HierarchicalRetriever(
            resolved_settings,
            resolved_groq,
            embedder=resolved_embedder,
            token_counter=token_counter,
        ),
        "pageindex": PageIndexRetriever(
            resolved_settings,
            resolved_groq,
            db,
            token_counter=token_counter,
        ),
    }

    indexing_service = IndexingService(
        db,
        builders={arch: ret.build_index for arch, ret in resolved_retrievers.items()},
    )
    answer_generator = AnswerGenerator(resolved_groq, resolved_settings)
    query_service = QueryService(db, resolved_settings, resolved_retrievers, answer_generator)
    dashboard_service = DashboardService(db)
    eval_service = EvalService(db, resolved_settings, resolved_groq, resolved_retrievers, answer_generator)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        resolved_settings.upload_dir.mkdir(parents=True, exist_ok=True)
        resolved_settings.index_dir.mkdir(parents=True, exist_ok=True)
        db.initialize()
        logger.info(
            "Backend initialized env=%s db=%s",
            resolved_settings.app_env,
            resolved_settings.database_path.name,
        )
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = resolved_settings
    app.state.db = db
    app.state.groq_client = resolved_groq
    app.state.retrievers = resolved_retrievers
    app.state.indexing_service = indexing_service
    app.state.answer_generator = answer_generator
    app.state.query_service = query_service
    app.state.dashboard_service = dashboard_service
    app.state.eval_service = eval_service

    @app.exception_handler(AppError)
    async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(health_router)
    app.include_router(documents_router)
    app.include_router(query_router)
    app.include_router(history_router)
    app.include_router(dashboard_router)
    app.include_router(eval_router)
    return app


app = create_app()
