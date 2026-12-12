"""Reproducible CLI script to index a document, upload benchmark to LangSmith, and run 3-rep eval."""

import argparse
import json
import logging
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.benchmarks.attention_rag_benchmark_v1 import (
    ATTENTION_BENCHMARK_QUESTIONS,
    DATASET_DESCRIPTION,
    DATASET_NAME,
)
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.database import Database
from app.db.repositories import DocumentRepository, IndexRecordRepository
from app.llm.groq_client import GroqClient
from app.retrieval.answer_generator import AnswerGenerator
from app.retrieval.embeddings import LocalEmbedder
from app.retrieval.hierarchical import HierarchicalRetriever
from app.retrieval.pageindex_rag import PageIndexRetriever
from app.retrieval.tokens import TokenCounter
from app.retrieval.vector import VectorRetriever
from app.services.evaluation import EvalService
from app.services.indexing import ALL_ARCHITECTURES, IndexingService
from app.services.langsmith_eval import ensure_langsmith_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDF and run 3-repetition LangSmith RAG benchmark.")
    parser.add_argument(
        "--document-id",
        default="cb864d69-4d7a-4829-8a55-d03b8540995f",
        help="Target document UUID in SQLite.",
    )
    parser.add_argument("--repetitions", type=int, default=3, help="Repetitions per architecture.")
    parser.add_argument("--limit", type=int, default=30, help="Number of questions from benchmark (max 30).")
    parser.add_argument(
        "--one-per-category",
        action="store_true",
        help="Select 1 representative question from each of the 10 benchmark categories (10 questions total).",
    )
    parser.add_argument("--no-langsmith", action="store_true", help="Disable LangSmith upload/tracing.")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.log_level, secrets=settings.secret_values())
    logger = logging.getLogger("run_benchmark")

    db = Database(settings.database_path)
    db.initialize()
    doc_repo = DocumentRepository(db)
    idx_repo = IndexRecordRepository(db)
    doc = doc_repo.get_document(args.document_id)
    logger.info("Loaded document id=%s filename=%s pages=%d", doc.id, doc.original_filename, doc.page_count)

    groq = GroqClient(settings)
    embedder = LocalEmbedder(model_name=settings.embedding_model, dimension=settings.embedding_dim)
    token_counter = TokenCounter()
    retrievers = {
        "vector": VectorRetriever(settings, embedder=embedder, token_counter=token_counter),
        "hierarchical": HierarchicalRetriever(settings, groq, embedder=embedder, token_counter=token_counter),
        "pageindex": PageIndexRetriever(settings, groq, db, token_counter=token_counter),
    }

    indexing = IndexingService(
        db,
        builders={arch: ret.build_index for arch, ret in retrievers.items()},
    )
    for arch in ALL_ARCHITECTURES:
        existing = idx_repo.get_index(doc.id, arch)
        if existing and existing.status == "completed":
            logger.info("Index already completed for arch=%s", arch)
            continue
        logger.info("Building index for arch=%s...", arch)
        rec = indexing.run_single_architecture(doc.id, arch)
        logger.info("Index arch=%s status=%s time_ms=%s err=%s", arch, rec.status, rec.build_time_ms, rec.error_message)
        if rec.status != "completed":
            raise RuntimeError(f"Indexing failed for {arch}: {rec.error_message}")

    if args.one_per_category:
        seen_cats: set[str] = set()
        questions = []
        for q in ATTENTION_BENCHMARK_QUESTIONS:
            if q.category not in seen_cats:
                seen_cats.add(q.category)
                questions.append(q)
    else:
        questions = ATTENTION_BENCHMARK_QUESTIONS[: max(1, min(30, args.limit))]
    use_ls = not args.no_langsmith
    if use_ls:
        ds_id = ensure_langsmith_dataset(
            settings=settings,
            dataset_name=DATASET_NAME,
            questions=ATTENTION_BENCHMARK_QUESTIONS,
            description=DATASET_DESCRIPTION,
        )
        logger.info("LangSmith dataset synced name=%s id=%s", DATASET_NAME, ds_id)

    generator = AnswerGenerator(groq, settings)
    eval_service = EvalService(db, settings, groq, retrievers, generator)
    result = eval_service.run_evaluation(
        document_id=doc.id,
        dataset_name=DATASET_NAME,
        questions=questions,
        architectures=list(ALL_ARCHITECTURES),
        repetitions=args.repetitions,
        use_langsmith=use_ls,
    )
    logger.info("Benchmark completed run_id=%s status=%s scores=%d", result.run.id, result.run.status, len(result.scores))
    print(json.dumps({"run_id": result.run.id, "status": result.run.status, "summary": result.run.summary}, indent=2))


if __name__ == "__main__":
    main()
