"""LangSmith dataset synchronization and evaluate() integration for comparative RAG."""

import logging
import os
from typing import Any, Callable, Sequence

from app.core.config import Settings
from app.core.exceptions import AppError
from app.schemas.models import ArchitectureName, EvalQuestionInput

logger = logging.getLogger(__name__)


def _resolve_langsmith_client(settings: Settings, client: Any | None = None) -> Any:
    """Create or return an authenticated LangSmith Client."""
    if client is not None:
        return client
    api_key = settings.langsmith_api_key.get_secret_value().strip()
    if not api_key or api_key.startswith("your_"):
        raise AppError(
            "LANGSMITH_API_KEY is not configured. Set a valid key in .env to run LangSmith evaluations.",
            code="langsmith_configuration_error",
            status_code=500,
        )

    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    from langsmith import Client

    return Client(api_key=api_key, api_url=settings.langsmith_endpoint)


def ensure_langsmith_dataset(
    *,
    settings: Settings,
    dataset_name: str,
    questions: Sequence[EvalQuestionInput],
    description: str = "",
    client: Any | None = None,
) -> str:
    """Create or sync a LangSmith dataset with question, reference answer, category, and gold pages."""
    ls_client = _resolve_langsmith_client(settings, client)

    try:
        has_ds = ls_client.has_dataset(dataset_name=dataset_name)
    except Exception as exc:
        raise AppError(
            f"LangSmith rejected dataset access (check LANGSMITH_API_KEY and LANGSMITH_ENDPOINT): {exc}",
            code="langsmith_auth_error",
            status_code=502,
        ) from exc

    if has_ds:
        dataset = ls_client.read_dataset(dataset_name=dataset_name)
        existing_examples = list(ls_client.list_examples(dataset_id=dataset.id))
        existing_qids = {
            str((ex.metadata or {}).get("question_id") or "")
            for ex in existing_examples
        }
        missing = [q for q in questions if q.question_id not in existing_qids]
        if missing:
            ls_client.create_examples(
                inputs=[{"question": q.question} for q in missing],
                outputs=[{"reference_answer": q.reference_answer} for q in missing],
                metadata=[
                    {
                        "question_id": q.question_id,
                        "category": q.category,
                        "expected_pages": q.expected_pages,
                    }
                    for q in missing
                ],
                dataset_id=dataset.id,
            )
        return str(dataset.id)

    dataset = ls_client.create_dataset(
        dataset_name=dataset_name,
        description=description or f"Comparative RAG benchmark dataset ({len(questions)} questions)",
    )
    ls_client.create_examples(
        inputs=[{"question": q.question} for q in questions],
        outputs=[{"reference_answer": q.reference_answer} for q in questions],
        metadata=[
            {
                "question_id": q.question_id,
                "category": q.category,
                "expected_pages": q.expected_pages,
            }
            for q in questions
        ],
        dataset_id=dataset.id,
    )
    logger.info("Uploaded dataset=%s id=%s examples=%d", dataset_name, dataset.id, len(questions))
    return str(dataset.id)


def run_langsmith_experiment(
    *,
    settings: Settings,
    dataset_name: str,
    architecture: ArchitectureName,
    target_fn: Callable[[dict[str, Any]], dict[str, Any]],
    evaluators: Sequence[Callable[..., Any]],
    experiment_prefix: str,
    repetitions: int = 1,
    metadata: dict[str, Any] | None = None,
    client: Any | None = None,
    max_concurrency: int = 1,
) -> list[dict[str, Any]]:
    """Execute langsmith.evaluation.evaluate() for one architecture target across repetitions."""
    from langsmith.evaluation import evaluate

    ls_client = _resolve_langsmith_client(settings, client)
    results = evaluate(
        target_fn,
        data=dataset_name,
        evaluators=list(evaluators),
        experiment_prefix=experiment_prefix,
        description=f"Comparative RAG evaluation for {architecture}",
        metadata={**(metadata or {}), "architecture": architecture},
        num_repetitions=repetitions,
        max_concurrency=max_concurrency,
        client=ls_client,
        blocking=True,
        error_handling="log",
    )

    rows: list[dict[str, Any]] = []
    experiment_name = getattr(results, "experiment_name", experiment_prefix)
    for row in results:
        run_obj = row.get("run") if isinstance(row, dict) else getattr(row, "run", None)
        example_obj = row.get("example") if isinstance(row, dict) else getattr(row, "example", None)
        eval_res = (
            row.get("evaluation_results")
            if isinstance(row, dict)
            else getattr(row, "evaluation_results", None)
        )
        rows.append(
            {
                "experiment_name": str(experiment_name),
                "run": run_obj,
                "example": example_obj,
                "evaluation_results": eval_res,
            }
        )
    return rows
