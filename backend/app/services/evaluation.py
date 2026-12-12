"""Benchmark evaluation runner with 4 Groq LLM judges, page metrics, repetitions, and LangSmith."""

from collections import defaultdict
import logging
from pathlib import Path
import statistics
from typing import Any, Sequence
import uuid

from app.core.config import Settings
from app.db.database import Database
from app.db.repositories import (
    DocumentRepository,
    EvalRepository,
    IndexRecordRepository,
    QueryRepository,
)
from app.llm.groq_client import (
    GroqClient,
    UNTRUSTED_DATA_SYSTEM_INSTRUCTION,
    delimit_document_data,
)
from app.retrieval.answer_generator import AnswerGenerator
from app.retrieval.base import BaseRetriever
from app.schemas.models import (
    ArchitectureName,
    EvalQuestionInput,
    EvalRunDetailResponse,
    EvalScoreRecord,
)
from app.services.indexing import ALL_ARCHITECTURES
from app.services.langsmith_eval import ensure_langsmith_dataset, run_langsmith_experiment

logger = logging.getLogger(__name__)


def compute_citation_precision_recall(
    cited_pages: list[int],
    expected_pages: list[int],
) -> tuple[float, float]:
    """Compute exact 1-based page citation precision and recall."""
    cited_set = set(cited_pages)
    expected_set = set(expected_pages)
    if not expected_set:
        return (1.0 if not cited_set else 0.0, 1.0)
    if not cited_set:
        return (0.0, 0.0)
    hits = len(cited_set & expected_set)
    return (hits / len(cited_set), hits / len(expected_set))


def compute_page_retrieval_metrics(
    retrieved_pages: list[int],
    cited_pages: list[int],
    expected_pages: list[int],
) -> tuple[float, float, float, float]:
    """Compute page-level precision, recall, F1 (retrieved vs gold) and citation accuracy."""
    retrieved_set = set(retrieved_pages)
    cited_set = set(cited_pages)
    gold_set = set(expected_pages)

    if not gold_set:
        precision = 1.0 if not retrieved_set else 0.0
        recall = 1.0
        f1 = 1.0 if not retrieved_set else 0.0
        cit_acc = 1.0 if not cited_set else 0.0
        return precision, recall, f1, cit_acc

    if not retrieved_set:
        precision, recall, f1 = 0.0, 0.0, 0.0
    else:
        hits = len(retrieved_set & gold_set)
        precision = hits / len(retrieved_set)
        recall = hits / len(gold_set)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    if not cited_set:
        cit_acc = 0.0
    else:
        # Citation is accurate only if the cited page is both retrieved and a gold page
        valid_hits = len(cited_set & retrieved_set & gold_set)
        cit_acc = valid_hits / len(cited_set)

    return precision, recall, f1, cit_acc


def compute_storage_bytes(artifact_path: str | None) -> int:
    """Measure total persisted artifact storage size in bytes on disk."""
    if not artifact_path:
        return 0
    path = Path(artifact_path)
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        return int(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()))
    return 0


def _clamp_score(value: Any) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, num))


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_v = float(statistics.mean(values))
    std_v = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    return mean_v, std_v


class EvalService:
    """Executes comparative benchmark evaluations across selected RAG architectures."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        groq_client: GroqClient,
        retrievers: dict[ArchitectureName, BaseRetriever],
        answer_generator: AnswerGenerator,
        *,
        langsmith_client: Any | None = None,
    ) -> None:
        self._doc_repo = DocumentRepository(db)
        self._index_repo = IndexRecordRepository(db)
        self._query_repo = QueryRepository(db)
        self._eval_repo = EvalRepository(db)
        self._settings = settings
        self._groq = groq_client
        self._retrievers = retrievers
        self._generator = answer_generator
        self._langsmith_client = langsmith_client

    # ---- Four Separate LLM-as-a-Judge Evaluators (temp=0, judge_model, JSON [0,1]) ----

    def evaluate_answer_correctness(
        self,
        *,
        question: str,
        reference_answer: str,
        generated_answer: str,
    ) -> tuple[float, str]:
        """Judge 1: Factual alignment of Generated Answer against Reference Answer in [0, 1]."""
        prompt = (
            f"Question: {question}\n"
            f"Reference Answer: {reference_answer}\n"
            f"Generated Answer: {generated_answer}\n\n"
            "Evaluate Answer Correctness on a continuous scale from 0.0 to 1.0:\n"
            "- 1.0: Completely accurate and captures all key facts from the reference answer.\n"
            "- 0.5: Partially correct or missing important details.\n"
            "- 0.0: Incorrect, contradicts the reference answer, or fails to answer.\n"
            'Return ONLY JSON: {"score": float, "reasoning": str}.'
        )
        resp = self._groq.judge_json(
            messages=[
                {
                    "role": "system",
                    "content": f"You are an impartial Answer Correctness judge. {UNTRUSTED_DATA_SYSTEM_INSTRUCTION}",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        data = resp.parsed_json or {}
        score_raw = data.get("score") if "score" in data else data.get("correctness")
        return _clamp_score(score_raw), str(data.get("reasoning") or "")

    def evaluate_answer_relevance(
        self,
        *,
        question: str,
        generated_answer: str,
    ) -> tuple[float, str]:
        """Judge 2: Directness and relevance of Generated Answer to the Question in [0, 1]."""
        prompt = (
            f"Question: {question}\n"
            f"Generated Answer: {generated_answer}\n\n"
            "Evaluate Answer Relevance on a continuous scale from 0.0 to 1.0:\n"
            "- 1.0: Directly, clearly, and completely addresses what the question asks.\n"
            "- 0.5: Partially addresses the question or includes substantial off-topic content.\n"
            "- 0.0: Irrelevant or fails to address the question.\n"
            'Return ONLY JSON: {"score": float, "reasoning": str}.'
        )
        resp = self._groq.judge_json(
            messages=[
                {
                    "role": "system",
                    "content": f"You are an impartial Answer Relevance judge. {UNTRUSTED_DATA_SYSTEM_INSTRUCTION}",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        data = resp.parsed_json or {}
        score_raw = data.get("score") if "score" in data else data.get("relevance")
        return _clamp_score(score_raw), str(data.get("reasoning") or "")

    def evaluate_groundedness(
        self,
        *,
        generated_answer: str,
        context_text: str,
    ) -> tuple[float, str]:
        """Judge 3: Groundedness/faithfulness of Generated Answer solely in Retrieved Context in [0, 1]."""
        prompt = (
            f"Generated Answer: {generated_answer}\n\n"
            f"Retrieved Context:\n{delimit_document_data(context_text, label='DOCUMENT_DATA')}\n\n"
            "Evaluate Groundedness (Faithfulness) on a continuous scale from 0.0 to 1.0:\n"
            "- 1.0: Every factual claim and page citation in the Generated Answer is directly supported by the Retrieved Context (or the answer honestly admits insufficient context).\n"
            "- 0.5: Some claims are supported while others extrapolate beyond the context.\n"
            "- 0.0: Contains fabricated facts or claims contradicted by the Retrieved Context.\n"
            'Return ONLY JSON: {"score": float, "reasoning": str}.'
        )
        resp = self._groq.judge_json(
            messages=[
                {
                    "role": "system",
                    "content": f"You are a strict Groundedness judge. {UNTRUSTED_DATA_SYSTEM_INSTRUCTION}",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        data = resp.parsed_json or {}
        score_raw = data.get("score") if "score" in data else data.get("faithfulness")
        return _clamp_score(score_raw), str(data.get("reasoning") or "")

    def evaluate_retrieval_relevance(
        self,
        *,
        question: str,
        context_text: str,
    ) -> tuple[float, str]:
        """Judge 4: Relevance of Retrieved Context to answering the Question in [0, 1]."""
        prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Context:\n{delimit_document_data(context_text, label='DOCUMENT_DATA')}\n\n"
            "Evaluate Retrieval Relevance on a continuous scale from 0.0 to 1.0:\n"
            "- 1.0: Retrieved Context contains the exact passages needed to answer the question.\n"
            "- 0.5: Retrieved Context is partially relevant or noisy.\n"
            "- 0.0: Retrieved Context does not contain information useful for answering the question.\n"
            'Return ONLY JSON: {"score": float, "reasoning": str}.'
        )
        resp = self._groq.judge_json(
            messages=[
                {
                    "role": "system",
                    "content": f"You are an impartial Retrieval Relevance judge. {UNTRUSTED_DATA_SYSTEM_INSTRUCTION}",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        data = resp.parsed_json or {}
        score_raw = data.get("score") if "score" in data else data.get("context_relevance")
        return _clamp_score(score_raw), str(data.get("reasoning") or "")

    def _run_four_judges(
        self,
        *,
        question: str,
        reference_answer: str,
        generated_answer: str,
        context_text: str,
    ) -> tuple[float, float, float, float, str]:
        """Run all four separate LLM-as-a-judge evaluators."""
        correctness, r_corr = self.evaluate_answer_correctness(
            question=question,
            reference_answer=reference_answer,
            generated_answer=generated_answer,
        )
        relevance, r_rel = self.evaluate_answer_relevance(
            question=question,
            generated_answer=generated_answer,
        )
        faithfulness, r_faith = self.evaluate_groundedness(
            generated_answer=generated_answer,
            context_text=context_text,
        )
        retrieval_rel, r_ret = self.evaluate_retrieval_relevance(
            question=question,
            context_text=context_text,
        )
        combined_reasoning = (
            f"Correctness ({correctness:.2f}): {r_corr} | "
            f"Relevance ({relevance:.2f}): {r_rel} | "
            f"Groundedness ({faithfulness:.2f}): {r_faith} | "
            f"Retrieval ({retrieval_rel:.2f}): {r_ret}"
        )
        return correctness, relevance, faithfulness, retrieval_rel, combined_reasoning

    def _execute_single_target(
        self,
        *,
        document_id: str,
        max_page: int,
        query_id: str,
        arch: ArchitectureName,
        question_text: str,
        indexing_time_ms: float | None,
        storage_bytes: int,
    ) -> dict[str, Any]:
        """Run retrieval + generation for one target question and persist Query/Answer/Contexts."""
        retriever = self._retrievers[arch]
        retrieval = retriever.retrieve(document_id, question_text)
        generated = self._generator.generate_answer(
            query=question_text,
            retrieval=retrieval,
            max_page=max_page,
        )
        prompt_tokens = generated.prompt_tokens + retrieval.token_usage.prompt_tokens
        completion_tokens = generated.completion_tokens + retrieval.token_usage.completion_tokens
        total_tokens = generated.total_tokens + retrieval.token_usage.total_tokens
        total_latency = retrieval.retrieval_time_ms + generated.generation_time_ms

        answer = self._query_repo.create_answer(
            query_id=query_id,
            architecture=arch,
            status="success",
            answer_text=generated.answer_text,
            cited_pages=generated.cited_pages,
            retrieval_time_ms=retrieval.retrieval_time_ms,
            generation_time_ms=generated.generation_time_ms,
            total_time_ms=total_latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            context_tokens=retrieval.context_tokens,
            model_name=generated.model_name,
            metadata={
                "retrieved_pages": retrieval.pages,
                "retrieval_tokens": retrieval.token_usage.total_tokens,
                "generation_tokens": generated.total_tokens,
            },
            context_items=[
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
            ],
        )

        context_joined = "\n\n".join(c.text for c in retrieval.contexts)
        return {
            "answer_id": answer.id,
            "answer": generated.answer_text,
            "cited_pages": generated.cited_pages,
            "retrieved_pages": retrieval.pages,
            "context_text": context_joined,
            "retrieval_latency_ms": retrieval.retrieval_time_ms,
            "generation_latency_ms": generated.generation_time_ms,
            "total_latency_ms": total_latency,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "indexing_time_ms": indexing_time_ms,
            "storage_bytes": storage_bytes,
        }

    def _build_langsmith_evaluators(self):
        """Construct LangSmith evaluator callables matching our 4 LLM judges + page/operational metrics."""

        def ls_correctness(run, example):
            out = getattr(run, "outputs", None) or {}
            inp = getattr(example, "inputs", None) or {}
            ref = getattr(example, "outputs", None) or {}
            score, reason = self.evaluate_answer_correctness(
                question=str(inp.get("question", "")),
                reference_answer=str(ref.get("reference_answer", "")),
                generated_answer=str(out.get("answer", "")),
            )
            return {"key": "answer_correctness", "score": score, "comment": reason}

        def ls_relevance(run, example):
            out = getattr(run, "outputs", None) or {}
            inp = getattr(example, "inputs", None) or {}
            score, reason = self.evaluate_answer_relevance(
                question=str(inp.get("question", "")),
                generated_answer=str(out.get("answer", "")),
            )
            return {"key": "answer_relevance", "score": score, "comment": reason}

        def ls_groundedness(run, _example):
            out = getattr(run, "outputs", None) or {}
            score, reason = self.evaluate_groundedness(
                generated_answer=str(out.get("answer", "")),
                context_text=str(out.get("context_text", "")),
            )
            return {"key": "groundedness", "score": score, "comment": reason}

        def ls_retrieval_relevance(run, example):
            out = getattr(run, "outputs", None) or {}
            inp = getattr(example, "inputs", None) or {}
            score, reason = self.evaluate_retrieval_relevance(
                question=str(inp.get("question", "")),
                context_text=str(out.get("context_text", "")),
            )
            return {"key": "retrieval_relevance", "score": score, "comment": reason}

        def ls_page_metrics(run, example):
            out = getattr(run, "outputs", None) or {}
            meta = getattr(example, "metadata", None) or {}
            prec, rec, f1, cit_acc = compute_page_retrieval_metrics(
                list(out.get("retrieved_pages") or []),
                list(out.get("cited_pages") or []),
                list(meta.get("expected_pages") or []),
            )
            return {
                "results": [
                    {"key": "page_precision", "score": prec},
                    {"key": "page_recall", "score": rec},
                    {"key": "page_f1", "score": f1},
                    {"key": "citation_accuracy", "score": cit_acc},
                ]
            }

        return [ls_correctness, ls_relevance, ls_groundedness, ls_retrieval_relevance, ls_page_metrics]

    def run_evaluation(
        self,
        *,
        document_id: str,
        dataset_name: str,
        questions: Sequence[EvalQuestionInput],
        architectures: Sequence[ArchitectureName] | None = None,
        repetitions: int = 1,
        use_langsmith: bool = False,
    ) -> EvalRunDetailResponse:
        """Run benchmark questions across architectures & repetitions, storing LangSmith + SQLite scores."""
        doc = self._doc_repo.get_document(document_id)
        targets = list(architectures or ALL_ARCHITECTURES)
        group_id = str(uuid.uuid4())
        prefix = f"{self._settings.langsmith_project}-{dataset_name}" if use_langsmith else None

        # Gather real indexing time & artifact storage size per architecture
        index_meta_by_arch: dict[ArchitectureName, tuple[float | None, int]] = {}
        for arch in targets:
            rec = self._index_repo.get_index(document_id, arch)
            index_meta_by_arch[arch] = (
                rec.build_time_ms if rec else None,
                compute_storage_bytes(rec.artifact_path if rec else None),
            )

        ls_dataset_id: str | None = None
        if use_langsmith:
            ls_dataset_id = ensure_langsmith_dataset(
                settings=self._settings,
                dataset_name=dataset_name,
                questions=questions,
                client=self._langsmith_client,
            )

        eval_run = self._eval_repo.create_eval_run(
            document_id=document_id,
            dataset_name=dataset_name,
            architectures=targets,
            judge_model=self._settings.groq_judge_model,
            generation_model=self._settings.groq_generation_model,
            question_count=len(questions),
            repetitions=repetitions,
            experiment_group_id=group_id,
            langsmith_dataset_id=ls_dataset_id,
            langsmith_experiment_prefix=prefix,
        )
        self._eval_repo.update_eval_run(
            eval_run.id,
            status="running",
            langsmith_dataset_id=ls_dataset_id,
        )

        scores: list[EvalScoreRecord] = []
        q_by_text = {q.question: q for q in questions}
        q_by_id = {q.question_id: q for q in questions}

        if use_langsmith:
            ls_evaluators = self._build_langsmith_evaluators()
            for arch in targets:
                if arch not in self._retrievers:
                    for rep in range(1, repetitions + 1):
                        for q in questions:
                            scores.append(
                                self._eval_repo.create_eval_score(
                                    eval_run_id=eval_run.id,
                                    question_id=q.question_id,
                                    category=q.category,
                                    repetition=rep,
                                    question_text=q.question,
                                    reference_answer=q.reference_answer,
                                    expected_pages=q.expected_pages,
                                    architecture=arch,
                                    status="failed",
                                    error_message=f"Retriever '{arch}' is not configured",
                                )
                            )
                    continue

                idx_ms, stor_bytes = index_meta_by_arch[arch]

                def _make_target(target_arch: ArchitectureName, t_idx_ms: float | None, t_stor: int):
                    def _target(inputs: dict[str, Any]) -> dict[str, Any]:
                        q_text = str(inputs.get("question") or "")
                        query_rec = self._query_repo.create_query(
                            document_id=document_id,
                            query_text=q_text,
                            mode="benchmark",
                        )
                        return self._execute_single_target(
                            document_id=document_id,
                            max_page=doc.page_count,
                            query_id=query_rec.id,
                            arch=target_arch,
                            question_text=q_text,
                            indexing_time_ms=t_idx_ms,
                            storage_bytes=t_stor,
                        )

                    return _target

                exp_rows = run_langsmith_experiment(
                    settings=self._settings,
                    dataset_name=dataset_name,
                    architecture=arch,
                    target_fn=_make_target(arch, idx_ms, stor_bytes),
                    evaluators=ls_evaluators,
                    experiment_prefix=f"{prefix}-{arch}",
                    repetitions=repetitions,
                    metadata={"document_id": document_id, "eval_run_id": eval_run.id},
                    client=self._langsmith_client,
                    max_concurrency=1,
                )

                rep_counter: dict[str, int] = defaultdict(int)
                for row in exp_rows:
                    run_obj = row["run"]
                    example_obj = row["example"]
                    eval_res = row["evaluation_results"] or {}
                    ex_meta = getattr(example_obj, "metadata", None) or {}
                    ex_inp = getattr(example_obj, "inputs", None) or {}
                    q_id = str(ex_meta.get("question_id") or "")
                    q_text = str(ex_inp.get("question") or "")
                    q_item = q_by_id.get(q_id) or q_by_text.get(q_text)
                    if q_item is None:
                        continue

                    rep_counter[q_item.question_id] += 1
                    rep_idx = rep_counter[q_item.question_id]
                    run_err = getattr(run_obj, "error", None)
                    out = getattr(run_obj, "outputs", None) or {}
                    ls_run_id = str(getattr(run_obj, "id", "") or "") or None
                    exp_name = row.get("experiment_name")

                    if run_err or not out:
                        scores.append(
                            self._eval_repo.create_eval_score(
                                eval_run_id=eval_run.id,
                                question_id=q_item.question_id,
                                category=q_item.category,
                                repetition=rep_idx,
                                question_text=q_item.question,
                                reference_answer=q_item.reference_answer,
                                expected_pages=q_item.expected_pages,
                                architecture=arch,
                                status="failed",
                                indexing_time_ms=idx_ms,
                                storage_bytes=stor_bytes,
                                langsmith_experiment_name=exp_name,
                                langsmith_run_id=ls_run_id,
                                error_message=str(run_err or "Target produced empty output"),
                            )
                        )
                        continue

                    res_list = (
                        eval_res.get("results", [])
                        if isinstance(eval_res, dict)
                        else getattr(eval_res, "results", [])
                    )
                    by_key = {getattr(r, "key", None) or r.get("key"): r for r in res_list}

                    def _metric(k: str) -> float:
                        item = by_key.get(k)
                        if item is None:
                            return 0.0
                        val = getattr(item, "score", None) if not isinstance(item, dict) else item.get("score")
                        return _clamp_score(val)

                    comments = [
                        f"{k}: {getattr(by_key[k], 'comment', '') or ''}"
                        for k in ("answer_correctness", "answer_relevance", "groundedness", "retrieval_relevance")
                        if k in by_key and getattr(by_key[k], "comment", None)
                    ]

                    scores.append(
                        self._eval_repo.create_eval_score(
                            eval_run_id=eval_run.id,
                            question_id=q_item.question_id,
                            category=q_item.category,
                            repetition=rep_idx,
                            question_text=q_item.question,
                            reference_answer=q_item.reference_answer,
                            expected_pages=q_item.expected_pages,
                            architecture=arch,
                            answer_id=out.get("answer_id"),
                            status="success",
                            correctness_score=_metric("answer_correctness"),
                            relevance_score=_metric("answer_relevance"),
                            faithfulness_score=_metric("groundedness"),
                            context_relevance=_metric("retrieval_relevance"),
                            citation_precision=_metric("page_precision"),
                            citation_recall=_metric("page_recall"),
                            page_f1=_metric("page_f1"),
                            citation_accuracy=_metric("citation_accuracy"),
                            retrieval_latency_ms=out.get("retrieval_latency_ms"),
                            latency_ms=out.get("total_latency_ms"),
                            prompt_tokens=out.get("prompt_tokens"),
                            completion_tokens=out.get("completion_tokens"),
                            total_tokens=out.get("total_tokens"),
                            indexing_time_ms=idx_ms,
                            storage_bytes=stor_bytes,
                            judge_reasoning=" | ".join(comments),
                            langsmith_experiment_name=exp_name,
                            langsmith_run_id=ls_run_id,
                        )
                    )
        else:
            for rep in range(1, repetitions + 1):
                for q in questions:
                    query_rec = self._query_repo.create_query(
                        document_id=document_id,
                        query_text=q.question,
                        mode="benchmark",
                    )
                    for arch in targets:
                        idx_ms, stor_bytes = index_meta_by_arch[arch]
                        if arch not in self._retrievers:
                            scores.append(
                                self._eval_repo.create_eval_score(
                                    eval_run_id=eval_run.id,
                                    question_id=q.question_id,
                                    category=q.category,
                                    repetition=rep,
                                    question_text=q.question,
                                    reference_answer=q.reference_answer,
                                    expected_pages=q.expected_pages,
                                    architecture=arch,
                                    status="failed",
                                    error_message=f"Retriever '{arch}' is not configured",
                                )
                            )
                            continue

                        try:
                            out = self._execute_single_target(
                                document_id=document_id,
                                max_page=doc.page_count,
                                query_id=query_rec.id,
                                arch=arch,
                                question_text=q.question,
                                indexing_time_ms=idx_ms,
                                storage_bytes=stor_bytes,
                            )
                            correctness, relevance, faithfulness, retrieval_rel, reasoning = (
                                self._run_four_judges(
                                    question=q.question,
                                    reference_answer=q.reference_answer,
                                    generated_answer=str(out["answer"]),
                                    context_text=str(out["context_text"]),
                                )
                            )
                            p_prec, p_rec, p_f1, cit_acc = compute_page_retrieval_metrics(
                                list(out["retrieved_pages"]),
                                list(out["cited_pages"]),
                                q.expected_pages,
                            )

                            scores.append(
                                self._eval_repo.create_eval_score(
                                    eval_run_id=eval_run.id,
                                    question_id=q.question_id,
                                    category=q.category,
                                    repetition=rep,
                                    question_text=q.question,
                                    reference_answer=q.reference_answer,
                                    expected_pages=q.expected_pages,
                                    architecture=arch,
                                    answer_id=str(out["answer_id"]),
                                    status="success",
                                    correctness_score=correctness,
                                    relevance_score=relevance,
                                    faithfulness_score=faithfulness,
                                    context_relevance=retrieval_rel,
                                    citation_precision=p_prec,
                                    citation_recall=p_rec,
                                    page_f1=p_f1,
                                    citation_accuracy=cit_acc,
                                    retrieval_latency_ms=float(out["retrieval_latency_ms"]),
                                    latency_ms=float(out["total_latency_ms"]),
                                    prompt_tokens=int(out["prompt_tokens"]),
                                    completion_tokens=int(out["completion_tokens"]),
                                    total_tokens=int(out["total_tokens"]),
                                    indexing_time_ms=idx_ms,
                                    storage_bytes=stor_bytes,
                                    judge_reasoning=reasoning,
                                )
                            )
                        except Exception as exc:
                            logger.exception(
                                "Eval failed run_id=%s rep=%d q=%s arch=%s",
                                eval_run.id,
                                rep,
                                q.question_id,
                                arch,
                            )
                            scores.append(
                                self._eval_repo.create_eval_score(
                                    eval_run_id=eval_run.id,
                                    question_id=q.question_id,
                                    category=q.category,
                                    repetition=rep,
                                    question_text=q.question,
                                    reference_answer=q.reference_answer,
                                    expected_pages=q.expected_pages,
                                    architecture=arch,
                                    status="failed",
                                    indexing_time_ms=idx_ms,
                                    storage_bytes=stor_bytes,
                                    error_message=str(exc),
                                )
                            )

        summary = self._compute_run_summary(targets, scores)
        final_status = "completed" if any(s.status == "success" for s in scores) else "failed"
        updated_run = self._eval_repo.update_eval_run(
            eval_run.id,
            status=final_status,
            summary=summary,
            langsmith_dataset_id=ls_dataset_id,
            completed=True,
        )
        return EvalRunDetailResponse(run=updated_run, scores=scores)

    @staticmethod
    def _compute_run_summary(
        architectures: Sequence[ArchitectureName],
        scores: list[EvalScoreRecord],
    ) -> dict[str, Any]:
        """Compute mean and std dev across all metrics and categories for each architecture."""
        summary: dict[str, Any] = {}
        for arch in architectures:
            arch_scores = [s for s in scores if s.architecture == arch and s.status == "success"]
            failed_count = len([s for s in scores if s.architecture == arch and s.status == "failed"])

            def _stats(attr: str) -> tuple[float | None, float | None]:
                vals = [float(getattr(s, attr)) for s in arch_scores if getattr(s, attr) is not None]
                return _mean_std(vals)

            corr_m, corr_s = _stats("correctness_score")
            rel_m, rel_s = _stats("relevance_score")
            faith_m, faith_s = _stats("faithfulness_score")
            cret_m, cret_s = _stats("context_relevance")
            prec_m, prec_s = _stats("citation_precision")
            rec_m, rec_s = _stats("citation_recall")
            f1_m, f1_s = _stats("page_f1")
            cacc_m, cacc_s = _stats("citation_accuracy")
            rlat_m, rlat_s = _stats("retrieval_latency_ms")
            lat_m, lat_s = _stats("latency_ms")
            tok_m, tok_s = _stats("total_tokens")

            # Per-category summary
            categories_map: dict[str, list[EvalScoreRecord]] = defaultdict(list)
            for s in arch_scores:
                categories_map[s.category or "General"].append(s)

            category_summary: dict[str, Any] = {}
            for cat_name, cat_rows in sorted(categories_map.items()):
                def _cat_stats(attr: str) -> dict[str, float | None]:
                    vals = [float(getattr(r, attr)) for r in cat_rows if getattr(r, attr) is not None]
                    m, sd = _mean_std(vals)
                    return {"mean": m, "std": sd}

                category_summary[cat_name] = {
                    "count": len(cat_rows),
                    "correctness": _cat_stats("correctness_score"),
                    "relevance": _cat_stats("relevance_score"),
                    "faithfulness": _cat_stats("faithfulness_score"),
                    "retrieval_relevance": _cat_stats("context_relevance"),
                    "page_precision": _cat_stats("citation_precision"),
                    "page_recall": _cat_stats("citation_recall"),
                    "page_f1": _cat_stats("page_f1"),
                    "citation_accuracy": _cat_stats("citation_accuracy"),
                    "latency_ms": _cat_stats("latency_ms"),
                    "total_tokens": _cat_stats("total_tokens"),
                }

            summary[arch] = {
                "completed_questions": len(arch_scores),
                "failed_questions": failed_count,
                "avg_correctness": corr_m,
                "std_correctness": corr_s,
                "avg_relevance": rel_m,
                "std_relevance": rel_s,
                "avg_faithfulness": faith_m,
                "std_faithfulness": faith_s,
                "avg_context_relevance": cret_m,
                "std_context_relevance": cret_s,
                "avg_citation_precision": prec_m,
                "std_citation_precision": prec_s,
                "avg_citation_recall": rec_m,
                "std_citation_recall": rec_s,
                "avg_page_f1": f1_m,
                "std_page_f1": f1_s,
                "avg_citation_accuracy": cacc_m,
                "std_citation_accuracy": cacc_s,
                "avg_retrieval_latency_ms": rlat_m,
                "std_retrieval_latency_ms": rlat_s,
                "avg_latency_ms": lat_m,
                "std_latency_ms": lat_s,
                "avg_total_tokens": tok_m,
                "std_total_tokens": tok_s,
                "categories": category_summary,
            }
        return summary
