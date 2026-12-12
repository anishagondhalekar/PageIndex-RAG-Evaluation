"""Real SQLite-backed dashboard metrics aggregation service with category & std-dev analytics."""

from collections import defaultdict
import statistics
from typing import Any

from app.db.database import Database
from app.db.repositories import EvalRepository
from app.schemas.models import (
    ArchitectureMetricsSummary,
    ArchitectureName,
    CategoryArchitectureMetrics,
    DashboardMetricsResponse,
    MetricStats,
)
from app.services.evaluation import compute_storage_bytes
from app.services.indexing import ALL_ARCHITECTURES


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean_v = float(statistics.mean(values))
    std_v = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    return mean_v, std_v


def _metric_stats(values: list[float]) -> MetricStats:
    m, s = _mean_std(values)
    return MetricStats(mean=m, std=s, count=len(values))


class DashboardService:
    """Computes aggregated runtime, operational, and evaluation metrics directly from SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db
        self._eval_repo = EvalRepository(db)

    def get_metrics(
        self,
        *,
        document_id: str | None = None,
        eval_run_id: str | None = None,
    ) -> DashboardMetricsResponse:
        """Compute live summary metrics across documents, queries, indexes, and eval scores."""
        with self._db.connection() as conn:
            total_docs = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            if document_id:
                total_queries = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM queries WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()[0]
                )
                total_eval_runs = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM eval_runs WHERE document_id = ?",
                        (document_id,),
                    ).fetchone()[0]
                )
            else:
                total_queries = int(conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0])
                total_eval_runs = int(conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0])

            ans_sql = """
                SELECT
                    a.architecture,
                    COUNT(*) AS query_count,
                    SUM(CASE WHEN a.status = 'success' THEN 1 ELSE 0 END) AS success_count,
                    SUM(CASE WHEN a.status = 'failed' THEN 1 ELSE 0 END) AS failure_count,
                    AVG(CASE WHEN a.status = 'success' THEN a.retrieval_time_ms END) AS avg_retrieval_ms,
                    AVG(CASE WHEN a.status = 'success' THEN a.generation_time_ms END) AS avg_generation_ms,
                    AVG(CASE WHEN a.status = 'success' THEN a.total_time_ms END) AS avg_total_ms,
                    AVG(CASE WHEN a.status = 'success' THEN a.prompt_tokens END) AS avg_prompt_tokens,
                    AVG(CASE WHEN a.status = 'success' THEN a.completion_tokens END) AS avg_completion_tokens,
                    AVG(CASE WHEN a.status = 'success' THEN a.total_tokens END) AS avg_total_tokens
                FROM answers a
                JOIN queries q ON q.id = a.query_id
            """
            ans_params: list[Any] = []
            if document_id:
                ans_sql += " WHERE q.document_id = ?"
                ans_params.append(document_id)
            ans_sql += " GROUP BY a.architecture"
            answer_rows = conn.execute(ans_sql, ans_params).fetchall()

            # Index records for indexing latency & storage bytes
            idx_sql = "SELECT architecture, build_time_ms, artifact_path FROM index_records WHERE status = 'completed'"
            idx_params: list[Any] = []
            if document_id:
                idx_sql += " AND document_id = ?"
                idx_params.append(document_id)
            index_rows = conn.execute(idx_sql, idx_params).fetchall()

            # Eval scores with optional document_id & eval_run_id filters
            score_sql = """
                SELECT es.*
                FROM eval_scores es
                JOIN eval_runs er ON er.id = es.eval_run_id
                WHERE 1=1
            """
            score_params: list[Any] = []
            if document_id:
                score_sql += " AND er.document_id = ?"
                score_params.append(document_id)
            if eval_run_id:
                score_sql += " AND es.eval_run_id = ?"
                score_params.append(eval_run_id)
            score_sql += " ORDER BY es.created_at ASC"
            raw_score_rows = conn.execute(score_sql, score_params).fetchall()

        scores = [self._eval_repo._row_to_score(r) for r in raw_score_rows]
        ans_by_arch = {r["architecture"]: r for r in answer_rows}

        idx_times_by_arch: dict[str, list[float]] = defaultdict(list)
        idx_bytes_by_arch: dict[str, list[float]] = defaultdict(list)
        for ir in index_rows:
            arch = str(ir["architecture"])
            if ir["build_time_ms"] is not None:
                idx_times_by_arch[arch].append(float(ir["build_time_ms"]))
            size_b = compute_storage_bytes(ir["artifact_path"])
            if size_b > 0:
                idx_bytes_by_arch[arch].append(float(size_b))

        summaries: list[ArchitectureMetricsSummary] = []
        for arch in ALL_ARCHITECTURES:
            a = ans_by_arch.get(arch)
            arch_all_scores = [s for s in scores if s.architecture == arch]
            arch_ok = [s for s in arch_all_scores if s.status == "success"]
            arch_fail_count = len([s for s in arch_all_scores if s.status == "failed"])

            def _vals(attr: str) -> list[float]:
                return [float(getattr(s, attr)) for s in arch_ok if getattr(s, attr) is not None]

            corr_m, corr_s = _mean_std(_vals("correctness_score"))
            rel_m, rel_s = _mean_std(_vals("relevance_score"))
            faith_m, faith_s = _mean_std(_vals("faithfulness_score"))
            cret_m, cret_s = _mean_std(_vals("context_relevance"))
            prec_m, prec_s = _mean_std(_vals("citation_precision"))
            rec_m, rec_s = _mean_std(_vals("citation_recall"))
            f1_m, f1_s = _mean_std(_vals("page_f1"))
            cacc_m, cacc_s = _mean_std(_vals("citation_accuracy"))
            rlat_m, rlat_s = _mean_std(_vals("retrieval_latency_ms"))
            lat_m, lat_s = _mean_std(_vals("latency_ms"))
            ptok_m, _ = _mean_std(_vals("prompt_tokens"))
            ctok_m, _ = _mean_std(_vals("completion_tokens"))
            ttok_m, _ = _mean_std(_vals("total_tokens"))

            eval_idx_times = _vals("indexing_time_ms")
            eval_stor_bytes = _vals("storage_bytes")
            avg_idx_ms, _ = _mean_std(eval_idx_times or idx_times_by_arch[arch])
            avg_stor_b, _ = _mean_std(eval_stor_bytes or idx_bytes_by_arch[arch])

            summaries.append(
                ArchitectureMetricsSummary(
                    architecture=arch,
                    query_count=int(a["query_count"]) if a else 0,
                    success_count=int(a["success_count"] or 0) if a else 0,
                    failure_count=int(a["failure_count"] or 0) if a else 0,
                    avg_retrieval_time_ms=a["avg_retrieval_ms"] if a else None,
                    avg_generation_time_ms=a["avg_generation_ms"] if a else None,
                    avg_total_time_ms=a["avg_total_ms"] if a else None,
                    avg_prompt_tokens=a["avg_prompt_tokens"] if a else None,
                    avg_completion_tokens=a["avg_completion_tokens"] if a else None,
                    avg_total_tokens=a["avg_total_tokens"] if a else None,
                    avg_indexing_time_ms=avg_idx_ms,
                    avg_storage_bytes=avg_stor_b,
                    eval_count=len(arch_all_scores),
                    eval_success_count=len(arch_ok),
                    eval_failure_count=arch_fail_count,
                    avg_correctness=corr_m,
                    std_correctness=corr_s,
                    avg_relevance=rel_m,
                    std_relevance=rel_s,
                    avg_faithfulness=faith_m,
                    std_faithfulness=faith_s,
                    avg_context_relevance=cret_m,
                    std_context_relevance=cret_s,
                    avg_citation_precision=prec_m,
                    std_citation_precision=prec_s,
                    avg_citation_recall=rec_m,
                    std_citation_recall=rec_s,
                    avg_page_f1=f1_m,
                    std_page_f1=f1_s,
                    avg_citation_accuracy=cacc_m,
                    std_citation_accuracy=cacc_s,
                    avg_eval_retrieval_latency_ms=rlat_m,
                    std_eval_retrieval_latency_ms=rlat_s,
                    avg_eval_latency_ms=lat_m,
                    std_eval_latency_ms=lat_s,
                    avg_eval_prompt_tokens=ptok_m,
                    avg_eval_completion_tokens=ctok_m,
                    avg_eval_total_tokens=ttok_m,
                )
            )

        # Category-wise breakdown across all architectures
        cat_groups: dict[tuple[str, ArchitectureName], list] = defaultdict(list)
        for s in scores:
            if s.status == "success":
                cat_groups[(s.category or "General", s.architecture)].append(s)

        categories: list[CategoryArchitectureMetrics] = []
        for (cat_name, arch) in sorted(cat_groups.keys(), key=lambda x: (x[0], ALL_ARCHITECTURES.index(x[1]))):
            rows = cat_groups[(cat_name, arch)]

            def _cvals(attr: str) -> list[float]:
                return [float(getattr(r, attr)) for r in rows if getattr(r, attr) is not None]

            categories.append(
                CategoryArchitectureMetrics(
                    category=cat_name,
                    architecture=arch,
                    sample_count=len(rows),
                    correctness=_metric_stats(_cvals("correctness_score")),
                    relevance=_metric_stats(_cvals("relevance_score")),
                    faithfulness=_metric_stats(_cvals("faithfulness_score")),
                    context_relevance=_metric_stats(_cvals("context_relevance")),
                    citation_precision=_metric_stats(_cvals("citation_precision")),
                    citation_recall=_metric_stats(_cvals("citation_recall")),
                    page_f1=_metric_stats(_cvals("page_f1")),
                    citation_accuracy=_metric_stats(_cvals("citation_accuracy")),
                    retrieval_latency_ms=_metric_stats(_cvals("retrieval_latency_ms")),
                    total_latency_ms=_metric_stats(_cvals("latency_ms")),
                    total_tokens=_metric_stats(_cvals("total_tokens")),
                )
            )

        # Real failure / low-scoring cases from SQLite
        failure_examples = [
            s
            for s in scores
            if s.status == "failed"
            or (s.correctness_score is not None and s.correctness_score < 0.5)
            or (s.faithfulness_score is not None and s.faithfulness_score < 0.5)
        ][:18]

        return DashboardMetricsResponse(
            total_documents=total_docs,
            total_queries=total_queries,
            total_eval_runs=total_eval_runs,
            filtered_document_id=document_id,
            filtered_eval_run_id=eval_run_id,
            architectures=summaries,
            categories=categories,
            failure_examples=failure_examples,
        )
