"""Pydantic v2 domain and API schemas."""

from typing import Any, Literal
from pydantic import BaseModel, Field

ArchitectureName = Literal["vector", "hierarchical", "pageindex"]
QueryMode = Literal["single", "compare", "benchmark"]
IndexStatus = Literal["queued", "processing", "completed", "failed"]


class PageContent(BaseModel):
    """Single extracted PDF page using 1-based page numbering."""

    page_number: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)


class DocumentRecord(BaseModel):
    """Persisted document metadata."""

    id: str
    original_filename: str
    stored_filename: str
    storage_path: str
    sha256: str
    file_size_bytes: int = Field(gt=0)
    page_count: int = Field(ge=1)
    status: Literal["uploaded", "indexed", "failed"] = "uploaded"
    error_message: str | None = None
    created_at: str


class DocumentResponse(BaseModel):
    """Public document metadata returned by API endpoints (omits server filesystem paths)."""

    id: str
    original_filename: str
    sha256: str
    file_size_bytes: int
    page_count: int
    status: Literal["uploaded", "indexed", "failed"]
    error_message: str | None = None
    created_at: str


class IndexTriggerRequest(BaseModel):
    """Optional request body for triggering per-architecture document indexing."""

    architectures: list[ArchitectureName] | None = None
    background: bool = True


class IndexRecord(BaseModel):
    """Persisted index build state for one document and architecture."""

    id: str
    document_id: str
    architecture: ArchitectureName
    status: IndexStatus
    artifact_path: str | None = None
    external_doc_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    build_time_ms: float | None = None
    error_message: str | None = None
    created_at: str
    updated_at: str


class QueryRecord(BaseModel):
    """Persisted user or benchmark query."""

    id: str
    document_id: str
    query_text: str
    mode: QueryMode
    created_at: str


class AnswerRecord(BaseModel):
    """Persisted answer produced by one architecture for a query."""

    id: str
    query_id: str
    architecture: ArchitectureName
    status: Literal["success", "failed"]
    answer_text: str | None = None
    cited_pages: list[int] = Field(default_factory=list)
    retrieval_time_ms: float | None = None
    generation_time_ms: float | None = None
    total_time_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    context_tokens: int | None = None
    model_name: str | None = None
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class ContextItemRecord(BaseModel):
    """Persisted retrieved context item linked to an answer."""

    id: str
    answer_id: str
    rank: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    title: str | None = None
    node_id: str | None = None
    score: float | None = None
    text: str
    token_count: int = Field(ge=0)


class EvalRunRecord(BaseModel):
    """Persisted benchmark evaluation run."""

    id: str
    document_id: str
    dataset_name: str
    architectures: list[ArchitectureName]
    judge_model: str
    generation_model: str
    status: Literal["pending", "running", "completed", "failed"]
    question_count: int = Field(ge=0)
    repetitions: int = Field(default=1, ge=1)
    experiment_group_id: str | None = None
    langsmith_dataset_id: str | None = None
    langsmith_experiment_prefix: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    started_at: str
    completed_at: str | None = None


class EvalScoreRecord(BaseModel):
    """Persisted per-question, per-repetition, per-architecture evaluation score."""

    id: str
    eval_run_id: str
    question_id: str
    category: str | None = None
    repetition: int = Field(default=1, ge=1)
    question_text: str
    reference_answer: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    architecture: ArchitectureName
    answer_id: str | None = None
    status: Literal["success", "failed"]
    correctness_score: float | None = None
    relevance_score: float | None = None
    faithfulness_score: float | None = None
    context_relevance: float | None = None
    citation_precision: float | None = None
    citation_recall: float | None = None
    page_f1: float | None = None
    citation_accuracy: float | None = None
    retrieval_latency_ms: float | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    indexing_time_ms: float | None = None
    storage_bytes: int | None = None
    judge_reasoning: str | None = None
    langsmith_experiment_name: str | None = None
    langsmith_run_id: str | None = None
    error_message: str | None = None
    created_at: str


class QueryRequest(BaseModel):
    """Single-architecture question answering request."""

    document_id: str = Field(min_length=1)
    query: str = Field(min_length=1, max_length=4000)
    architecture: ArchitectureName = "vector"


class CompareRequest(BaseModel):
    """Parallel side-by-side comparison request."""

    document_id: str = Field(min_length=1)
    query: str = Field(min_length=1, max_length=4000)
    architectures: list[ArchitectureName] | None = None


class AnswerWithContexts(BaseModel):
    """Answer record bundled with its retrieved context items and optional eval score."""

    answer: AnswerRecord
    contexts: list[ContextItemRecord] = Field(default_factory=list)
    eval_score: EvalScoreRecord | None = None


class CompareResponse(BaseModel):
    """Side-by-side comparison response across architectures."""

    query: QueryRecord
    results: dict[ArchitectureName, AnswerWithContexts]


class HistoryItemResponse(BaseModel):
    """Persisted query with all architecture answers and contexts."""

    query: QueryRecord
    answers: list[AnswerWithContexts]


class MetricStats(BaseModel):
    """Mean and standard deviation for a single metric."""

    mean: float | None = None
    std: float | None = None
    count: int = 0


class CategoryArchitectureMetrics(BaseModel):
    """Per-category aggregated mean & std dev for one architecture."""

    category: str
    architecture: ArchitectureName
    sample_count: int = 0
    correctness: MetricStats = Field(default_factory=MetricStats)
    relevance: MetricStats = Field(default_factory=MetricStats)
    faithfulness: MetricStats = Field(default_factory=MetricStats)
    context_relevance: MetricStats = Field(default_factory=MetricStats)
    citation_precision: MetricStats = Field(default_factory=MetricStats)
    citation_recall: MetricStats = Field(default_factory=MetricStats)
    page_f1: MetricStats = Field(default_factory=MetricStats)
    citation_accuracy: MetricStats = Field(default_factory=MetricStats)
    retrieval_latency_ms: MetricStats = Field(default_factory=MetricStats)
    total_latency_ms: MetricStats = Field(default_factory=MetricStats)
    total_tokens: MetricStats = Field(default_factory=MetricStats)


class ArchitectureMetricsSummary(BaseModel):
    """Aggregated real metrics computed from SQLite for one architecture."""

    architecture: ArchitectureName
    query_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    avg_retrieval_time_ms: float | None = None
    avg_generation_time_ms: float | None = None
    avg_total_time_ms: float | None = None
    avg_prompt_tokens: float | None = None
    avg_completion_tokens: float | None = None
    avg_total_tokens: float | None = None
    avg_indexing_time_ms: float | None = None
    avg_storage_bytes: float | None = None
    eval_count: int = 0
    eval_success_count: int = 0
    eval_failure_count: int = 0
    avg_correctness: float | None = None
    std_correctness: float | None = None
    avg_relevance: float | None = None
    std_relevance: float | None = None
    avg_faithfulness: float | None = None
    std_faithfulness: float | None = None
    avg_context_relevance: float | None = None
    std_context_relevance: float | None = None
    avg_citation_precision: float | None = None
    std_citation_precision: float | None = None
    avg_citation_recall: float | None = None
    std_citation_recall: float | None = None
    avg_page_f1: float | None = None
    std_page_f1: float | None = None
    avg_citation_accuracy: float | None = None
    std_citation_accuracy: float | None = None
    avg_eval_retrieval_latency_ms: float | None = None
    std_eval_retrieval_latency_ms: float | None = None
    avg_eval_latency_ms: float | None = None
    std_eval_latency_ms: float | None = None
    avg_eval_prompt_tokens: float | None = None
    avg_eval_completion_tokens: float | None = None
    avg_eval_total_tokens: float | None = None


class DashboardMetricsResponse(BaseModel):
    """Real aggregated dashboard metrics across documents, queries, and eval runs."""

    total_documents: int = 0
    total_queries: int = 0
    total_eval_runs: int = 0
    filtered_document_id: str | None = None
    filtered_eval_run_id: str | None = None
    architectures: list[ArchitectureMetricsSummary]
    categories: list[CategoryArchitectureMetrics] = Field(default_factory=list)
    failure_examples: list[EvalScoreRecord] = Field(default_factory=list)


class EvalQuestionInput(BaseModel):
    """Single benchmark evaluation item."""

    question_id: str = Field(min_length=1)
    category: str = "General"
    question: str = Field(min_length=1)
    reference_answer: str = ""
    expected_pages: list[int] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    """Request to run a comparative benchmark evaluation."""

    document_id: str = Field(min_length=1)
    dataset_name: str = Field(default="custom-benchmark", min_length=1)
    architectures: list[ArchitectureName] | None = None
    questions: list[EvalQuestionInput] = Field(min_length=1)
    repetitions: int = Field(default=1, ge=1, le=5)
    use_langsmith: bool = False


class EvalRunDetailResponse(BaseModel):
    """Evaluation run bundled with per-question, per-architecture scores."""

    run: EvalRunRecord
    scores: list[EvalScoreRecord] = Field(default_factory=list)
