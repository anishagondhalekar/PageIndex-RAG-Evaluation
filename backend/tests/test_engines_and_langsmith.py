"""Unit & integration tests for Vector, Hierarchical, PageIndex, Benchmark, and LangSmith evaluation."""

from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np
import pytest

from app.benchmarks.attention_rag_benchmark_v1 import (
    ATTENTION_BENCHMARK_QUESTIONS,
    BENCHMARK_CATEGORIES,
    DATASET_NAME,
)
from app.core.config import Settings
from app.db.database import Database
from app.db.repositories import DocumentRepository, IndexRecordRepository
from app.llm.groq_client import GroqClient
from app.retrieval.answer_generator import AnswerGenerator
from app.retrieval.hierarchical import HierarchicalRetriever
from app.retrieval.pageindex_rag import PageIndexRetriever, compress_tree_for_search
from app.retrieval.vector import VectorRetriever
from app.schemas.models import PageContent
from app.services.evaluation import (
    EvalService,
    compute_citation_precision_recall,
    compute_page_retrieval_metrics,
)
from app.services.langsmith_eval import ensure_langsmith_dataset


class _KeywordEmbedder:
    """Deterministic unit-norm embedder where cosine similarity reflects keyword overlap."""

    model_name = "test-embedder"
    dimension = 6

    def _vec(self, text: str) -> np.ndarray:
        tokens = ["attention", "softmax", "residual", "dropout", "positional", "optimizer"]
        v = np.zeros(self.dimension, dtype=np.float32)
        low = text.lower()
        for idx, tok in enumerate(tokens):
            if tok in low:
                v[idx] = 1.0
        if np.linalg.norm(v) == 0:
            v[5] = 0.1
        return v / np.linalg.norm(v)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


class _RoutingCompletions:
    def __init__(self, tree_search_outputs: list[str] | None = None) -> None:
        self.tree_search_outputs = list(tree_search_outputs or [])
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        msgs = kwargs.get("messages", [])
        sys_msg = msgs[0]["content"] if msgs else ""

        if "Output only the plain summary text" in sys_msg:
            content = "Section summary covering attention and optimization."
        elif "hierarchical document tree navigation" in sys_msg:
            content = (
                self.tree_search_outputs.pop(0)
                if self.tree_search_outputs
                else '{"reasoning": "Selected attention node.", "node_ids": ["n_attn"]}'
            )
        elif "Answer Correctness judge" in sys_msg:
            content = '{"score": 0.90, "reasoning": "Matches reference."}'
        elif "Answer Relevance judge" in sys_msg:
            content = '{"score": 0.95, "reasoning": "Directly answers question."}'
        elif "Groundedness judge" in sys_msg:
            content = '{"score": 0.98, "reasoning": "Fully grounded."}'
        elif "Retrieval Relevance judge" in sys_msg:
            content = '{"score": 0.88, "reasoning": "Context contains key facts."}'
        else:
            content = "Scaled dot-product attention uses softmax over scaled dot products [p. 2]."

        return SimpleNamespace(
            model=kwargs.get("model", "openai/gpt-oss-20b"),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20, total_tokens=100),
        )


def test_benchmark_dataset_has_30_questions_and_10_categories() -> None:
    """Verify attention-rag-benchmark-v1 has exactly 10 categories with 3 questions each."""
    assert DATASET_NAME == "attention-rag-benchmark-v1"
    assert len(BENCHMARK_CATEGORIES) == 10
    assert len(ATTENTION_BENCHMARK_QUESTIONS) == 30

    counts: dict[str, int] = {}
    qids: set[str] = set()
    for q in ATTENTION_BENCHMARK_QUESTIONS:
        assert q.question_id not in qids
        qids.add(q.question_id)
        assert q.category in BENCHMARK_CATEGORIES
        assert len(q.expected_pages) >= 1
        assert all(1 <= p <= 15 for p in q.expected_pages)
        assert q.reference_answer.strip()
        counts[q.category] = counts.get(q.category, 0) + 1

    assert all(counts.get(cat) == 3 for cat in BENCHMARK_CATEGORIES)


def test_vector_retriever_cosine_similarity_ranking(temp_settings: Settings, db: Database) -> None:
    """Verify VectorRetriever ranks pages by cosine similarity using FAISS IndexFlatIP."""
    doc_repo = DocumentRepository(db)
    pages = [
        PageContent(page_number=1, text="Adam optimizer and learning rate warmup schedule.", char_count=49),
        PageContent(page_number=2, text="Attention and softmax weights compute dot-product scaling.", char_count=58),
        PageContent(page_number=3, text="Residual dropout prevents overfitting during training.", char_count=53),
    ]
    doc = doc_repo.create_document(
        document_id="doc-vec",
        original_filename="paper.pdf",
        stored_filename="doc-vec.pdf",
        storage_path="unused.pdf",
        sha256="abc",
        file_size_bytes=512,
        page_count=3,
        pages=pages,
    )

    ret = VectorRetriever(temp_settings, embedder=_KeywordEmbedder())
    build = ret.build_index(doc, pages)
    assert build.metadata["chunk_count"] == 3

    res = ret.retrieve("doc-vec", "How do attention and softmax work?")
    assert res.contexts[0].page_start == 2
    assert res.contexts[0].score is not None and res.contexts[0].score > 0.9
    assert res.contexts[0].score >= res.contexts[1].score
    assert 2 in res.pages


def test_hierarchical_retriever_two_stage_parent_to_child(temp_settings: Settings, db: Database) -> None:
    """Verify HierarchicalRetriever selects parent sections in Stage 1 and leaf units in Stage 2."""
    completions = _RoutingCompletions()
    groq = GroqClient(temp_settings, client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    doc_repo = DocumentRepository(db)
    pages = [
        PageContent(page_number=1, text="1. Attention\nAttention and softmax compute weights.", char_count=49),
        PageContent(page_number=2, text="2. Optimizer\nAdam optimizer updates parameters.", char_count=46),
    ]
    doc = doc_repo.create_document(
        document_id="doc-hier",
        original_filename="hier.pdf",
        stored_filename="doc-hier.pdf",
        storage_path="",
        sha256="def",
        file_size_bytes=512,
        page_count=2,
        pages=pages,
    )
    settings_one_sec = temp_settings.model_copy(update={"hierarchical_stage1_sections": 1})
    ret = HierarchicalRetriever(settings_one_sec, groq, embedder=_KeywordEmbedder())
    build = ret.build_index(doc, pages)
    assert build.metadata["section_count"] >= 2

    res = ret.retrieve("doc-hier", "Explain attention and softmax")
    assert len(res.contexts) >= 1
    assert res.contexts[0].page_start == 1
    assert "stage1_sections_selected" in res.metadata


def test_pageindex_invalid_node_id_retry_and_fallback(temp_settings: Settings, db: Database) -> None:
    """Verify PageIndex discards invalid node IDs, retries once, and falls back deterministically."""
    # Attempt 1 returns invalid IDs only; Attempt 2 also returns invalid -> triggers top-level fallback
    completions = _RoutingCompletions(
        tree_search_outputs=[
            '{"reasoning": "Guessing", "node_ids": ["fake_999"]}',
            '{"reasoning": "Still invalid", "node_ids": ["nonexistent_00"]}',
        ]
    )
    groq = GroqClient(temp_settings, client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    doc_repo = DocumentRepository(db)
    pages = [
        PageContent(page_number=1, text="Page 1 local stored text on attention.", char_count=38),
        PageContent(page_number=2, text="Page 2 local stored text on softmax.", char_count=36),
    ]
    doc = doc_repo.create_document(
        document_id="doc-pi",
        original_filename="pi.pdf",
        stored_filename="doc-pi.pdf",
        storage_path="pi.pdf",
        sha256="ghi",
        file_size_bytes=512,
        page_count=2,
        pages=pages,
    )

    class _FakePI:
        def submit_document(self, *_args, **_kwargs):
            return {"doc_id": "ext-1"}

        def is_retrieval_ready(self, _id):
            return True

        def get_tree(self, _id, **_kwargs):
            return {
                "result": [
                    {
                        "node_id": "n_real_1",
                        "title": "Introduction",
                        "page_index": 1,
                        "end_index": 2,
                        "summary": "word " * 80,  # verify compression caps at <= 60 words
                        "nodes": [],
                    }
                ]
            }

    ret = PageIndexRetriever(
        temp_settings,
        groq,
        db,
        client_factory=lambda _k: _FakePI(),
        sleep_fn=lambda _: None,
    )
    ret.build_index(doc, pages)

    compressed = compress_tree_for_search([{"node_id": "n1", "title": "T", "page_index": 1, "summary": "x " * 90}])
    assert len(compressed[0]["summary"].split()) <= 60

    res = ret.retrieve("doc-pi", "What is attention?")
    assert res.metadata["fallback_used"] == "top_level_nodes"
    assert "fake_999" in res.metadata["discarded_node_ids"]
    assert "nonexistent_00" in res.metadata["discarded_node_ids"]
    # Text sliced strictly from our stored pages
    assert "Page 1 local stored text" in res.contexts[0].text


def test_page_metrics_and_three_repetition_eval_with_langsmith_sync(
    temp_settings: Settings,
    db: Database,
) -> None:
    """Verify page P/R/F1, citation accuracy, LangSmith dataset upload, and 3-rep mean/std dev."""
    p, r, f1, cacc = compute_page_retrieval_metrics(
        retrieved_pages=[1, 2, 3],
        cited_pages=[2],
        expected_pages=[2, 4],
    )
    assert p == pytest.approx(1 / 3)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(2 * (1 / 3) * 0.5 / (1 / 3 + 0.5))
    assert cacc == pytest.approx(1.0)

    cp, cr = compute_citation_precision_recall([2, 9], [2, 4])
    assert cp == pytest.approx(0.5)
    assert cr == pytest.approx(0.5)

    # Mock LangSmith client for dataset creation
    created_examples: list[dict[str, Any]] = []

    class _FakeLangSmithClient:
        def has_dataset(self, dataset_name: str) -> bool:
            return False

        def create_dataset(self, dataset_name: str, description: str = ""):
            return SimpleNamespace(id="ls-ds-1", name=dataset_name)

        def create_examples(self, inputs, outputs, metadata, dataset_id):
            created_examples.append({"inputs": inputs, "outputs": outputs, "metadata": metadata, "dataset_id": dataset_id})

    ds_id = ensure_langsmith_dataset(
        settings=temp_settings,
        dataset_name="attention-rag-benchmark-v1",
        questions=ATTENTION_BENCHMARK_QUESTIONS[:3],
        client=_FakeLangSmithClient(),
    )
    assert ds_id == "ls-ds-1"
    assert len(created_examples[0]["inputs"]) == 3
    assert created_examples[0]["metadata"][0]["category"] == "Simple factual"

    # Run 3-repetition evaluation locally via EvalService
    doc_repo = DocumentRepository(db)
    pages = [
        PageContent(page_number=1, text="Attention Is All You Need introduces Transformer.", char_count=49),
        PageContent(page_number=2, text="Scaled dot-product attention uses softmax(QK^T/sqrt(d_k))V.", char_count=59),
    ]
    doc = doc_repo.create_document(
        document_id="doc-eval",
        original_filename="attn.pdf",
        stored_filename="doc-eval.pdf",
        storage_path="attn.pdf",
        sha256="xyz",
        file_size_bytes=512,
        page_count=2,
        pages=pages,
    )

    vec = VectorRetriever(temp_settings, embedder=_KeywordEmbedder())
    build = vec.build_index(doc, pages)
    IndexRecordRepository(db).upsert_index(
        document_id=doc.id,
        architecture="vector",
        status="completed",
        artifact_path=build.artifact_path,
        build_time_ms=12.5,
    )

    completions = _RoutingCompletions()
    groq = GroqClient(temp_settings, client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
    gen = AnswerGenerator(groq, temp_settings)
    svc = EvalService(db, temp_settings, groq, {"vector": vec}, gen)

    detail = svc.run_evaluation(
        document_id=doc.id,
        dataset_name="unit-3rep",
        questions=ATTENTION_BENCHMARK_QUESTIONS[:2],
        architectures=["vector"],
        repetitions=3,
        use_langsmith=False,
    )
    assert detail.run.status == "completed"
    assert detail.run.repetitions == 3
    assert len(detail.scores) == 6  # 2 questions x 3 reps
    summary_vec = detail.run.summary["vector"]
    assert summary_vec["completed_questions"] == 6
    assert summary_vec["avg_correctness"] == pytest.approx(0.90)
    assert summary_vec["std_correctness"] == pytest.approx(0.0)
    assert summary_vec["avg_relevance"] == pytest.approx(0.95)
    assert "Simple factual" in summary_vec["categories"]
