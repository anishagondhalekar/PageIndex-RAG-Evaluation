"""Integration & unit tests for BaseRetriever engines, QA, parallel comparison, history, dashboard, and evals."""

from types import SimpleNamespace
from typing import Callable, Sequence

from fastapi.testclient import TestClient
import numpy as np

from app.core.config import Settings
from app.db.database import Database
from app.llm.groq_client import GroqClient
from app.main import create_app
from app.retrieval.answer_generator import SHARED_ANSWER_SYSTEM_PROMPT, extract_cited_pages
from app.retrieval.base import BaseRetriever
from app.retrieval.hierarchical import HierarchicalRetriever
from app.retrieval.pageindex_rag import PageIndexRetriever
from app.retrieval.vector import VectorRetriever


class _DeterministicEmbedder:
    """Fast deterministic local embedder stub for offline tests."""

    model_name = "stub-minilm"
    dimension = 8

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = text.lower()
        keywords = ["attention", "scale", "encoder", "decoder", "softmax", "query", "key", "value"]
        for i, kw in enumerate(keywords):
            if kw in lowered:
                vec[i] += 1.0
        if np.linalg.norm(vec) == 0:
            vec[0] = 1.0
        return vec / np.linalg.norm(vec)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])


class _FakeCompletions:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs.get("messages", [])
        sys_msg = messages[0]["content"] if messages else ""
        user_msg = messages[-1]["content"] if messages else ""

        # Hierarchical section summarizer
        if "Output only the plain summary text" in sys_msg:
            content = "Section summary covering attention and scaling mechanisms."
        # PageIndex tree search
        elif "hierarchical document tree navigation" in sys_msg:
            content = '{"reasoning": "Node n_01 covers attention.", "node_ids": ["n_01"]}'
        # Evaluation judges (4 separate LLM-as-a-judge evaluators)
        elif "Answer Correctness judge" in sys_msg:
            content = '{"score": 0.92, "reasoning": "Matches reference answer."}'
        elif "Answer Relevance judge" in sys_msg:
            content = '{"score": 0.94, "reasoning": "Directly answers the question."}'
        elif "Groundedness judge" in sys_msg:
            content = '{"score": 0.96, "reasoning": "Grounded in retrieved context."}'
        elif "Retrieval Relevance judge" in sys_msg:
            content = '{"score": 0.89, "reasoning": "Retrieved context contains needed facts."}'
        # Shared answer generator
        elif "insufficient-test" in user_msg.lower():
            content = "The provided context does not contain enough information to answer reliably."
        else:
            content = "Scaled dot-product attention divides QK^T by sqrt(d_k) before softmax [p. 2]."

        return SimpleNamespace(
            model=kwargs.get("model", "openai/gpt-oss-20b"),
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=110, completion_tokens=28, total_tokens=138),
        )


class _FakePageIndexClient:
    def submit_document(self, file_path: str, **kwargs):
        return {"doc_id": "pi-doc-1"}

    def is_retrieval_ready(self, doc_id: str) -> bool:
        return True

    def get_tree(self, doc_id: str, **kwargs):
        return {
            "result": [
                {
                    "node_id": "n_01",
                    "title": "1. Scaled Dot-Product Attention",
                    "page_index": 2,
                    "end_index": 2,
                    "summary": "Explains QK^T scaling by sqrt(d_k) and softmax.",
                    "nodes": [],
                }
            ]
        }


def test_extract_cited_pages_handles_single_and_ranges() -> None:
    """Verify [p. N] and [pp. N-M] citations are parsed and bounded properly."""
    pages = extract_cited_pages("See [p. 2], [pp. 4-5], and [p. 99].", max_page=10)
    assert pages == [2, 4, 5]


def test_all_three_retrievers_compare_eval_and_history_flow(
    temp_settings: Settings,
    make_pdf_bytes: Callable[[list[str]], bytes],
) -> None:
    """End-to-end verification of BaseRetriever integration, /query, /compare, /history, /dashboard, and /evaluations."""
    completions = _FakeCompletions()
    fake_openai = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    groq = GroqClient(temp_settings, client=fake_openai, sleep_fn=lambda _: None)
    embedder = _DeterministicEmbedder()
    db = Database(temp_settings.database_path)

    retrievers = {
        "vector": VectorRetriever(temp_settings, embedder=embedder),
        "hierarchical": HierarchicalRetriever(temp_settings, groq, embedder=embedder),
        "pageindex": PageIndexRetriever(
            temp_settings,
            groq,
            db,
            client_factory=lambda _key: _FakePageIndexClient(),
            sleep_fn=lambda _: None,
        ),
    }
    assert all(isinstance(r, BaseRetriever) for r in retrievers.values())

    app = create_app(
        temp_settings,
        groq_client=groq,
        embedder=embedder,
        retrievers=retrievers,
    )

    with TestClient(app) as client:
        pdf_bytes = make_pdf_bytes([
            "1. Introduction\nTransformers replace recurrence with attention mechanisms.",
            "2. Scaled Dot-Product Attention\nWe divide dot products of query and key by sqrt(d_k) and apply softmax to get value weights.",
        ])
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("transformer.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        doc_id = upload.json()["id"]

        # Build all 3 indexes synchronously for test determinism
        idx_resp = client.post(f"/api/documents/{doc_id}/index", json={"background": False})
        assert idx_resp.status_code == 200
        assert {item["architecture"]: item["status"] for item in idx_resp.json()} == {
            "vector": "completed",
            "hierarchical": "completed",
            "pageindex": "completed",
        }

        # Single-architecture query
        single_resp = client.post(
            "/api/query",
            json={"document_id": doc_id, "query": "How is attention scaled?", "architecture": "vector"},
        )
        assert single_resp.status_code == 200
        single_body = single_resp.json()
        assert single_body["query"]["mode"] == "single"
        assert len(single_body["answers"]) == 1
        ans = single_body["answers"][0]["answer"]
        assert ans["status"] == "success"
        assert ans["cited_pages"] == [2]
        assert ans["retrieval_time_ms"] >= 0
        assert ans["total_time_ms"] >= ans["retrieval_time_ms"]
        assert ans["prompt_tokens"] >= 110
        assert ans["completion_tokens"] >= 28
        assert "retrieved_pages" in ans["metadata"]
        assert len(single_body["answers"][0]["contexts"]) >= 1

        # Verify shared prompt & parameters used
        answer_calls = [
            c for c in completions.calls
            if c["messages"][0]["content"] == SHARED_ANSWER_SYSTEM_PROMPT
        ]
        assert len(answer_calls) == 1
        assert answer_calls[0]["model"] == temp_settings.groq_generation_model
        assert answer_calls[0]["temperature"] == temp_settings.generation_temperature

        # Parallel comparison across all 3 architectures
        cmp_resp = client.post(
            "/api/compare",
            json={"document_id": doc_id, "query": "How is attention scaled?"},
        )
        assert cmp_resp.status_code == 200
        cmp_body = cmp_resp.json()
        assert cmp_body["query"]["mode"] == "compare"
        assert set(cmp_body["results"].keys()) == {"vector", "hierarchical", "pageindex"}
        for arch in ("vector", "hierarchical", "pageindex"):
            item = cmp_body["results"][arch]
            assert item["answer"]["status"] == "success"
            assert item["answer"]["cited_pages"] == [2]
            assert len(item["contexts"]) >= 1

        # Evaluation run & attached eval_score lookup
        eval_resp = client.post(
            "/api/evaluations/run",
            json={
                "document_id": doc_id,
                "dataset_name": "smoke-eval",
                "questions": [
                    {
                        "question_id": "q1",
                        "question": "How is attention scaled?",
                        "reference_answer": "Divides QK^T by sqrt(d_k).",
                        "expected_pages": [2],
                    }
                ],
            },
        )
        assert eval_resp.status_code == 200
        eval_detail = eval_resp.json()
        assert eval_detail["run"]["status"] == "completed"
        assert len(eval_detail["scores"]) == 3
        for s in eval_detail["scores"]:
            assert s["correctness_score"] == 0.92
            assert s["relevance_score"] == 0.94
            assert s["faithfulness_score"] == 0.96
            assert s["context_relevance"] == 0.89
            assert 0.5 <= s["citation_precision"] <= 1.0
            assert s["citation_recall"] == 1.0
            assert 0.5 <= s["page_f1"] <= 1.0
            assert s["citation_accuracy"] == 1.0

        # Re-running compare attaches latest matching eval_score automatically
        cmp_after = client.post(
            "/api/compare",
            json={"document_id": doc_id, "query": "How is attention scaled?"},
        )
        assert cmp_after.status_code == 200
        for arch in ("vector", "hierarchical", "pageindex"):
            assert cmp_after.json()["results"][arch]["eval_score"]["correctness_score"] == 0.92

        # History & Dashboard metrics
        hist_resp = client.get(f"/api/history?document_id={doc_id}")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json()) >= 3

        dash_resp = client.get("/api/dashboard/metrics")
        assert dash_resp.status_code == 200
        dash = dash_resp.json()
        assert dash["total_documents"] == 1
        assert dash["total_eval_runs"] == 1
        assert len(dash["architectures"]) == 3
