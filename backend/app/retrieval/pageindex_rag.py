"""Page-Indexed RAG using Hosted PageIndex tree construction + Groq reasoning tree search.

Honesty boundaries:
- Tree construction is performed by the external PageIndex service, NEVER labeled as Groq.
- PageIndex's own chat endpoint is NEVER used for answer generation.
- Tree search reasoning and final answer generation go exclusively through our single GroqClient.
- Node text is always sliced from OUR OWN stored copy of the PDF pages.
"""

import json
import logging
from pathlib import Path
import time
from typing import Any, Callable

from app.core.config import Settings
from app.core.exceptions import AppError, ValidationError
from app.db.database import Database
from app.db.repositories import DocumentRepository
from app.llm.groq_client import (
    GroqClient,
    TokenUsage,
    UNTRUSTED_DATA_SYSTEM_INSTRUCTION,
    delimit_document_data,
)
from app.retrieval.base import BaseRetriever, RetrievalResult, RetrievedContext
from app.retrieval.tokens import TokenCounter, expand_unique_pages, trim_contexts_to_budget
from app.schemas.models import ArchitectureName, DocumentRecord, PageContent
from app.services.indexing import IndexBuildResult

logger = logging.getLogger(__name__)


def _truncate_words(text: str, max_words: int) -> str:
    words = text.strip().split()
    return " ".join(words[:max_words]) if len(words) > max_words else " ".join(words)


def _flatten_preorder(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return nodes in depth-first pre-order traversal."""
    ordered: list[dict[str, Any]] = []
    for node in nodes:
        ordered.append(node)
        children = node.get("nodes") or []
        if isinstance(children, list):
            ordered.extend(_flatten_preorder(children))
    return ordered


def _normalize_tree(
    raw_nodes: list[dict[str, Any]],
    *,
    page_count: int,
    pages_by_num: dict[int, str],
) -> list[dict[str, Any]]:
    """Normalize PageIndex tree nodes with node_id, title, page_index, start/end, text, nodes."""
    counter = 0

    def _convert(node: dict[str, Any]) -> dict[str, Any]:
        nonlocal counter
        counter += 1
        node_id = str(node.get("node_id") or node.get("id") or f"node_{counter:04d}")
        title = str(node.get("title") or f"Section {counter}")
        raw_page = node.get("page_index") or node.get("start_index") or 1
        start_page = max(1, min(page_count, int(raw_page)))
        raw_end = node.get("end_index")
        end_page = (
            max(start_page, min(page_count, int(raw_end)))
            if raw_end is not None
            else None
        )
        summary = str(node.get("summary") or "")
        raw_children = node.get("nodes") or []
        children = [_convert(c) for c in raw_children if isinstance(c, dict)]
        return {
            "node_id": node_id,
            "title": title,
            "page_index": start_page,
            "start_index": start_page,
            "end_index": end_page,
            "summary": summary,
            "text": "",
            "nodes": children,
        }

    normalized = [_convert(n) for n in raw_nodes if isinstance(n, dict)]
    flat = _flatten_preorder(normalized)

    # Resolve missing end_index via next pre-order node start - 1, then populate text from our own PDF copy
    for idx, node in enumerate(flat):
        start_p = int(node["page_index"])
        if node["end_index"] is None:
            if idx + 1 < len(flat):
                next_start = int(flat[idx + 1]["page_index"])
                end_p = max(start_p, min(page_count, next_start - 1 if next_start > start_p else start_p))
            else:
                end_p = page_count
            node["end_index"] = end_p
        else:
            end_p = int(node["end_index"])

        node["text"] = "\n\n".join(
            pages_by_num[p] for p in range(start_p, end_p + 1) if p in pages_by_num and pages_by_num[p].strip()
        )

    return normalized


def compress_tree_for_search(
    nodes: list[dict[str, Any]],
    *,
    summary_max_words: int = 60,
) -> list[dict[str, Any]]:
    """Compress tree nodes to {id, title, page, summary (<=60 words), nodes} for Groq tree search."""
    compressed: list[dict[str, Any]] = []
    for node in nodes:
        entry: dict[str, Any] = {
            "id": str(node["node_id"]),
            "title": str(node["title"]),
            "page": int(node["page_index"]),
            "summary": _truncate_words(str(node.get("summary") or ""), summary_max_words),
        }
        children = node.get("nodes") or []
        if children:
            entry["nodes"] = compress_tree_for_search(
                children,
                summary_max_words=summary_max_words,
            )
        compressed.append(entry)
    return compressed


def _build_node_lookup(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Map every valid node_id in the tree to its normalized node dictionary."""
    return {str(n["node_id"]): n for n in _flatten_preorder(nodes)}


class PageIndexRetriever(BaseRetriever):
    """Page-Indexed RAG combining Hosted PageIndex trees with Groq JSON-mode tree search."""

    architecture: ArchitectureName = "pageindex"

    def __init__(
        self,
        settings: Settings,
        groq_client: GroqClient,
        db: Database,
        *,
        client_factory: Callable[[str], Any] | None = None,
        poll_interval_seconds: float = 3.0,
        poll_timeout_seconds: float = 300.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._settings = settings
        self._groq = groq_client
        self._doc_repo = DocumentRepository(db)
        self._client_factory = client_factory
        self._poll_interval = poll_interval_seconds
        self._poll_timeout = poll_timeout_seconds
        self._sleep = sleep_fn
        self._token_counter = token_counter or TokenCounter()

    def _index_dir(self, document_id: str) -> Path:
        return Path(self._settings.index_dir) / document_id / "pageindex"

    def _create_pageindex_client(self) -> Any:
        api_key = self._settings.pageindex_api_key.get_secret_value().strip()
        if not api_key or api_key.startswith("your_"):
            raise AppError(
                "PAGEINDEX_API_KEY is not configured. Set a valid key in .env to build PageIndex trees.",
                code="pageindex_configuration_error",
                status_code=500,
            )
        if self._client_factory is not None:
            return self._client_factory(api_key)

        from pageindex import PageIndexClient

        sdk_mode = "local" if self._settings.pageindex_mode in {"self_hosted", "local"} else "cloud"
        return PageIndexClient(api_key=api_key, mode=sdk_mode)

    def build_index(
        self,
        document: DocumentRecord,
        pages: list[PageContent],
    ) -> IndexBuildResult:
        """Upload PDF to Hosted PageIndex API, poll readiness, and store normalized tree JSON locally."""
        client = self._create_pageindex_client()
        submitted = client.submit_document(
            document.storage_path,
            outline_structure="hierarchical",
        )
        external_doc_id = str(submitted["doc_id"])

        deadline = time.monotonic() + self._poll_timeout
        raw_nodes: list[dict[str, Any]] = []
        while True:
            if client.is_retrieval_ready(external_doc_id):
                tree_payload = client.get_tree(
                    external_doc_id,
                    node_summary=True,
                    include_text=False,
                )
                candidate_nodes = tree_payload.get("result") or []
                if isinstance(candidate_nodes, list) and candidate_nodes:
                    raw_nodes = candidate_nodes
                    break
            if time.monotonic() >= deadline:
                raise AppError(
                    f"PageIndex processing timed out or returned empty tree for doc_id={external_doc_id}",
                    code="pageindex_timeout",
                    status_code=504,
                )
            self._sleep(self._poll_interval)

        pages_by_num = {p.page_number: p.text for p in pages}
        normalized_tree = _normalize_tree(
            raw_nodes,
            page_count=document.page_count,
            pages_by_num=pages_by_num,
        )

        target_dir = self._index_dir(document.id)
        target_dir.mkdir(parents=True, exist_ok=True)
        tree_path = target_dir / "tree.json"
        tree_path.write_text(
            json.dumps(
                {
                    "document_id": document.id,
                    "external_doc_id": external_doc_id,
                    "tree_builder": "pageindex_hosted_api",
                    "nodes": normalized_tree,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        flat_nodes = _flatten_preorder(normalized_tree)
        return IndexBuildResult(
            artifact_path=str(tree_path),
            external_doc_id=external_doc_id,
            metadata={
                "node_count": len(flat_nodes),
                "top_level_nodes": len(normalized_tree),
                "tree_builder": "pageindex_hosted_api",
                "pageindex_mode": self._settings.pageindex_mode,
            },
        )

    def _run_tree_search_call(
        self,
        *,
        query: str,
        compressed_tree: list[dict[str, Any]],
        retry_hint: str | None = None,
    ) -> tuple[dict[str, Any] | None, TokenUsage]:
        """Run one JSON-mode Groq tree-search call over the compressed tree."""
        max_nodes = self._settings.pageindex_max_nodes
        tree_json = json.dumps(compressed_tree, ensure_ascii=False)
        hint_block = f"\nCorrection required: {retry_hint}\n" if retry_hint else ""
        user_prompt = (
            f"Question: {query}\n"
            f"Select up to {max_nodes} node IDs from the document tree below that are most relevant "
            "to answering the question.\n"
            f"{hint_block}"
            f"{delimit_document_data(tree_json, label='DOCUMENT_DATA')}\n\n"
            'Return ONLY a JSON object with keys "reasoning" (string) and "node_ids" (array of valid node id strings).'
        )

        resp = self._groq.generate_json(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You perform hierarchical document tree navigation. "
                        f"{UNTRUSTED_DATA_SYSTEM_INSTRUCTION} "
                        "Always respond with valid JSON containing keys 'reasoning' and 'node_ids'."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            model=self._settings.groq_generation_model,
            temperature=0.0,
            max_tokens=max(2048, self._settings.generation_max_tokens),
        )
        return resp.parsed_json, resp.usage

    def _select_nodes(
        self,
        *,
        query: str,
        tree_nodes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], str, list[str], str | None, TokenUsage]:
        """Select up to max_nodes valid nodes via Groq JSON-mode tree search with retry + fallback."""
        compressed = compress_tree_for_search(
            tree_nodes,
            summary_max_words=self._settings.pageindex_summary_max_words,
        )
        node_lookup = _build_node_lookup(tree_nodes)
        max_nodes = self._settings.pageindex_max_nodes

        total_prompt = 0
        total_completion = 0
        total_all = 0
        discarded: list[str] = []
        reasoning = ""
        fallback_used: str | None = None

        def _validate_candidate_ids(parsed: dict[str, Any] | None) -> tuple[list[str], str]:
            if not isinstance(parsed, dict):
                return [], ""
            raw_reason = str(parsed.get("reasoning") or "").strip()
            raw_ids = parsed.get("node_ids")
            if not isinstance(raw_ids, list):
                return [], raw_reason

            valid: list[str] = []
            seen: set[str] = set()
            for item in raw_ids:
                nid = str(item).strip()
                if not nid:
                    continue
                if nid in node_lookup and nid not in seen:
                    seen.add(nid)
                    valid.append(nid)
                    if len(valid) >= max_nodes:
                        break
                elif nid not in node_lookup:
                    discarded.append(nid)
            return valid, raw_reason

        selected_ids: list[str] = []
        for attempt in range(2):
            hint = (
                f"Previous response had no valid node IDs. Choose strictly from existing IDs such as {list(node_lookup.keys())[:10]}."
                if attempt == 1
                else None
            )
            try:
                parsed, usage = self._run_tree_search_call(
                    query=query,
                    compressed_tree=compressed,
                    retry_hint=hint,
                )
                total_prompt += usage.prompt_tokens
                total_completion += usage.completion_tokens
                total_all += usage.total_tokens
                selected_ids, parsed_reason = _validate_candidate_ids(parsed)
                if parsed_reason:
                    reasoning = parsed_reason
                if selected_ids:
                    if attempt == 1:
                        fallback_used = "retry_succeeded"
                    break
            except Exception as exc:
                logger.warning("PageIndex tree-search attempt %d failed: %s", attempt + 1, type(exc).__name__)
                if attempt == 1:
                    reasoning = f"Tree-search fallback triggered after error: {type(exc).__name__}"

        if not selected_ids:
            # Deterministic fallback to top-level nodes
            selected_ids = [str(n["node_id"]) for n in tree_nodes[:max_nodes]]
            fallback_used = "top_level_nodes"
            if not reasoning:
                reasoning = "Fallback to top-level tree nodes because no valid node_ids were returned."

        selected_nodes = [node_lookup[nid] for nid in selected_ids]
        return (
            selected_nodes,
            reasoning,
            discarded,
            fallback_used,
            TokenUsage(
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                total_tokens=total_all,
            ),
        )

    def retrieve(self, document_id: str, query: str) -> RetrievalResult:
        """Navigate stored PageIndex tree via Groq and slice actual text from our own PDF pages."""
        started = time.perf_counter()
        tree_path = self._index_dir(document_id) / "tree.json"
        if not tree_path.exists():
            raise ValidationError(f"PageIndex tree not built for document '{document_id}'")

        stored = json.loads(tree_path.read_text(encoding="utf-8"))
        tree_nodes: list[dict[str, Any]] = stored.get("nodes") or []
        if not tree_nodes:
            raise ValidationError(f"Stored PageIndex tree is empty for document '{document_id}'")

        doc_pages = self._doc_repo.get_pages(document_id)
        pages_by_num = {p.page_number: p.text for p in doc_pages}
        max_page = len(doc_pages)

        selected_nodes, reasoning, discarded_ids, fallback_used, search_usage = self._select_nodes(
            query=query,
            tree_nodes=tree_nodes,
        )

        # Slice text from OUR OWN copy of the PDF using each selected node's page range
        flat_nodes = _flatten_preorder(tree_nodes)
        next_start_by_id: dict[str, int] = {}
        for idx, node in enumerate(flat_nodes):
            start_p = max(1, min(max_page, int(node["page_index"])))
            if node.get("end_index") is not None:
                end_p = max(start_p, min(max_page, int(node["end_index"])))
            elif idx + 1 < len(flat_nodes):
                next_p = int(flat_nodes[idx + 1]["page_index"])
                end_p = max(start_p, min(max_page, next_p - 1 if next_p > start_p else start_p))
            else:
                end_p = max_page
            next_start_by_id[str(node["node_id"])] = end_p

        candidates: list[RetrievedContext] = []
        for rank_idx, node in enumerate(selected_nodes, start=1):
            nid = str(node["node_id"])
            page_start = max(1, min(max_page, int(node["page_index"])))
            page_end = next_start_by_id.get(nid, page_start)
            text = "\n\n".join(
                pages_by_num[p]
                for p in range(page_start, page_end + 1)
                if p in pages_by_num and pages_by_num[p].strip()
            )
            if not text.strip():
                continue
            candidates.append(
                RetrievedContext(
                    rank=rank_idx,
                    text=text,
                    page_start=page_start,
                    page_end=page_end,
                    token_count=self._token_counter.count(text),
                    title=str(node["title"]),
                    node_id=nid,
                    score=None,
                    metadata={"summary": str(node.get("summary") or "")},
                )
            )

        trimmed, used_tokens = trim_contexts_to_budget(
            candidates,
            max_tokens=self._settings.max_context_tokens,
            token_counter=self._token_counter,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        return RetrievalResult(
            architecture="pageindex",
            contexts=trimmed,
            pages=expand_unique_pages(trimmed),
            retrieval_time_ms=elapsed_ms,
            token_usage=search_usage,
            context_tokens=used_tokens,
            metadata={
                "reasoning": reasoning,
                "selected_node_ids": [str(n["node_id"]) for n in selected_nodes],
                "discarded_node_ids": discarded_ids,
                "fallback_used": fallback_used,
                "tree_builder": "pageindex_hosted_api",
                "tree_search_provider": "groq_openai_compatible",
                "external_doc_id": stored.get("external_doc_id"),
            },
        )
