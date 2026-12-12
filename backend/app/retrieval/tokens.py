"""Token counting and shared context-budget enforcement using tiktoken."""

from dataclasses import replace

import tiktoken

from app.retrieval.base import RetrievedContext


class TokenCounter:
    """Counts tokens consistently across all retrieval pipelines."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        """Return exact token count for text."""
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text cleanly to at most max_tokens tokens."""
        if max_tokens <= 0 or not text:
            return ""
        tokens = self._encoding.encode(text, disallowed_special=())
        if len(tokens) <= max_tokens:
            return text
        return self._encoding.decode(tokens[:max_tokens])


def trim_contexts_to_budget(
    contexts: list[RetrievedContext],
    *,
    max_tokens: int,
    token_counter: TokenCounter,
) -> tuple[list[RetrievedContext], int]:
    """Keep ranked contexts within the shared max_tokens budget, truncating the boundary item if needed."""
    kept: list[RetrievedContext] = []
    used_tokens = 0

    for item in contexts:
        item_tokens = item.token_count if item.token_count > 0 else token_counter.count(item.text)
        remaining = max_tokens - used_tokens
        if remaining <= 0:
            break

        if item_tokens <= remaining:
            kept.append(replace(item, rank=len(kept) + 1, token_count=item_tokens))
            used_tokens += item_tokens
        else:
            truncated_text = token_counter.truncate_to_tokens(item.text, remaining)
            if truncated_text.strip():
                actual_tokens = token_counter.count(truncated_text)
                kept.append(
                    replace(
                        item,
                        rank=len(kept) + 1,
                        text=truncated_text,
                        token_count=actual_tokens,
                    )
                )
                used_tokens += actual_tokens
            break

    return kept, used_tokens


def expand_unique_pages(contexts: list[RetrievedContext]) -> list[int]:
    """Return sorted unique 1-based page numbers covered by retrieved contexts."""
    pages: set[int] = set()
    for ctx in contexts:
        for p in range(ctx.page_start, ctx.page_end + 1):
            if p >= 1:
                pages.add(p)
    return sorted(pages)
