"""Offline unit tests for the reusable GroqClient wrapper using mocked OpenAI SDK."""

from types import SimpleNamespace

import httpx
from openai import APITimeoutError, APIStatusError, RateLimitError
import pytest

from app.core.config import Settings
from app.core.exceptions import LLMCallError, LLMConfigurationError, LLMResponseError
from app.llm.groq_client import (
    GroqClient,
    UNTRUSTED_DATA_SYSTEM_INSTRUCTION,
    delimit_document_data,
)


def _mock_completion(
    content: str,
    *,
    model: str = "openai/gpt-oss-20b",
    prompt_tokens: int = 120,
    completion_tokens: int = 35,
    total_tokens: int = 155,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


def _make_rate_limit_error(retry_after: str | None = None) -> RateLimitError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req, headers=headers)
    return RateLimitError("Rate limit exceeded", response=resp, body=None)


def _make_status_error(status_code: int) -> APIStatusError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(status_code, request=req)
    return APIStatusError(f"HTTP {status_code}", response=resp, body=None)


class _StubCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _stub_openai(outcomes: list[object]) -> tuple[SimpleNamespace, _StubCompletions]:
    completions = _StubCompletions(outcomes)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_groq_generate_and_judge_use_env_models_and_track_tokens(temp_settings: Settings) -> None:
    """Verify generation and judge calls pass configured models, parameters, and track usage."""
    client_stub, calls = _stub_openai([
        _mock_completion("Scaled dot-product attention [p. 4].", model="openai/gpt-oss-20b"),
        _mock_completion('{"correctness": 1.0, "reason": "Exact match"}', model="openai/gpt-oss-120b"),
    ])

    groq = GroqClient(temp_settings, client=client_stub, sleep_fn=lambda _: None)

    gen_resp = groq.generate([
        {"role": "system", "content": UNTRUSTED_DATA_SYSTEM_INSTRUCTION},
        {"role": "user", "content": delimit_document_data("Attention text")},
    ])
    assert gen_resp.model == "openai/gpt-oss-20b"
    assert gen_resp.usage.prompt_tokens == 120
    assert gen_resp.usage.completion_tokens == 35
    assert gen_resp.usage.total_tokens == 155
    assert gen_resp.latency_ms >= 0.0
    assert gen_resp.retries_used == 0
    assert calls.calls[0]["temperature"] == 0.0
    assert calls.calls[0]["max_tokens"] == 1024
    assert "response_format" not in calls.calls[0]

    judge_resp = groq.judge_json([{"role": "user", "content": "Grade answer"}])
    assert judge_resp.model == "openai/gpt-oss-120b"
    assert judge_resp.parsed_json == {"correctness": 1.0, "reason": "Exact match"}
    assert calls.calls[1]["response_format"] == {"type": "json_object"}


def test_groq_retries_bounded_exponential_backoff_on_429_and_5xx(temp_settings: Settings) -> None:
    """Verify transient 429/5xx errors retry with exponential backoff and succeed when recovered."""
    sleep_delays: list[float] = []
    client_stub, calls = _stub_openai([
        _make_rate_limit_error(),
        _make_status_error(503),
        _mock_completion('{"selected_ids": ["0001"]}', model="openai/gpt-oss-20b"),
    ])

    groq = GroqClient(
        temp_settings,
        client=client_stub,
        max_retries=3,
        initial_backoff_seconds=0.5,
        max_backoff_seconds=4.0,
        sleep_fn=sleep_delays.append,
    )
    resp = groq.generate_json([{"role": "user", "content": "Select nodes"}])
    assert resp.parsed_json == {"selected_ids": ["0001"]}
    assert resp.retries_used == 2
    assert sleep_delays == [0.5, 1.0]
    assert len(calls.calls) == 3


def test_groq_stops_after_max_retries_on_persistent_timeout(temp_settings: Settings) -> None:
    """Verify retries are bounded and raise LLMCallError when exhausted."""
    sleep_delays: list[float] = []
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    client_stub, _ = _stub_openai([
        APITimeoutError(request=req),
        APITimeoutError(request=req),
        APITimeoutError(request=req),
    ])

    groq = GroqClient(
        temp_settings,
        client=client_stub,
        max_retries=2,
        initial_backoff_seconds=0.25,
        sleep_fn=sleep_delays.append,
    )
    with pytest.raises(LLMCallError, match="2 retries"):
        groq.generate([{"role": "user", "content": "Hello"}])
    assert sleep_delays == [0.25, 0.5]


def test_groq_does_not_retry_non_retryable_4xx(temp_settings: Settings) -> None:
    """Verify HTTP 400 fails immediately without retrying."""
    sleep_delays: list[float] = []
    client_stub, calls = _stub_openai([_make_status_error(400)])

    groq = GroqClient(temp_settings, client=client_stub, max_retries=3, sleep_fn=sleep_delays.append)
    with pytest.raises(LLMCallError, match="400"):
        groq.generate([{"role": "user", "content": "Bad payload"}])
    assert sleep_delays == []
    assert len(calls.calls) == 1


def test_groq_rejects_invalid_json_and_missing_api_key(tmp_path) -> None:
    """Verify invalid JSON raises LLMResponseError and missing key raises LLMConfigurationError without leaking secrets."""
    bad_settings = Settings(
        _env_file=None,
        database_path=tmp_path / "x.db",
        upload_dir=tmp_path / "u",
        index_dir=tmp_path / "i",
        groq_api_key="your_groq_api_key_here",
    )
    unconfigured = GroqClient(bad_settings)
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        unconfigured.generate([{"role": "user", "content": "hi"}])

    client_stub, _ = _stub_openai([_mock_completion("not valid json")])
    configured = GroqClient(
        Settings(
            _env_file=None,
            database_path=tmp_path / "y.db",
            upload_dir=tmp_path / "u2",
            index_dir=tmp_path / "i2",
            groq_api_key="gsk_secret_should_not_appear",
        ),
        client=client_stub,
    )
    with pytest.raises(LLMResponseError, match="invalid JSON") as exc_info:
        configured.generate_json([{"role": "user", "content": "return json"}])
    assert "gsk_secret_should_not_appear" not in str(exc_info.value)
