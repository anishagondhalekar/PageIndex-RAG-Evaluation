"""Unit tests for typed Settings and secret-redacting logging."""

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.config import Settings, reset_settings_cache
from app.core.logging import REDACTED_PLACEHOLDER, SecretRedactingFilter, configure_logging


def test_settings_defaults_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify Settings reads environment variables and applies spec defaults."""
    reset_settings_cache()
    monkeypatch.setenv("GROQ_GENERATION_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("MAX_CONTEXT_TOKENS", "3000")
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "custom.db"))

    settings = Settings(_env_file=None)
    assert settings.groq_generation_model == "openai/gpt-oss-20b"
    assert settings.groq_judge_model == "openai/gpt-oss-120b"
    assert settings.max_context_tokens == 3000
    assert settings.generation_temperature == 0.0
    assert settings.generation_max_tokens == 1024
    assert settings.vector_chunk_size == 1000
    assert settings.vector_chunk_overlap == 200
    assert settings.vector_top_k == 5
    assert settings.hierarchical_stage1_sections == 3
    assert settings.hierarchical_stage2_leaves == 5
    assert settings.pageindex_max_nodes == 4
    assert settings.database_path == tmp_path / "custom.db"


def test_settings_rejects_invalid_chunk_overlap() -> None:
    """Verify overlap >= chunk_size is rejected at config validation time."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            vector_chunk_size=500,
            vector_chunk_overlap=500,
        )


def test_api_keys_are_never_exposed_in_repr_or_summary(temp_settings: Settings) -> None:
    """Ensure API key raw values never appear in string representations or safe_summary."""
    secret_groq = temp_settings.groq_api_key.get_secret_value()
    secret_pi = temp_settings.pageindex_api_key.get_secret_value()
    secret_ls = temp_settings.langsmith_api_key.get_secret_value()

    rendered = f"{temp_settings!r} {temp_settings!s} {temp_settings.safe_summary()}"
    assert secret_groq not in rendered
    assert secret_pi not in rendered
    assert secret_ls not in rendered
    assert temp_settings.safe_summary()["groq_configured"] is True


def test_logging_filter_redacts_api_keys(caplog: pytest.LogCaptureFixture) -> None:
    """Verify SecretRedactingFilter removes secrets from log messages and args."""
    secret = "pi_custom_super_secret_token_999"
    redactor = SecretRedactingFilter(secrets=[secret])
    configure_logging(level="INFO", secrets=[secret])

    logger = logging.getLogger("test.redaction")
    logger.addFilter(redactor)
    with caplog.at_level(logging.INFO, logger="test.redaction"):
        logger.info(
            "Using keys %s and %s and %s",
            "gsk_live_abc123456789",
            "lsv2_pt_abc123456789",
            secret,
        )

    assert "gsk_live_abc123456789" not in caplog.text
    assert "lsv2_pt_abc123456789" not in caplog.text
    assert secret not in caplog.text
    assert REDACTED_PLACEHOLDER in caplog.text
