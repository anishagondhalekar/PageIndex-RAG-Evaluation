"""Application settings loaded from environment variables via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Return the repository root directory containing backend/."""
    return Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed application settings driven by environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=(_default_project_root() / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "RAG Comparative Evaluation"
    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000"

    # Storage (kept outside any web root)
    database_path: Path = Field(default_factory=lambda: _default_project_root() / "data" / "app.db")
    upload_dir: Path = Field(default_factory=lambda: _default_project_root() / "data" / "uploads")
    index_dir: Path = Field(default_factory=lambda: _default_project_root() / "data" / "indexes")
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)
    max_upload_pages: int = Field(default=250, ge=1, le=5000)

    # LLM Provider (Groq only via OpenAI-compatible client)
    groq_api_key: SecretStr = Field(default=SecretStr(""))
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_generation_model: str = "openai/gpt-oss-20b"
    groq_judge_model: str = "openai/gpt-oss-120b"
    generation_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    generation_max_tokens: int = Field(default=1024, ge=1, le=8192)
    max_context_tokens: int = Field(default=3000, ge=100, le=32000)
    request_timeout_seconds: int = Field(default=60, ge=1, le=600)

    # Local Embeddings (Groq is NOT used for embeddings)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = Field(default=384, ge=1)

    # Vector RAG Settings
    vector_chunk_size: int = Field(default=1000, ge=100, le=10000)
    vector_chunk_overlap: int = Field(default=200, ge=0, le=5000)
    vector_top_k: int = Field(default=5, ge=1, le=50)

    # Hierarchical RAG Settings
    hierarchical_summary_max_words: int = Field(default=60, ge=10, le=500)
    hierarchical_stage1_sections: int = Field(default=3, ge=1, le=20)
    hierarchical_stage2_leaves: int = Field(default=5, ge=1, le=50)

    # PageIndex Settings
    pageindex_mode: Literal["hosted", "self_hosted", "cloud", "local"] = "hosted"
    pageindex_api_key: SecretStr = Field(default=SecretStr(""))
    pageindex_max_nodes: int = Field(default=4, ge=1, le=20)
    pageindex_summary_max_words: int = Field(default=60, ge=10, le=500)

    # LangSmith Evaluation Settings
    langsmith_api_key: SecretStr = Field(default=SecretStr(""))
    langsmith_project: str = "rag-comparative-eval"
    langsmith_tracing: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @field_validator("database_path", "upload_dir", "index_dir", mode="before")
    @classmethod
    def _coerce_path(cls, value: Any) -> Path:
        """Convert string paths to Path objects, resolving relative paths from project root."""
        p = value if isinstance(value, Path) else Path(str(value))
        if not p.is_absolute():
            return (_default_project_root() / p).resolve()
        return p

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "Settings":
        """Validate cross-field invariants."""
        if self.vector_chunk_overlap >= self.vector_chunk_size:
            raise ValueError("vector_chunk_overlap must be strictly less than vector_chunk_size")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed PDF upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def secret_values(self) -> list[str]:
        """Return non-empty configured secret values for log redaction."""
        secrets: list[str] = []
        for field in (self.groq_api_key, self.pageindex_api_key, self.langsmith_api_key):
            raw = field.get_secret_value().strip()
            if raw and not raw.startswith("your_"):
                secrets.append(raw)
        return secrets

    def safe_summary(self) -> dict[str, Any]:
        """Return a safe, redaction-verified summary of settings without secret values."""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "log_level": self.log_level,
            "groq_configured": bool(self.groq_api_key.get_secret_value().strip()),
            "pageindex_configured": bool(self.pageindex_api_key.get_secret_value().strip()),
            "langsmith_configured": bool(self.langsmith_api_key.get_secret_value().strip()),
            "groq_generation_model": self.groq_generation_model,
            "groq_judge_model": self.groq_judge_model,
            "embedding_model": self.embedding_model,
            "max_context_tokens": self.max_context_tokens,
            "generation_max_tokens": self.generation_max_tokens,
            "generation_temperature": self.generation_temperature,
            "request_timeout_seconds": self.request_timeout_seconds,
            "max_upload_size_mb": self.max_upload_size_mb,
            "max_upload_pages": self.max_upload_pages,
            "pageindex_mode": self.pageindex_mode,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application Settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear cached Settings instance (primarily for testing)."""
    get_settings.cache_clear()
