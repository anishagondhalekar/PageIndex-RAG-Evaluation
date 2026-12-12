"""Logging configuration with automatic API-key and secret redaction."""

import logging
import re
from typing import Iterable

REDACTED_PLACEHOLDER = "[REDACTED]"
_KEY_PATTERN = re.compile(
    r"(?:gsk_[A-Za-z0-9_\-]{8,}|lsv2_[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]{8,})"
)


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips configured secrets and common API token patterns."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)

    def redact(self, text: str) -> str:
        """Replace known secret literals and API key prefixes in text."""
        cleaned = _KEY_PATTERN.sub(REDACTED_PLACEHOLDER, text)
        for secret in self._secrets:
            if secret in cleaned:
                cleaned = cleaned.replace(secret, REDACTED_PLACEHOLDER)
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact secrets from log message and formatted arguments."""
        if isinstance(record.msg, str):
            record.msg = self.redact(record.msg)
        else:
            record.msg = self.redact(str(record.msg))

        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self.redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact(a) if isinstance(a, str) else a
                    for a in record.args
                )
        return True


def configure_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> SecretRedactingFilter:
    """Configure root logging with secret redaction and return the active filter."""
    redactor = SecretRedactingFilter(secrets=secrets)
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
        root_logger.addHandler(handler)

    for handler in root_logger.handlers:
        handler.filters = [f for f in handler.filters if not isinstance(f, SecretRedactingFilter)]
        handler.addFilter(redactor)

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx"):
        target = logging.getLogger(logger_name)
        target.filters = [f for f in target.filters if not isinstance(f, SecretRedactingFilter)]
        target.addFilter(redactor)

    return redactor
