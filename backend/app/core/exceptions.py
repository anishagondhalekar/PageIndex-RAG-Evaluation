"""Typed domain exceptions for the backend application."""


class AppError(Exception):
    """Base application error carrying an HTTP status code and machine-readable code."""

    def __init__(self, message: str, *, code: str = "app_error", status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class ValidationError(AppError):
    """Raised when caller input fails validation."""

    def __init__(self, message: str, *, code: str = "validation_error") -> None:
        super().__init__(message, code=code, status_code=400)


class FileTooLargeError(AppError):
    """Raised when an uploaded file exceeds configured size or page limits."""

    def __init__(self, message: str, *, code: str = "file_too_large") -> None:
        super().__init__(message, code=code, status_code=413)


class InvalidPDFError(AppError):
    """Raised when an uploaded file is not a valid, readable PDF."""

    def __init__(self, message: str, *, code: str = "invalid_pdf") -> None:
        super().__init__(message, code=code, status_code=400)


class NotFoundError(AppError):
    """Raised when a requested resource does not exist."""

    def __init__(self, message: str, *, code: str = "not_found") -> None:
        super().__init__(message, code=code, status_code=404)


class DatabaseError(AppError):
    """Raised when a database operation fails unexpectedly."""

    def __init__(self, message: str, *, code: str = "database_error") -> None:
        super().__init__(message, code=code, status_code=500)


class LLMConfigurationError(AppError):
    """Raised when Groq LLM credentials or model configuration are invalid."""

    def __init__(self, message: str, *, code: str = "llm_configuration_error") -> None:
        super().__init__(message, code=code, status_code=500)


class LLMCallError(AppError):
    """Raised when an upstream Groq API call fails after bounded retries."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "llm_call_error",
        status_code: int = 502,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code)


class LLMResponseError(AppError):
    """Raised when a Groq response is empty or invalid JSON."""

    def __init__(self, message: str, *, code: str = "llm_response_error") -> None:
        super().__init__(message, code=code, status_code=502)
