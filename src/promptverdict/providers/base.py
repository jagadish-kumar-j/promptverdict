"""Synchronous provider interface and shared response model."""

from __future__ import annotations

from pydantic import BaseModel


class ProviderResponse(BaseModel):
    """Response from a provider generate call."""

    text: str | None = None
    latency_ms: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    status_code: int | None = None
    retryable: bool = False
    retry_after: str | float | None = None
    finish_reason: str | None = None


class Provider:
    """Base class for all LLM providers.

    Providers are synchronous. They never raise exceptions for network or API
    failures; they record them in ProviderResponse instead.
    """

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
        timeout: float = 30.0,
        base_url: str | None = None,
    ) -> ProviderResponse:
        """Generate text for a prompt. Never raises."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any provider resources (no-op by default)."""
