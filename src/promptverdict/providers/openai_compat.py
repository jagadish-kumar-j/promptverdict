"""OpenAI-compatible provider using httpx.Client (synchronous, no async).
Supports OpenAI and custom base_url endpoints via /chat/completions.
"""

from __future__ import annotations

import os
import time

import httpx

from ..redact import scrub_secret
from .base import Provider, ProviderResponse

_OPENAI_DEFAULT_BASE = "https://api.openai.com/v1"
_ERROR_BODY_MAX = 500
_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def _truncate(text: str | None, limit: int = _ERROR_BODY_MAX) -> str | None:
    if text is None:
        return None
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def _extract_content_text(content: object) -> str | None:
    """Normalize string or content-block list returned in message.content."""
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text_part = item.get("text")
                if isinstance(text_part, str) and text_part:
                    parts.append(text_part)
        joined = "".join(parts)
        return joined if joined else None
    return None


class OpenAICompatProvider(Provider):
    """Provider for OpenAI and OpenAI-compatible /chat/completions APIs."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        if api_key is None:
            api_key = os.environ.get("OPENAI_API_KEY")
        self._api_key = api_key or None
        self._default_base_url = base_url
        self._transport = transport

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
        timeout: float = 30.0,
        base_url: str | None = None,
    ) -> ProviderResponse:
        effective_base = (base_url or self._default_base_url or _OPENAI_DEFAULT_BASE).rstrip("/")
        if effective_base == _OPENAI_DEFAULT_BASE and not self._api_key:
            return ProviderResponse(
                error="OPENAI_API_KEY is required when using the default OpenAI endpoint",
                status_code=None,
                retryable=False,
            )

        url = f"{effective_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }

        latency_ms = 0.0
        try:
            with httpx.Client(timeout=timeout, transport=self._transport) as client:
                start = time.perf_counter()
                try:
                    response = client.post(url, headers=headers, json=body)
                finally:
                    latency_ms = (time.perf_counter() - start) * 1000.0
        except httpx.TimeoutException:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret(f"request timed out after {timeout}s", self._api_key),
                status_code=None,
                retryable=True,
            )
        except httpx.TransportError as exc:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret(f"connection error: {exc}", self._api_key),
                status_code=None,
                retryable=True,
            )

        if not response.is_success:
            body_text = _truncate(response.text)
            status_code = response.status_code
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret(body_text, self._api_key),
                status_code=status_code,
                retryable=status_code in _RETRYABLE_STATUSES,
                retry_after=response.headers.get("Retry-After"),
            )

        try:
            data = response.json()
        except ValueError:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("invalid JSON response from OpenAI-compatible API", self._api_key),
                status_code=response.status_code,
            )

        choices = data.get("choices") or []
        if not choices:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("no choices returned by OpenAI-compatible API", self._api_key),
                status_code=response.status_code,
                finish_reason="no_choices",
            )

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        message = choice.get("message") or {}
        text = _extract_content_text(message.get("content"))

        if not text:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("empty text returned by OpenAI-compatible API", self._api_key),
                status_code=response.status_code,
                finish_reason=str(finish_reason) if finish_reason else "empty",
            )

        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("completion_tokens")

        return ProviderResponse(
            text=text,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=None,
            status_code=response.status_code,
            finish_reason=str(finish_reason) if finish_reason else None,
        )

    def close(self) -> None:
        """No persistent resources to close for httpx.Client per-request usage."""
