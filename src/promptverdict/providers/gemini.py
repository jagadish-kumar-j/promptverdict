"""Gemini provider using httpx.Client (synchronous, no async).
Measures HTTP latency and communicates with Google Gemini API.
"""

from __future__ import annotations

import time

import httpx

from ..redact import scrub_secret
from .base import Provider, ProviderResponse

_GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_ERROR_BODY_MAX = 500


def _truncate(text: str | None, limit: int = _ERROR_BODY_MAX) -> str | None:
    if text is None:
        return None
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


class GeminiProvider(Provider):
    """Provider for the Gemini API over httpx.Client."""

    def __init__(self, api_key: str | None = None, transport: httpx.BaseTransport | None = None):
        if api_key is None:
            import os

            api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiProvider")
        self._api_key = api_key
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
        model_name = model
        if model_name.startswith("models/"):
            model_name = model_name[len("models/"):]

        url = f"{_GEMINI_BASE}/{model_name}:generateContent"
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature},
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
            retryable = status_code in {429, 500, 502, 503, 504}
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret(body_text, self._api_key),
                status_code=status_code,
                retryable=retryable,
                retry_after=response.headers.get("Retry-After"),
            )

        try:
            data = response.json()
        except ValueError:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("invalid JSON response from Gemini", self._api_key),
                status_code=response.status_code,
            )

        # Safety block check from prompt feedback.
        prompt_feedback = data.get("promptFeedback")
        if prompt_feedback and prompt_feedback.get("blockReason"):
            reason = prompt_feedback.get("blockReason", "unknown")
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret(f"safety block: {reason}", self._api_key),
                status_code=response.status_code,
                finish_reason=str(reason),
            )

        candidates = data.get("candidates") or []
        if not candidates:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("no candidates returned by Gemini", self._api_key),
                status_code=response.status_code,
                finish_reason="no_candidates",
            )

        candidate = candidates[0]
        finish_reason = candidate.get("finishReason")

        # Join all text parts.
        parts = []
        content = candidate.get("content") or {}
        for part in content.get("parts") or []:
            text_part = part.get("text")
            if text_part:
                parts.append(text_part)
        text = "".join(parts) if parts else None

        if not text:
            return ProviderResponse(
                latency_ms=latency_ms,
                error=scrub_secret("empty text returned by Gemini", self._api_key),
                status_code=response.status_code,
                finish_reason=str(finish_reason) if finish_reason else "empty",
            )

        # Token usage.
        usage = data.get("usageMetadata") or {}
        input_tokens = usage.get("promptTokenCount")
        output_tokens = usage.get("candidatesTokenCount")
        thoughts_tokens = usage.get("thoughtsTokenCount")
        if thoughts_tokens is not None and output_tokens is not None:
            output_tokens = int(output_tokens) + int(thoughts_tokens)
        elif thoughts_tokens is not None:
            output_tokens = int(thoughts_tokens)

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
