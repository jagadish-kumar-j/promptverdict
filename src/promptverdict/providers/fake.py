"""Fake provider for tests with scripted responses and errors.
Provides simulated responses and records invocation parameters for assertions.
"""

from __future__ import annotations

from typing import Iterable

from ..redact import scrub_secret
from .base import Provider, ProviderResponse


class FakeProvider(Provider):
    """Scripted provider for tests.

    Feeds a fixed sequence of ProviderResponse objects or exceptions on each
    generate() call. Tracks every prompt and call count for assertions.
    """

    def __init__(
        self,
        responses: Iterable[ProviderResponse | Exception] | None = None,
        *,
        latency_ms: float = 1.0,
        input_tokens: int | None = 10,
        output_tokens: int | None = 5,
    ):
        self._responses: list[ProviderResponse | Exception] = list(responses or [])
        self.latency_ms = latency_ms
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.prompts: list[str] = []
        self.temperatures: list[float] = []
        self.models: list[str] = []
        self.base_urls: list[str | None] = []
        self.call_count = 0
        self.closed = False

    def generate(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float = 0.0,
        timeout: float = 30.0,
        base_url: str | None = None,
    ) -> ProviderResponse:
        self.prompts.append(prompt)
        self.temperatures.append(temperature)
        self.models.append(model)
        self.base_urls.append(base_url)
        self.call_count += 1

        if not self._responses:
            return ProviderResponse(
                text=f"fake response for {model}",
                latency_ms=self.latency_ms,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            )

        item = self._responses.pop(0)
        if isinstance(item, Exception):
            return ProviderResponse(
                error=scrub_secret(str(item), None),
                status_code=None,
                retryable=False,
            )
        return item

    def close(self) -> None:
        self.closed = True
