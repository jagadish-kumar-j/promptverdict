"""Tests for the FakeProvider (scripted provider for tests)."""

from __future__ import annotations

from promptverdict.providers.base import ProviderResponse
from promptverdict.providers.fake import FakeProvider


def test_fake_provider_default_responses():
    provider = FakeProvider()
    response = provider.generate("hello", model="fake-model")

    assert response.text == "fake response for fake-model"
    assert response.error is None
    assert provider.call_count == 1
    assert provider.prompts == ["hello"]


def test_fake_provider_scripted_responses():
    responses = [
        ProviderResponse(text="first"),
        ProviderResponse(text="second", error="boom", retryable=True),
    ]
    provider = FakeProvider(responses=responses)

    r1 = provider.generate("p1", model="m")
    assert r1.text == "first"
    assert r1.error is None

    r2 = provider.generate("p2", model="m")
    assert r2.text == "second"
    assert r2.error == "boom"
    assert r2.retryable is True

    assert provider.call_count == 2
    assert provider.prompts == ["p1", "p2"]


def test_fake_provider_scripted_exception():
    provider = FakeProvider(responses=[ValueError("scripted failure")])
    response = provider.generate("p", model="m")

    assert response.text is None
    assert response.error == "scripted failure"
    assert response.retryable is False


def test_fake_provider_simulated_429():
    response = ProviderResponse(
        error="rate limited",
        status_code=429,
        retryable=True,
    )
    provider = FakeProvider(responses=[response])
    result = provider.generate("p", model="m")

    assert result.status_code == 429
    assert result.retryable is True
    assert provider.call_count == 1


def test_fake_provider_simulated_503():
    response = ProviderResponse(
        error="service unavailable",
        status_code=503,
        retryable=True,
    )
    provider = FakeProvider(responses=[response])
    result = provider.generate("p", model="m")

    assert result.status_code == 503
    assert result.retryable is True


def test_fake_provider_close():
    provider = FakeProvider()
    provider.generate("p", model="m")
    provider.close()
    assert provider.closed is True
