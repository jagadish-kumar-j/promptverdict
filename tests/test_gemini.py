"""Tests for the Gemini provider (mocked transport, no real network)."""

from __future__ import annotations

import json

import httpx

from promptverdict.providers.gemini import GeminiProvider

FAKE_KEY = "TESTKEY-123456"


def _success_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == FAKE_KEY
        assert "TESTKEY-123456" not in str(request.url)
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Hello"},
                            {"text": " world"},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 2,
            },
        }
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def _no_candidates_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": []})

    return httpx.MockTransport(handler)


def _safety_block_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "promptFeedback": {"blockReason": "SAFETY"},
                "candidates": [],
            },
        )

    return httpx.MockTransport(handler)


def _empty_text_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"parts": []},
                        "finishReason": "MAX_TOKENS",
                    }
                ]
            },
        )

    return httpx.MockTransport(handler)


def _http_error_transport(status_code: int = 500):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={"error": {"message": "internal error", "details": ["TESTKEY-123456"]}},
        )

    return httpx.MockTransport(handler)


def _timeout_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("read timed out")

    return httpx.MockTransport(handler)


def _malformed_json_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not json")

    return httpx.MockTransport(handler)


def test_gemini_success_joins_parts_and_counts_thinking():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_success_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro", temperature=0.7)

    assert response.text == "Hello world"
    assert response.error is None
    assert response.finish_reason == "STOP"
    assert response.input_tokens == 5
    # candidatesTokenCount (3) + thoughtsTokenCount (2) = 5
    assert response.output_tokens == 5
    assert response.status_code == 200


def test_gemini_no_candidates_is_recorded_error():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_no_candidates_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.text is None
    assert response.error is not None
    assert "no candidates" in response.error.lower()
    assert response.status_code == 200


def test_gemini_safety_block_is_recorded_error():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_safety_block_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.text is None
    assert response.error is not None
    assert "safety" in response.error.lower()
    assert response.finish_reason == "SAFETY"


def test_gemini_empty_text_with_max_tokens_keeps_text_and_reason():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_empty_text_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.text is None
    assert response.error is not None
    assert "empty text" in response.error.lower()
    assert response.finish_reason == "MAX_TOKENS"


def test_gemini_http_error_truncates_and_scrubs_key():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_http_error_transport(500))
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.text is None
    assert response.error is not None
    assert "TESTKEY-123456" not in response.error
    assert response.status_code == 500
    assert response.retryable is True


def test_gemini_timeout_is_retryable():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_timeout_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.error is not None
    assert "timed out" in response.error.lower()
    assert "TESTKEY-123456" not in response.error
    assert response.status_code is None
    assert response.retryable is True


def test_gemini_malformed_json_is_recorded_error():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_malformed_json_transport())
    response = provider.generate("Say hi", model="gemini-1.5-pro")

    assert response.text is None
    assert response.error is not None
    assert "invalid JSON" in response.error
    assert "TESTKEY-123456" not in response.error


def test_gemini_strips_models_prefix():
    provider = GeminiProvider(api_key=FAKE_KEY, transport=_success_transport())
    response = provider.generate("Say hi", model="models/gemini-1.5-pro")

    assert response.error is None
    assert response.text == "Hello world"


def test_gemini_key_never_in_error_text():
    """Force multiple failure paths and assert the key is scrubbed everywhere."""
    transports = [
        _http_error_transport(429),
        _timeout_transport(),
        _malformed_json_transport(),
    ]
    for transport in transports:
        provider = GeminiProvider(api_key=FAKE_KEY, transport=transport)
        response = provider.generate("prompt", model="gemini-1.5-pro")
        serialized = response.model_dump_json()
        assert "TESTKEY-123456" not in serialized, serialized
        assert response.error is not None


def test_gemini_key_in_header_not_url():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["header"] = request.headers.get("x-goog-api-key")
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                ]
            },
        )

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro")

    assert response.error is None
    assert captured["header"] == FAKE_KEY
    assert "TESTKEY-123456" not in captured["url"]


def test_gemini_temperature_reaches_request_payload():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                ]
            },
        )

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro", temperature=0.7)

    assert response.error is None
    assert captured["body"]["generationConfig"]["temperature"] == 0.7


def test_gemini_measures_latency_at_least_40ms():
    import time

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.05)  # 50 ms
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                ]
            },
        )

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro")

    assert response.error is None
    assert response.latency_ms >= 40.0


def test_gemini_timeout_has_positive_latency():
    import time

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.01)
        raise httpx.TimeoutException("timed out")

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro")

    assert response.error is not None
    assert response.latency_ms > 0.0


def test_gemini_http_error_has_positive_latency():
    import time

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(0.01)
        return httpx.Response(
            500,
            json={"error": {"message": "internal error", "details": ["TESTKEY-123456"]}},
        )

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro")

    assert response.error is not None
    assert response.latency_ms > 0.0


def test_gemini_captures_retry_after_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "12"},
            json={"error": {"message": "rate limited"}},
        )

    provider = GeminiProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    response = provider.generate("hi", model="gemini-1.5-pro")

    assert response.status_code == 429
    assert response.retryable is True
    assert response.retry_after == "12"
