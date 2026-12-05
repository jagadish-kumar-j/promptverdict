"""Tests for OpenAICompatProvider using mocked HTTP transport.
Covers /chat/completions payloads, custom base_url, retries, errors, and scrubbing.
"""

from __future__ import annotations

import json

import httpx

from promptverdict.providers.openai_compat import OpenAICompatProvider

FAKE_KEY = "sk-test-openai-123456"


def test_openai_compat_success_and_usage():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Paris"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    provider = OpenAICompatProvider(
        api_key=FAKE_KEY,
        transport=httpx.MockTransport(handler),
    )
    resp = provider.generate("Capital?", model="gpt-4o-mini", temperature=0.2)

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["auth"] == f"Bearer {FAKE_KEY}"
    assert captured["body"] == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Capital?"}],
        "temperature": 0.2,
    }
    assert resp.error is None
    assert resp.text == "Paris"
    assert resp.input_tokens == 12
    assert resp.output_tokens == 4
    assert resp.finish_reason == "stop"
    assert resp.status_code == 200


def test_openai_compat_custom_base_url_without_key():
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["has_auth"] = "Authorization" in request.headers
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": [{"type": "text", "text": "Hello local"}]},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    provider = OpenAICompatProvider(
        api_key="",
        transport=httpx.MockTransport(handler),
    )
    resp = provider.generate(
        "Hi",
        model="llama3.2",
        base_url="http://localhost:11434/v1/",
    )

    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["has_auth"] is False
    assert resp.error is None
    assert resp.text == "Hello local"


def test_openai_compat_requires_key_for_default_endpoint(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAICompatProvider()
    resp = provider.generate("Hi", model="gpt-4o-mini")

    assert resp.text is None
    assert resp.error is not None
    assert "OPENAI_API_KEY" in resp.error
    assert resp.retryable is False


def test_openai_compat_429_captures_retry_after_and_scrubs_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "15"},
            json={"error": {"message": f"rate limited for {FAKE_KEY}"}},
        )

    provider = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(handler))
    resp = provider.generate("Hi", model="gpt-4o-mini")

    assert resp.status_code == 429
    assert resp.retryable is True
    assert resp.retry_after == "15"
    assert resp.error is not None
    assert FAKE_KEY not in resp.error
    assert "[REDACTED]" in resp.error


def test_openai_compat_handles_timeout_transport_and_bad_payloads():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    p_timeout = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(timeout_handler))
    r_timeout = p_timeout.generate("Hi", model="m")
    assert r_timeout.retryable is True
    assert "timed out" in (r_timeout.error or "").lower()

    def conn_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed {FAKE_KEY}")

    p_conn = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(conn_handler))
    r_conn = p_conn.generate("Hi", model="m")
    assert r_conn.retryable is True
    assert FAKE_KEY not in (r_conn.error or "")

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{bad-json")

    p_bad = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(bad_json_handler))
    r_bad = p_bad.generate("Hi", model="m")
    assert "invalid JSON" in (r_bad.error or "")

    def empty_choices_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    p_empty = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(empty_choices_handler))
    r_empty = p_empty.generate("Hi", model="m")
    assert r_empty.finish_reason == "no_choices"
    assert "no choices" in (r_empty.error or "").lower()

    def empty_text_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})

    p_blank = OpenAICompatProvider(api_key=FAKE_KEY, transport=httpx.MockTransport(empty_text_handler))
    r_blank = p_blank.generate("Hi", model="m")
    assert r_blank.finish_reason == "length"
    assert "empty text" in (r_blank.error or "").lower()
