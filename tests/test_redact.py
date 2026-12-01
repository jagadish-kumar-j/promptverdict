"""Tests for shared secret redaction helpers in redact.py.
Covers explicit secret scrubbing and environment-variable key redaction.
"""

from __future__ import annotations

from promptverdict.redact import scrub_keys, scrub_secret


def test_scrub_secret_replaces_all_occurrences():
    text = "failed with key SECRET-123 and again SECRET-123"
    assert scrub_secret(text, "SECRET-123") == "failed with key [REDACTED] and again [REDACTED]"


def test_scrub_secret_handles_none_and_empty():
    assert scrub_secret(None, "SECRET-123") is None
    assert scrub_secret("", "SECRET-123") == ""
    assert scrub_secret("plain text", None) == "plain text"
    assert scrub_secret("plain text", "") == "plain text"


def test_scrub_keys_redacts_configured_env_vars(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-secret-gemini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")

    raw = "errors: AIzaSy-secret-gemini and sk-secret-openai"
    assert scrub_keys(raw) == "errors: [REDACTED] and [REDACTED]"


def test_scrub_keys_ignores_missing_and_short_values(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "abc")

    raw = "short abc should stay intact"
    assert scrub_keys(raw) == raw


def test_scrub_keys_supports_custom_env_vars(monkeypatch):
    monkeypatch.setenv("CUSTOM_TOKEN", "tok-9999")
    assert scrub_keys("leak tok-9999", env_vars=("CUSTOM_TOKEN",)) == "leak [REDACTED]"
