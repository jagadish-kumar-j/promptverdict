"""Tests for the promptverdict run command with mocked providers.
Verifies CLI execution, exit codes, output formatting, and progress reporting.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import typer
from typer.testing import CliRunner

import promptverdict.cli as cli_module
from promptverdict.cli import app, run_command
from promptverdict.providers.base import Provider, ProviderResponse
from promptverdict.providers.fake import FakeProvider
from promptverdict.scorers import CheckResult

runner = CliRunner()

FAKE_KEY = "TESTKEY-123456"


@pytest.fixture(autouse=True)
def _isolate_runs_dir(tmp_path, monkeypatch):
    """Redirect CLI run artifacts to tmp_path so tests never write to runs/."""
    original_run_suite = cli_module.run_suite

    def _wrapped_run_suite(*args, **kwargs):
        kwargs.setdefault("runs_dir", tmp_path / "runs")
        return original_run_suite(*args, **kwargs)

    monkeypatch.setattr(cli_module, "run_suite", _wrapped_run_suite)


def _write_suite(tmp_path, text):
    path = tmp_path / "suite.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _gemini_suite():
    return """
name: suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
    temperature: 0.0
prompt_template: "Answer {question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hi"
"""


def _openai_compat_suite():
    return """
name: suite
models:
  - id: model-b
    provider: openai_compat
    model: some-model
    base_url: https://example.com
prompt_template: "Answer {question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hi"
"""


def _make_fake_provider_factory(responses):
    """Return a factory that creates FakeProviders with the given responses."""
    created = []

    def factory(name: str) -> Provider:
        provider = FakeProvider(responses=list(responses))
        created.append(provider)
        return provider

    return factory, created


def test_run_fails_fast_without_gemini_key(tmp_path, monkeypatch):
    monkeypatch.setattr("promptverdict.cli.load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code != 0
    assert "GEMINI_API_KEY" in result.output
    assert "Traceback" not in result.output


def test_run_succeeds_with_gemini_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    factory, created = _make_fake_provider_factory(
        [ProviderResponse(text="Hi Paris", finish_reason="STOP")]
    )

    result = run_command(str(suite_path), provider_factory=factory)

    assert result is None  # exits 0
    assert len(created) == 1
    assert created[0].call_count == 1


def test_run_openai_compat_fails_fast_without_key_when_no_base_url(tmp_path, monkeypatch):
    monkeypatch.setattr("promptverdict.cli.load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    suite_text = """
name: suite
models:
  - id: model-b
    provider: openai_compat
    model: gpt-4o-mini
prompt_template: "Answer {question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hi"
"""
    suite_path = _write_suite(tmp_path, suite_text)

    result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code != 0
    assert "OPENAI_API_KEY" in result.output
    assert "Traceback" not in result.output


def test_run_openai_compat_with_custom_base_url_runs_without_openai_key(tmp_path, monkeypatch):
    monkeypatch.setattr("promptverdict.cli.load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    suite_path = _write_suite(tmp_path, _openai_compat_suite())

    factory, created = _make_fake_provider_factory(
        [ProviderResponse(text="Hi from local", finish_reason="STOP")]
    )
    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 0
    assert created[0].base_urls == ["https://example.com"]


def test_run_exits_nonzero_on_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    factory, _ = _make_fake_provider_factory(
        [ProviderResponse(error="boom", status_code=400, retryable=False)]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])
    assert result.exit_code == 1
    assert "errored" in result.output


def test_run_cli_exits_nonzero_on_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    factory, _ = _make_fake_provider_factory(
        [ProviderResponse(error="boom", status_code=400, retryable=False)]
    )

    import pytest

    with pytest.raises(typer.Exit) as exc:
        run_command(str(suite_path), provider_factory=factory)
    assert exc.value.exit_code == 1


def test_run_provider_factory_called_once_per_type(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    call_count = [0]

    def factory(name: str) -> Provider:
        call_count[0] += 1
        return FakeProvider(
            responses=[ProviderResponse(text="Hi ok", finish_reason="STOP")]
        )

    result = run_command(str(suite_path), provider_factory=factory)
    assert result is None
    assert call_count[0] == 1


def test_run_providers_closed_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    closed = []

    def factory(name: str) -> Provider:
        p = FakeProvider(
            responses=[ProviderResponse(error="fail", retryable=False)]
        )
        original_close = p.close

        def close_with_tracking():
            closed.append(True)
            original_close()

        p.close = close_with_tracking
        return p

    import pytest

    with pytest.raises(typer.Exit):
        run_command(str(suite_path), provider_factory=factory)

    assert len(closed) == 1


def test_run_no_key_needed_for_non_gemini_suite(tmp_path, monkeypatch):
    """Suite without gemini models doesn't require GEMINI_API_KEY."""
    monkeypatch.setattr("promptverdict.cli.load_dotenv", lambda **kwargs: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    suite_text = """
name: suite
models:
  - id: model-b
    provider: openai_compat
    model: gpt-4o-mini
prompt_template: "Answer {question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hi"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    result = runner.invoke(app, ["run", str(suite_path)])
    assert result.exit_code != 0
    assert "OPENAI_API_KEY" in result.output
    assert "GEMINI_API_KEY" not in result.output


def test_run_progress_printed_to_stderr_and_summary_to_stdout(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    factory, _ = _make_fake_provider_factory(
        [ProviderResponse(text="Hi there", latency_ms=1400.0, finish_reason="STOP")]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 0
    # Progress is on stderr showing status pass
    assert "[1/1] case-1 model-a: pass (1.4s)" in result.stderr
    # Final summary is on stdout
    assert "Run complete: suite, 1 results (1 passed, 0 failed, 0 errored, 0 incomplete)" in result.stdout
    assert "Run complete" not in result.stderr


def test_run_progress_scrubs_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())

    factory, _ = _make_fake_provider_factory(
        [
            ProviderResponse(
                error=f'{{"error": {{"message": "rate limit for {FAKE_KEY}"}}}}',
                status_code=400,
                retryable=False,
            )
        ]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code != 0
    assert FAKE_KEY not in result.stderr
    assert FAKE_KEY not in result.stdout
    assert "[REDACTED]" in result.stderr
    assert "[1/1] case-1 model-a: error:" in result.stderr


def test_extract_short_reason_json_and_plain():
    from promptverdict.cli import _extract_short_reason

    # JSON with error.message
    json_err = '{"error": {"code": 400, "message": "API key expired", "status": "INVALID"}}'
    assert _extract_short_reason(json_err) == "API key expired"

    # JSON with top-level message
    json_simple = '{"message": "Quota exceeded"}'
    assert _extract_short_reason(json_simple) == "Quota exceeded"

    # Plain text
    plain = "Connection reset by peer\nSecond line"
    assert _extract_short_reason(plain) == "Connection reset by peer Second line"

    # Truncated to 100 chars
    long_msg = "X" * 150
    assert len(_extract_short_reason(long_msg)) == 100


def test_cli_exits_nonzero_on_check_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_path = _write_suite(tmp_path, _gemini_suite())  # check contains "Hi"

    factory, _ = _make_fake_provider_factory(
        [ProviderResponse(text="Does not match", latency_ms=100.0, finish_reason="STOP")]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 1
    assert "1 failed" in result.stdout
    assert "[1/1] case-1 model-a: fail:" in result.stderr


def test_cli_exits_zero_on_incomplete_run(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_text = """
name: judge-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hello"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    factory, _ = _make_fake_provider_factory(
        [ProviderResponse(text="Hello!", latency_ms=100.0, finish_reason="STOP")]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory), \
         patch("promptverdict.runner.score_check", return_value=CheckResult(type="custom", status="skipped", score=None, reason="skipped check")):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 0
    assert "1 incomplete" in result.stdout
    assert "[1/1] case-1 model-a: incomplete (0.1s)" in result.stderr


def test_cli_runs_llm_judge_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    suite_text = """
name: judge-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: llm_judge
        criteria: "friendly"
        judge_model: model-a
"""
    suite_path = _write_suite(tmp_path, suite_text)
    factory, _ = _make_fake_provider_factory(
        [
            ProviderResponse(text="Hello!", latency_ms=100.0, finish_reason="STOP"),
            ProviderResponse(
                text='{"verdict": "pass", "reason": "friendly tone"}',
                latency_ms=50.0,
                finish_reason="STOP",
            ),
        ]
    )

    with patch("promptverdict.cli._default_provider_factory", side_effect=factory):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 0
    assert "1 passed" in result.stdout
    assert "[1/1] case-1 model-a: pass (0.1s)" in result.stderr
