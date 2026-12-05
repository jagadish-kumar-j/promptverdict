"""Tests for the runner: case/model execution, retries, and run saving.
Verifies suite execution lifecycle, retry backoff, check scoring, and persistence.
"""

from __future__ import annotations

import json
import re
from unittest.mock import patch

from promptverdict.providers.base import Provider, ProviderResponse
from promptverdict.providers.fake import FakeProvider
from promptverdict.scorers import CheckResult
from promptverdict.runner import (
    CaseResult,
    RunResult,
    _parse_retry_after,
    _promptverdict_version,
    _render_prompt,
    run_suite,
)

FILENAME_RE = re.compile(r"^\d{8}T\d{12}Z\.json$")


def _write_suite(tmp_path, text):
    path = tmp_path / "suite.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _gemini_suite():
    return """
name: test-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
    temperature: 0.5
prompt_template: "Answer {question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: contains
        value: "Hi"
"""


def test_render_prompt_simple():
    assert _render_prompt("Hello {name}", {"name": "World"}) == "Hello World"


def test_run_creates_one_result_per_case_model(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    responses = [
        ProviderResponse(text="Paris", finish_reason="STOP"),
    ]
    provider = FakeProvider(responses=responses)

    def factory(name: str) -> Provider:
        assert name == "gemini"
        return provider

    result = run_suite(str(suite_path), factory, runs_dir=tmp_path / "runs")

    assert isinstance(result, RunResult)
    assert result.suite_name == "test-suite"
    assert len(result.results) == 1
    cr = result.results[0]
    assert cr.case_id == "case-1"
    assert cr.model_id == "model-a"
    assert cr.provider == "gemini"
    assert cr.model == "gemini-1.5-pro"
    assert cr.temperature == 0.5
    assert cr.prompt == "Answer Hi"
    assert cr.text == "Paris"
    assert cr.error is None
    assert cr.finish_reason == "STOP"


def test_run_saves_json_with_windows_safe_filename(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(
        responses=[ProviderResponse(text="ok", finish_reason="STOP")]
    )

    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")

    runs_dir = tmp_path / "runs"
    files = list(runs_dir.iterdir())
    assert len(files) == 1
    assert FILENAME_RE.match(files[0].name), files[0].name

    data = json.loads(files[0].read_text())
    assert data["suite_name"] == "test-suite"
    assert "promptverdict_version" in data
    assert "created_at" in data
    assert len(data["results"]) == 1


def test_run_records_error_without_crashing(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    def failing_provider(name: str) -> Provider:
        return FakeProvider(responses=[ValueError("boom")])

    result = run_suite(
        str(suite_path), failing_provider, runs_dir=tmp_path / "runs"
    )

    assert len(result.results) == 1
    cr = result.results[0]
    assert cr.error is not None
    assert "boom" in cr.error
    assert cr.attempts == 1
    assert result.error_count == 1


def test_run_fail_then_succeed_records_attempts_2(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    responses = [
        ProviderResponse(error="rate limited", status_code=429, retryable=True),
        ProviderResponse(text="success", finish_reason="STOP"),
    ]
    provider = FakeProvider(responses=responses)

    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")

    cr = result.results[0]
    assert cr.attempts == 2
    assert cr.text == "success"
    assert cr.error is None


def test_run_no_retry_on_non_retryable_4xx(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    responses = [
        ProviderResponse(
            error="bad request",
            status_code=400,
            retryable=False,
        ),
    ]
    provider = FakeProvider(responses=responses)
    sleep_calls = []

    def fake_sleep(seconds):
        sleep_calls.append(seconds)

    result = run_suite(
        str(suite_path),
        lambda name: provider,
        sleep=fake_sleep,
        runs_dir=tmp_path / "runs",
    )

    cr = result.results[0]
    assert cr.error == "bad request"
    assert cr.attempts == 1
    assert sleep_calls == []  # no sleep for non-retryable


def test_run_retries_with_injected_sleep(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    responses = [
        ProviderResponse(error="rate limited", status_code=429, retryable=True),
        ProviderResponse(error="rate limited", status_code=429, retryable=True),
        ProviderResponse(text="ok", finish_reason="STOP"),
    ]
    provider = FakeProvider(responses=responses)
    sleep_calls = []

    def fake_sleep(seconds):
        sleep_calls.append(seconds)

    result = run_suite(
        str(suite_path),
        lambda name: provider,
        sleep=fake_sleep,
        max_attempts=3,
        runs_dir=tmp_path / "runs",
    )

    cr = result.results[0]
    assert cr.attempts == 3
    assert cr.text == "ok"
    assert cr.error is None
    # Two sleeps (after attempt 1 and 2), none after final attempt 3
    assert len(sleep_calls) == 2


def test_run_max_attempts_exhausted_records_error(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())

    responses = [
        ProviderResponse(error="rate limited", status_code=429, retryable=True),
        ProviderResponse(error="rate limited", status_code=429, retryable=True),
        ProviderResponse(error="still failing", status_code=429, retryable=True),
    ]
    provider = FakeProvider(responses=responses)
    sleep_calls = []

    def fake_sleep(seconds):
        sleep_calls.append(seconds)

    result = run_suite(
        str(suite_path),
        lambda name: provider,
        sleep=fake_sleep,
        max_attempts=3,
        runs_dir=tmp_path / "runs",
    )

    cr = result.results[0]
    assert cr.attempts == 3
    assert cr.error == "still failing"
    assert result.error_count == 1
    # Sleeps after attempt 1 and 2 only
    assert len(sleep_calls) == 2


def test_retry_after_ignores_invalid_values():
    assert _parse_retry_after("abc") is None
    assert _parse_retry_after("-5") is None
    assert _parse_retry_after("") is None
    assert _parse_retry_after(None) is None


def test_retry_after_caps_at_60():
    assert _parse_retry_after("120") == 60.0
    assert _parse_retry_after("30") == 30.0
    assert _parse_retry_after("0") == 0.0


def test_promptverdict_version_has_fallback():
    v = _promptverdict_version()
    assert isinstance(v, str)
    assert len(v) > 0


def test_run_filenames_contain_no_colons(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(responses=[ProviderResponse(text="ok", finish_reason="STOP")])
    run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    files = list((tmp_path / "runs").iterdir())
    assert len(files) == 1
    assert ":" not in files[0].name


def test_run_temperature_reaches_generate(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())  # has temperature: 0.5
    provider = FakeProvider(responses=[ProviderResponse(text="ok", finish_reason="STOP")])
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert provider.temperatures == [0.5]
    assert result.results[0].temperature == 0.5


def test_run_suite_closes_providers_on_failure(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(responses=[ProviderResponse(error="fail", retryable=False)])
    run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert provider.closed is True


def test_fake_key_not_leaked_in_results_errors_and_saved_json(tmp_path):
    from promptverdict.providers.gemini import GeminiProvider
    import httpx

    fake_key = "TESTKEY-123456"
    suite_path = _write_suite(tmp_path, _gemini_suite())

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"error": {"message": f"leak {fake_key}", "details": [fake_key]}},
        )

    provider = GeminiProvider(api_key=fake_key, transport=httpx.MockTransport(handler))
    runs_dir = tmp_path / "runs"
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=runs_dir)

    # 1. Not in case results
    assert len(result.results) == 1
    cr = result.results[0]
    assert fake_key not in (cr.text or "")
    assert fake_key not in cr.prompt

    # 2. Not in errors
    assert cr.error is not None
    assert fake_key not in cr.error
    assert "[REDACTED]" in cr.error

    # 3. Not in saved JSON
    files = list(runs_dir.glob("*.json"))
    assert len(files) == 1
    saved_content = files[0].read_text(encoding="utf-8")
    assert fake_key not in saved_content


def test_run_saves_latency_matching_provider(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(
        responses=[ProviderResponse(text="ok", latency_ms=123.4, finish_reason="STOP")]
    )
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    # Saved latency is rounded to whole milliseconds
    assert result.results[0].latency_ms == 123.0

    runs_dir = tmp_path / "runs"
    saved_file = list(runs_dir.glob("*.json"))[0]
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert saved_data["results"][0]["latency_ms"] == 123.0


def test_run_stores_final_attempt_latency_on_retry(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    responses = [
        ProviderResponse(error="rate limited", status_code=429, retryable=True, latency_ms=10.0),
        ProviderResponse(text="ok", finish_reason="STOP", latency_ms=42.0),
    ]
    provider = FakeProvider(responses=responses)
    result = run_suite(
        str(suite_path),
        lambda name: provider,
        sleep=lambda s: None,
        runs_dir=tmp_path / "runs",
    )
    assert result.results[0].attempts == 2
    assert result.results[0].latency_ms == 42.0

    runs_dir = tmp_path / "runs"
    saved_file = list(runs_dir.glob("*.json"))[0]
    saved_data = json.loads(saved_file.read_text(encoding="utf-8"))
    assert saved_data["results"][0]["latency_ms"] == 42.0


def test_run_progress_callback_exception_does_not_abort_run(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(responses=[ProviderResponse(text="ok", finish_reason="STOP")])

    def broken_callback(i, total, cr):
        raise RuntimeError("callback explosion")

    result = run_suite(
        str(suite_path),
        lambda name: provider,
        runs_dir=tmp_path / "runs",
        on_progress=broken_callback,
    )
    assert len(result.results) == 1
    assert result.results[0].text == "ok"


def test_old_run_file_loads_with_none_status():
    old_json = {
        "case_id": "case-1",
        "model_id": "model-a",
        "provider": "gemini",
        "model": "gemini-1.5-pro",
        "attempts": 1,
        "prompt": "prompt",
        "text": "Paris",
    }
    cr = CaseResult.model_validate(old_json)
    assert cr.status is None
    assert cr.checks == []


def test_status_precedence_provider_error(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(
        responses=[ProviderResponse(error="failed", status_code=400, retryable=False)]
    )
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert result.results[0].status == "error"
    assert result.results[0].checks == []


def test_status_precedence_check_error(tmp_path, monkeypatch):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])

    def broken_score(text, check):
        raise RuntimeError("boom")

    monkeypatch.setattr("promptverdict.runner.score_check", broken_score)
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert result.results[0].status == "error"
    assert result.results[0].checks[0].status == "error"


def test_status_precedence_check_error_and_fail(tmp_path, monkeypatch):
    suite_text = """
name: test-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: equals
        value: "Mismatched"
      - type: contains
        value: "Paris"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])

    call_count = [0]
    from promptverdict.scorers import score_check as original_score_check

    def mixed_score(text, check):
        call_count[0] += 1
        if call_count[0] == 2:
            raise RuntimeError("scorer exploded")
        return original_score_check(text, check)

    monkeypatch.setattr("promptverdict.runner.score_check", mixed_score)
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    # Check 1 fails, check 2 errors -> overall status must be "error"
    assert result.results[0].status == "error"


def test_status_precedence_check_fail(tmp_path):
    suite_text = """
name: test-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: equals
        value: "NotMatching"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert result.results[0].status == "fail"
    assert result.results[0].checks[0].status == "fail"


def test_status_precedence_check_fail_and_skipped(tmp_path):
    suite_text = """
name: test-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: equals
        value: "NotMatching"
      - type: contains
        value: "Paris"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])
    with patch("promptverdict.runner.score_check", side_effect=[
        CheckResult(type="equals", status="fail", score=0.0, reason="failed"),
        CheckResult(type="custom", status="skipped", score=None, reason="skipped check"),
    ]):
        result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    # Fail beats skipped/incomplete -> status is "fail"
    assert result.results[0].status == "fail"


def test_status_precedence_check_skipped_and_pass(tmp_path):
    suite_text = """
name: test-suite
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
        value: "Paris"
      - type: equals
        value: "Paris"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])
    with patch("promptverdict.runner.score_check", side_effect=[
        CheckResult(type="contains", status="pass", score=1.0, reason="ok"),
        CheckResult(type="custom", status="skipped", score=None, reason="skipped check"),
    ]):
        result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    # Pass + Skipped -> status is "incomplete"
    assert result.results[0].status == "incomplete"


def test_status_precedence_all_pass(tmp_path):
    suite_text = """
name: test-suite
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
        value: "Paris"
      - type: equals
        value: "Paris"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Paris", finish_reason="STOP")])
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    assert result.results[0].status == "pass"


def test_fail_reason_appends_cut_off_when_finish_reason_not_stop(tmp_path):
    suite_text = """
name: test-suite
models:
  - id: model-a
    provider: gemini
    model: gemini-1.5-pro
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: equals
        value: "Expected text"
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(responses=[ProviderResponse(text="Incomplete text", finish_reason="MAX_TOKENS")])
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    cr = result.results[0]
    assert cr.status == "fail"
    assert "(response was cut off)" in cr.checks[0].reason


def test_judge_uses_different_judge_model_provider(tmp_path):
    suite_text = """
name: test-suite
models:
  - id: subject-model
    provider: gemini
    model: test-subject-v1
  - id: judge-model
    provider: openai_compat
    model: judge-evaluator-v1
prompt_template: "Evaluate {topic}"
cases:
  - id: case-1
    vars: {topic: "math"}
    checks:
      - type: llm_judge
        criteria: "is correct"
        judge_model: judge-model
"""
    suite_path = _write_suite(tmp_path, suite_text)

    provider_a = FakeProvider(responses=[ProviderResponse(text="2 + 2 = 4", finish_reason="STOP")])
    provider_b = FakeProvider(
        responses=[
            # 1. Called as judge for subject-model
            ProviderResponse(text='{"verdict": "pass", "reason": "accurate"}', finish_reason="STOP"),
            # 2. Called as test subject for judge-model case
            ProviderResponse(text="2 + 2 = 4", finish_reason="STOP"),
            # 3. Called as judge for judge-model case
            ProviderResponse(text='{"verdict": "pass", "reason": "accurate"}', finish_reason="STOP"),
        ]
    )

    def factory(name):
        if name == "gemini":
            return provider_a
        elif name == "openai_compat":
            return provider_b
        raise ValueError(f"Unknown provider {name}")

    result = run_suite(str(suite_path), factory, runs_dir=tmp_path / "runs")

    # subject-model was called on provider-a
    assert provider_a.prompts[0] == "Evaluate math"
    assert provider_a.models[0] == "test-subject-v1"

    # judge-model was called on provider-b for judging subject-model
    assert provider_b.call_count == 3
    assert provider_b.models[0] == "judge-evaluator-v1"
    assert provider_b.temperatures[0] == 0.0
    assert "Evaluation Criteria" in provider_b.prompts[0]
    assert "2 + 2 = 4" in provider_b.prompts[0]

    # Result recorded correctly
    assert result.results[0].model_id == "subject-model"
    assert result.results[0].status == "pass"
    assert result.results[0].checks[0].judge_model == "judge-model"
    assert result.results[0].checks[0].score == 1.0


def test_warning_emitted_when_judge_is_same_model(tmp_path, capsys):
    suite_text = """
name: test-suite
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
    provider = FakeProvider(
        responses=[
            ProviderResponse(text="Hello", finish_reason="STOP"),
            ProviderResponse(text='{"verdict": "pass", "reason": "good"}', finish_reason="STOP"),
        ]
    )
    run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")
    captured = capsys.readouterr()
    assert "judge model 'model-a' is the same as model under test 'model-a'" in captured.err


def test_run_uses_retry_after_from_response_and_caps(tmp_path):
    suite_path = _write_suite(tmp_path, _gemini_suite())
    provider = FakeProvider(
        responses=[
            ProviderResponse(error="rate limited", status_code=429, retryable=True, retry_after="12"),
            ProviderResponse(error="still limited", status_code=429, retryable=True, retry_after="120"),
            ProviderResponse(text="Hi there", finish_reason="STOP"),
        ]
    )
    sleep_calls = []
    result = run_suite(
        str(suite_path),
        lambda name: provider,
        sleep=sleep_calls.append,
        max_attempts=3,
        runs_dir=tmp_path / "runs",
    )

    assert result.results[0].status == "pass"
    assert sleep_calls == [12.0, 60.0]


def test_call_judge_uses_retry_after_on_429_and_caps(tmp_path):
    suite_text = """
name: test-suite
models:
  - id: subject-model
    provider: gemini
    model: gemini-1.5-flash
  - id: judge-model
    provider: openai_compat
    model: gpt-4o
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: llm_judge
        criteria: "friendly"
        judge_model: judge-model
"""
    suite_path = _write_suite(tmp_path, suite_text)
    subject_provider = FakeProvider(
        responses=[ProviderResponse(text="Hello!", finish_reason="STOP")]
    )
    judge_provider = FakeProvider(
        responses=[
            # 3 calls while judging subject-model (two 429s + success)
            ProviderResponse(error="rate limited", status_code=429, retryable=True, retry_after="9"),
            ProviderResponse(error="still limited", status_code=429, retryable=True, retry_after="90"),
            ProviderResponse(text='{"verdict": "pass", "reason": "good"}', finish_reason="STOP"),
            # judge-model's own subject response + self-judge response
            ProviderResponse(text="Hello from judge", finish_reason="STOP"),
            ProviderResponse(text='{"verdict": "pass", "reason": "good"}', finish_reason="STOP"),
        ]
    )

    def factory(name):
        return subject_provider if name == "gemini" else judge_provider

    sleep_calls = []
    result = run_suite(
        str(suite_path),
        factory,
        sleep=sleep_calls.append,
        max_attempts=3,
        runs_dir=tmp_path / "runs",
    )

    assert result.results[0].status == "pass"
    assert result.results[1].status == "pass"
    assert judge_provider.call_count == 5
    assert sleep_calls == [9.0, 60.0]


def test_run_forwards_base_url_to_provider_and_judge(tmp_path):
    suite_text = """
name: base-url-suite
models:
  - id: local-model
    provider: openai_compat
    model: llama3.2
    base_url: http://localhost:11434/v1
prompt_template: "{question}"
cases:
  - id: case-1
    vars: {question: "Hi"}
    checks:
      - type: llm_judge
        criteria: "friendly"
        judge_model: local-model
"""
    suite_path = _write_suite(tmp_path, suite_text)
    provider = FakeProvider(
        responses=[
            ProviderResponse(text="Hello!", finish_reason="STOP"),
            ProviderResponse(text='{"verdict": "pass", "reason": "friendly"}', finish_reason="STOP"),
        ]
    )
    result = run_suite(str(suite_path), lambda name: provider, runs_dir=tmp_path / "runs")

    assert result.results[0].status == "pass"
    assert provider.base_urls == [
        "http://localhost:11434/v1",
        "http://localhost:11434/v1",
    ]

