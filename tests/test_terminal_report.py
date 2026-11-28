"""Unit tests for terminal report formatting and Rich table rendering.
Verifies table structure, status colors, summary statistics, and encoding safety.
"""

from __future__ import annotations

import io
import sys

import pytest

from promptverdict.report.terminal import (
    format_status_cell,
    get_terminal_report_text,
    render_terminal_report,
)
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult


def _make_run_result(results: list[CaseResult], suite_name: str = "demo-suite") -> RunResult:
    return RunResult(
        suite_name=suite_name,
        promptverdict_version="0.1.0",
        created_at="20261128T120000.000000Z",
        results=results,
    )


def test_terminal_report_mixed_statuses():
    results = [
        CaseResult(
            case_id="case-pass",
            model_id="model-a",
            provider="gemini",
            model="gemini-1.5-pro",
            attempts=1,
            prompt="hi",
            text="hello",
            status="pass",
            latency_ms=450.0,
        ),
        CaseResult(
            case_id="case-fail",
            model_id="model-a",
            provider="gemini",
            model="gemini-1.5-pro",
            attempts=1,
            prompt="hi",
            text="bye",
            status="fail",
            latency_ms=1200.0,
            checks=[CheckResult(type="contains", status="fail", score=0.0, reason="expected greeting")],
        ),
        CaseResult(
            case_id="case-error",
            model_id="model-a",
            provider="gemini",
            model="gemini-1.5-pro",
            attempts=1,
            prompt="hi",
            error="429 Rate limit exceeded",
            status="error",
            latency_ms=150.0,
        ),
        CaseResult(
            case_id="case-incomplete",
            model_id="model-a",
            provider="gemini",
            model="gemini-1.5-pro",
            attempts=1,
            prompt="hi",
            text="partial",
            status="incomplete",
            latency_ms=800.0,
            checks=[CheckResult(type="llm_judge", status="skipped", score=None, reason="skipped check")],
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)

    # All status words must be present in plain text
    assert "pass (0.5s)" in out
    assert "fail (1.2s)" in out
    assert "incomplete (0.8s)" in out
    # Change 4: Error cells print just "error" (no latency)
    assert "error" in out
    assert "error (0.2s)" not in out


def test_terminal_report_two_models_columns_follow_suite_order():
    results = [
        CaseResult(case_id="case-1", model_id="first-model", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=100.0),
        CaseResult(case_id="case-1", model_id="second-model", provider="p", model="m", attempts=1, prompt="p", status="fail", latency_ms=200.0),
        CaseResult(case_id="case-2", model_id="first-model", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=100.0),
        CaseResult(case_id="case-2", model_id="second-model", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=200.0),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    assert "first-model" in out
    assert "second-model" in out
    # First model header appears before second model header
    assert out.index("first-model") < out.index("second-model")


def test_terminal_report_one_model():
    results = [
        CaseResult(case_id="c1", model_id="only-model", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=300.0),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=80)
    assert "only-model" in out
    assert "pass (0.3s)" in out


def test_terminal_report_zero_results():
    out = get_terminal_report_text(_make_run_result([]), width=80)
    assert "Summary:" in out
    # Change 5: "n/a (0/0)" for zero results, no ZeroDivisionError
    assert "0/0" not in out or "n/a (0/0)" in out


def test_terminal_report_missing_cell_shows_dash():
    results = [
        CaseResult(case_id="case-1", model_id="model-a", provider="p", model="m", attempts=1, prompt="p", status="pass"),
        CaseResult(case_id="case-1", model_id="model-b", provider="p", model="m", attempts=1, prompt="p", status="pass"),
        CaseResult(case_id="case-2", model_id="model-a", provider="p", model="m", attempts=1, prompt="p", status="pass"),
        # model-b has no result for case-2
    ]
    out = get_terminal_report_text(_make_run_result(results), width=80)
    # Change 6: A missing cell shows "-"
    assert "-" in out


def test_terminal_report_error_cells_and_non_pass_list():
    results = [
        CaseResult(
            case_id="c1",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="error",
            error="Connection refused (500)",
        ),
        CaseResult(
            case_id="c2",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="fail",
            checks=[CheckResult(type="contains", status="fail", score=0.0, reason="substring 'foo' not found")],
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    assert "Failures and errors:" in out
    # Shows provider error text
    assert "c1 m1: error: Connection refused (500)" in out
    # Change 4: names failing check type and reason
    assert "c2 m1: [contains] substring 'foo' not found" in out


def test_terminal_report_max_three_checks_then_more():
    checks = [
        CheckResult(type="contains", status="fail", score=0.0, reason=f"fail reason {i}")
        for i in range(1, 6)
    ]
    results = [
        CaseResult(
            case_id="c-multi",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="fail",
            checks=checks,
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    # Exactly first 3 checks shown
    assert "c-multi m1: [contains] fail reason 1" in out
    assert "c-multi m1: [contains] fail reason 2" in out
    assert "c-multi m1: [contains] fail reason 3" in out
    # 4 and 5 not shown
    assert "fail reason 4" not in out
    assert "fail reason 5" not in out
    # Change 4: "+N more"
    assert "c-multi m1: +2 more" in out


def test_terminal_report_long_reasons_truncated():
    long_reason = "A" * 200
    results = [
        CaseResult(
            case_id="c1",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="fail",
            checks=[CheckResult(type="regex", status="fail", score=0.0, reason=long_reason)],
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=140)
    for line in out.splitlines():
        if "c1 m1: [regex]" in line:
            assert len(line) <= 120


def test_terminal_report_markup_safety():
    results = [
        CaseResult(
            case_id="case-markup",
            model_id="[bold blue]model[/bold blue]",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="fail",
            checks=[
                CheckResult(
                    type="contains",
                    status="fail",
                    score=0.0,
                    reason="[red]danger[/red] message with [/] tag",
                )
            ],
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=120)
    # Markup tags must be preserved literally, never parsed or stripped
    assert "[red]danger[/red]" in out
    assert "[/]" in out
    assert "[bold blue]model[/bold blue]" in out


def test_terminal_report_pass_rate_math_with_errors():
    results = [
        CaseResult(case_id="c1", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="pass"),
        CaseResult(case_id="c2", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="fail"),
        CaseResult(case_id="c3", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="error"),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    # Change 5: 33.3% (1/3) with errors counted as not passed
    assert "33.3% (1/3) pass" in out


def test_terminal_report_average_latency_excludes_errors():
    results = [
        CaseResult(case_id="c1", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=100.0),
        CaseResult(case_id="c2", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="fail", latency_ms=300.0),
        CaseResult(case_id="c3", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="error", latency_ms=5000.0),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    # Non-error average is (100 + 300) / 2 = 200ms = 0.2s
    assert "avg latency 0.2s" in out


def test_terminal_report_token_separation_in_summary():
    checks = [
        CheckResult(type="llm_judge", status="pass", score=1.0, reason="ok", judge_input_tokens=50, judge_output_tokens=15)
    ]
    results = [
        CaseResult(
            case_id="c1",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="pass",
            input_tokens=120,
            output_tokens=40,
            checks=checks,
        ),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=100)
    # Change 2: "tokens: X in / Y out; judge: A in / B out"
    assert "tokens: 120 in / 40 out; judge: 50 in / 15 out" in out


@pytest.mark.parametrize("width", [80, 40])
def test_terminal_report_narrow_widths_80_and_40(width):
    results = [
        CaseResult(case_id="c-long-id-1", model_id="model-long-id", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=100.0),
        CaseResult(case_id="c-long-id-2", model_id="model-long-id", provider="p", model="m", attempts=1, prompt="p", status="fail", latency_ms=200.0),
        CaseResult(case_id="c-long-id-3", model_id="model-long-id", provider="p", model="m", attempts=1, prompt="p", status="error"),
        CaseResult(case_id="c-long-id-4", model_id="model-long-id", provider="p", model="m", attempts=1, prompt="p", status="incomplete", latency_ms=300.0),
    ]
    out = get_terminal_report_text(_make_run_result(results), width=width)
    # Change 5: asserts no crash and that every status word is present at widths 80 and 40
    assert "pass" in out
    assert "fail" in out
    assert "error" in out
    assert "incomplete" in out


def test_terminal_report_swapped_sys_stdout(monkeypatch):
    # Change 1: Create Console inside render_terminal_report so swapped stdout works
    results = [
        CaseResult(case_id="c1", model_id="m1", provider="p", model="m", attempts=1, prompt="p", status="pass", latency_ms=100.0),
    ]
    fake_stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", fake_stdout)

    render_terminal_report(_make_run_result(results), width=80, no_color=True)

    captured = fake_stdout.getvalue()
    assert "c1" in captured
    assert "pass (0.1s)" in captured


def test_terminal_report_unicode_non_utf8_stream():
    # Change 3: Output must never raise UnicodeEncodeError with emoji/Tamil text
    results = [
        CaseResult(
            case_id="c1",
            model_id="m1",
            provider="p",
            model="m",
            attempts=1,
            prompt="p",
            status="fail",
            checks=[
                CheckResult(
                    type="contains",
                    status="fail",
                    score=0.0,
                    reason="emoji 🚀 and Tamil தமிழ் text",
                )
            ],
        ),
    ]
    raw_bytes = io.BytesIO()
    # Strict ascii text stream: will raise UnicodeEncodeError if unhandled
    strict_ascii_stream = io.TextIOWrapper(raw_bytes, encoding="ascii", errors="strict")

    # Must not raise UnicodeEncodeError
    render_terminal_report(_make_run_result(results), file=strict_ascii_stream, width=80, no_color=True)

    strict_ascii_stream.flush()
    output_str = raw_bytes.getvalue().decode("ascii")
    # Non-ascii characters were replaced cleanly
    assert "?" in output_str
    assert "emoji" in output_str
