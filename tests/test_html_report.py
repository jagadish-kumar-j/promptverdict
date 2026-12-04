"""Unit tests for self-contained HTML report generation and Jinja2 rendering.
Covers summaries, full responses, XSS escaping, redaction, and zero external links.
"""

from __future__ import annotations

import re

from promptverdict.report.html import render_html_report, write_html_report
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult


def _make_run(results: list[CaseResult], suite_name: str = "demo-suite") -> RunResult:
    return RunResult(
        suite_name=suite_name,
        promptverdict_version="0.1.0",
        created_at="20261204T120000000000Z",
        results=results,
    )


def test_html_report_is_self_contained_with_inline_css():
    run = _make_run(
        [
            CaseResult(
                case_id="c1",
                model_id="m1",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                attempts=1,
                prompt="Say hi",
                text="Hello there!",
                latency_ms=250.0,
                input_tokens=10,
                output_tokens=5,
                status="pass",
                checks=[CheckResult(type="contains", status="pass", score=1.0, reason="found 'Hello'")],
            )
        ]
    )
    html = render_html_report(run)

    assert "<!DOCTYPE html>" in html
    assert "<style>" in html
    assert "</style>" in html
    # Must contain no external stylesheet, script, image, or URL fetches
    assert not re.search(r"<(link|script|img|iframe)\b", html, re.IGNORECASE)
    assert "http://" not in html
    assert "https://" not in html
    assert "@import" not in html


def test_html_report_includes_summary_matrix_and_full_responses():
    long_response = "Full response line 1.\n" + ("word " * 100) + "END_MARKER"
    results = [
        CaseResult(
            case_id="c-pass",
            model_id="m1",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            attempts=1,
            prompt="Rendered prompt alpha",
            text=long_response,
            latency_ms=200.0,
            input_tokens=20,
            output_tokens=40,
            finish_reason="STOP",
            status="pass",
            checks=[
                CheckResult(
                    type="llm_judge",
                    status="pass",
                    score=1.0,
                    reason="clear and accurate",
                    judge_model="judge-m",
                    judge_latency_ms=300.0,
                    judge_input_tokens=80,
                    judge_output_tokens=15,
                )
            ],
        ),
        CaseResult(
            case_id="c-err",
            model_id="m1",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            attempts=2,
            prompt="Rendered prompt beta",
            text=None,
            error="503 Service Unavailable",
            latency_ms=9000.0,
            status="error",
        ),
    ]
    html = render_html_report(_make_run(results))

    assert "50.0% (1/2)" in html
    # Non-error avg latency excludes 9000ms error -> 200ms = 0.2s
    assert "0.2s (200 ms)" in html
    assert "80 / 15" in html
    assert "Rendered prompt alpha" in html
    assert "END_MARKER" in html
    assert "503 Service Unavailable" in html
    assert "judge-m" in html


def test_html_report_escapes_html_and_scrubs_secrets(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY-XYZ123")
    xss_suite = '<script>alert("xss")</script>'
    results = [
        CaseResult(
            case_id="<img src=x onerror=alert(1)>",
            model_id="m1",
            provider="gemini",
            model="m",
            attempts=1,
            prompt="Prompt with <b>SECRET-KEY-XYZ123</b>",
            text="Response <script>bad()</script> SECRET-KEY-XYZ123",
            status="fail",
            checks=[
                CheckResult(
                    type="equals",
                    status="fail",
                    score=0.0,
                    reason="<script>fail</script> leaked SECRET-KEY-XYZ123",
                )
            ],
        )
    ]
    html = render_html_report(_make_run(results, suite_name=xss_suite))

    assert "SECRET-KEY-XYZ123" not in html
    assert "[REDACTED]" in html
    assert '<script>alert("xss")</script>' not in html
    assert "<script>bad()</script>" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;" in html


def test_html_report_handles_empty_and_legacy_null_status():
    empty_html = render_html_report(_make_run([]))
    assert "No model results recorded." in empty_html
    assert "No case details available." in empty_html

    legacy_run = _make_run(
        [
            CaseResult(
                case_id="legacy",
                model_id="m1",
                provider="gemini",
                model="m",
                attempts=1,
                prompt="Hi",
                text="Hello 🚀 café",
                status=None,
                checks=[],
            )
        ]
    )
    legacy_html = render_html_report(legacy_run)
    assert "n/a" in legacy_html
    assert "Hello 🚀 café" in legacy_html
    assert "No checks recorded." in legacy_html


def test_write_html_report_creates_parent_dirs_and_writes_utf8(tmp_path):
    run = _make_run(
        [
            CaseResult(
                case_id="c1",
                model_id="m1",
                provider="gemini",
                model="m",
                attempts=1,
                prompt="Hi",
                text="Tamil தமிழ் & emoji 🎉",
                status="pass",
            )
        ]
    )
    out_path = tmp_path / "nested" / "dir" / "report.html"
    written = write_html_report(run, out_path)

    assert written == out_path
    assert out_path.is_file()
    content = out_path.read_text(encoding="utf-8")
    assert "Tamil தமிழ் &amp; emoji 🎉" in content
