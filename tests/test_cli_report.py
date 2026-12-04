"""CLI tests for the promptverdict report command.
Verifies default and custom output paths, BOM files, failure handling, and errors.
"""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from promptverdict.cli import app
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult

runner = CliRunner()


def _write_run_file(path: Path, run_result: RunResult, *, encoding: str = "utf-8") -> Path:
    path.write_text(run_result.model_dump_json(indent=2), encoding=encoding)
    return path


def test_report_writes_default_html_alongside_run_file(tmp_path):
    run = RunResult(
        suite_name="demo-suite",
        promptverdict_version="0.1.0",
        created_at="20261204T120000000000Z",
        results=[
            CaseResult(
                case_id="case-1",
                model_id="model-a",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                attempts=1,
                prompt="Hi",
                text="Hello!",
                latency_ms=150.0,
                status="pass",
            )
        ],
    )
    run_file = _write_run_file(tmp_path / "20261204T120000000000Z.json", run)

    res = runner.invoke(app, ["report", str(run_file)])
    expected_html = tmp_path / "20261204T120000000000Z.html"

    assert res.exit_code == 0
    assert expected_html.is_file()
    assert str(expected_html) in res.stdout
    assert "Hello!" in expected_html.read_text(encoding="utf-8")


def test_report_supports_custom_output_flag_and_failures_exit_zero(tmp_path):
    run = RunResult(
        suite_name="fail-suite",
        promptverdict_version="0.1.0",
        created_at="20261204T120000000000Z",
        results=[
            CaseResult(
                case_id="case-fail",
                model_id="model-a",
                provider="gemini",
                model="gemini-3.5-flash-lite",
                attempts=1,
                prompt="Hi",
                text="Wrong",
                status="fail",
                checks=[CheckResult(type="equals", status="fail", score=0.0, reason="mismatch")],
            )
        ],
    )
    run_file = _write_run_file(tmp_path / "run.json", run, encoding="utf-8-sig")
    custom_out = tmp_path / "out" / "custom.html"

    res = runner.invoke(app, ["report", str(run_file), "-o", str(custom_out)])
    assert res.exit_code == 0
    assert custom_out.is_file()
    html = custom_out.read_text(encoding="utf-8")
    assert "fail-suite" in html
    assert "mismatch" in html


def test_report_missing_or_corrupt_file_exits_one(tmp_path):
    res_missing = runner.invoke(app, ["report", str(tmp_path / "missing.json")])
    assert res_missing.exit_code == 1
    assert "Error: file not found:" in res_missing.stderr
    assert "Traceback" not in res_missing.stderr

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["report", str(corrupt)])
    assert res_corrupt.exit_code == 1
    assert "Error: invalid run file:" in res_corrupt.stderr
    assert "Traceback" not in res_corrupt.stderr
