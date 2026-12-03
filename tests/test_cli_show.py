"""CLI tests for the promptverdict show command and output ordering.
Verifies file inspection, error handling, exit codes, and stdout/stderr separation.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

import promptverdict.cli as cli_module
from promptverdict.cli import app
from promptverdict.providers.base import ProviderResponse
from promptverdict.providers.fake import FakeProvider
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult

runner = CliRunner()


def _write_run_file(path: Path, run_result: RunResult) -> Path:
    path.write_text(run_result.model_dump_json(indent=2), encoding="utf-8")
    return path


def test_show_valid_run_file(tmp_path):
    run_result = RunResult(
        suite_name="demo-suite",
        promptverdict_version="0.1.0",
        created_at="20261128T120000.000000Z",
        results=[
            CaseResult(
                case_id="case-1",
                model_id="model-a",
                provider="gemini",
                model="gemini-1.5-pro",
                attempts=1,
                prompt="Say hi",
                status="pass",
                latency_ms=250.0,
            )
        ],
    )
    file_path = _write_run_file(tmp_path / "run.json", run_result)

    result = runner.invoke(app, ["show", str(file_path)])
    assert result.exit_code == 0
    assert "case-1" in result.stdout
    assert "pass (0.2s)" or "pass (0.3s)" in result.stdout
    assert "Summary:" in result.stdout


def test_show_exits_zero_even_with_failures(tmp_path):
    # Change 6: "show" exits 0 even if the saved run has failures
    run_result = RunResult(
        suite_name="demo-suite",
        promptverdict_version="0.1.0",
        created_at="20261128T120000.000000Z",
        results=[
            CaseResult(
                case_id="case-fail",
                model_id="model-a",
                provider="gemini",
                model="gemini-1.5-pro",
                attempts=1,
                prompt="Say hi",
                status="fail",
                latency_ms=250.0,
                checks=[CheckResult(type="equals", status="fail", score=0.0, reason="mismatch")],
            ),
            CaseResult(
                case_id="case-err",
                model_id="model-a",
                provider="gemini",
                model="gemini-1.5-pro",
                attempts=1,
                prompt="Say hi",
                status="error",
                error="API quota exceeded",
            ),
        ],
    )
    file_path = _write_run_file(tmp_path / "failed_run.json", run_result)

    result = runner.invoke(app, ["show", str(file_path)])
    assert result.exit_code == 0
    assert "Failures and errors:" in result.stdout
    assert "case-fail model-a: [equals] mismatch" in result.stdout
    assert "case-err model-a: error: API quota exceeded" in result.stdout


def test_show_old_format_file_with_null_status(tmp_path):
    # Pre-M3 format where status was null
    raw_data = {
        "suite_name": "old-suite",
        "promptverdict_version": "0.1.0",
        "created_at": "20261128T100000.000000Z",
        "results": [
            {
                "case_id": "c1",
                "model_id": "m1",
                "provider": "gemini",
                "model": "gemini-1.5-pro",
                "attempts": 1,
                "prompt": "Hello",
                "text": "World",
                "status": None,
                "checks": [],
            }
        ],
    }
    file_path = tmp_path / "old_run.json"
    file_path.write_text(json.dumps(raw_data), encoding="utf-8")

    result = runner.invoke(app, ["show", str(file_path)])
    assert result.exit_code == 0
    # Must render as n/a without crashing
    assert "n/a" in result.stdout


def test_show_missing_file_fails_cleanly():
    result = runner.invoke(app, ["show", "nonexistent_run_file_12345.json"])
    assert result.exit_code == 1
    assert "Error: file not found:" in result.stderr


def test_show_invalid_json_fails_cleanly(tmp_path):
    corrupt_file = tmp_path / "corrupt.json"
    corrupt_file.write_text("{not-valid-json", encoding="utf-8")

    result = runner.invoke(app, ["show", str(corrupt_file)])
    assert result.exit_code == 1
    assert "Error: invalid run file:" in result.stderr


def test_show_bom_prefixed_run_file_loads(tmp_path):
    run_result = RunResult(
        suite_name="bom-suite",
        promptverdict_version="0.1.0",
        created_at="20261128T120000.000000Z",
        results=[
            CaseResult(
                case_id="case-bom",
                model_id="model-a",
                provider="gemini",
                model="gemini-1.5-pro",
                attempts=1,
                prompt="Say hi",
                status="pass",
                latency_ms=100.0,
            )
        ],
    )
    bom_file = tmp_path / "bom_run.json"
    bom_file.write_text(run_result.model_dump_json(indent=2), encoding="utf-8-sig")

    result = runner.invoke(app, ["show", str(bom_file)])
    assert result.exit_code == 0
    assert "case-bom" in result.stdout


def test_run_output_order_last_line(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "TESTKEY-123456")
    suite_text = """
name: order-suite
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
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(suite_text, encoding="utf-8")

    original_run_suite = cli_module.run_suite

    def _wrapped_run_suite(*args, **kwargs):
        kwargs.setdefault("runs_dir", tmp_path / "runs")
        return original_run_suite(*args, **kwargs)

    monkeypatch.setattr(cli_module, "run_suite", _wrapped_run_suite)

    provider = FakeProvider(responses=[ProviderResponse(text="Hello!", latency_ms=100.0, finish_reason="STOP")])
    with patch("promptverdict.cli._default_provider_factory", return_value=provider):
        result = runner.invoke(app, ["run", str(suite_path)])

    assert result.exit_code == 0
    # Progress is on stderr
    assert "[1/1] case-1 model-a: pass (0.1s)" in result.stderr

    # Table and summary on stdout
    assert "Summary:" in result.stdout
    assert "case-1" in result.stdout

    # The final "Run complete: ..." line stays the last non-empty line on stdout
    stdout_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert stdout_lines[-1].startswith("Run complete: order-suite, 1 results")
