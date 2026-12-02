"""CLI tests for the promptverdict compare command and exit code behavior.
Verifies exit codes 0, 1, 2, --no-fail, file validation errors, and stream output.
"""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from promptverdict.cli import app
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult

runner = CliRunner()


def _write_run(
    path: Path,
    results: list[CaseResult],
    *,
    suite_name: str = "demo-suite",
    version: str = "0.1.0",
) -> Path:
    run = RunResult(
        suite_name=suite_name,
        promptverdict_version=version,
        created_at="20261201T120000.000000Z",
        results=results,
    )
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return path


def _cr(case_id: str, model_id: str, status: str | None, **kwargs) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        model_id=model_id,
        provider="gemini",
        model="gemini-2.5-flash",
        attempts=1,
        prompt="Answer",
        latency_ms=100.0,
        input_tokens=10,
        output_tokens=5,
        status=status,  # type: ignore[arg-type]
        **kwargs,
    )


def test_compare_file_with_itself_exits_zero_all_unchanged(tmp_path):
    f = _write_run(tmp_path / "run.json", [_cr("c1", "m1", "pass"), _cr("c2", "m1", "fail")])
    res = runner.invoke(app, ["compare", str(f), str(f)])
    assert res.exit_code == 0
    assert res.stderr == ""
    last_line = [line for line in res.stdout.splitlines() if line.strip()][-1]
    assert last_line == "Compare: 0 regressions, 0 improvements, 0 newly errored, 2 unchanged"


def test_compare_exits_zero_for_improvements_added_fail_and_verification_lost(tmp_path):
    old_f = _write_run(
        tmp_path / "old.json",
        [_cr("c-imp", "m1", "fail"), _cr("c-inc", "m1", "pass")],
    )
    new_f = _write_run(
        tmp_path / "new.json",
        [
            _cr("c-imp", "m1", "pass"),
            _cr("c-inc", "m1", "incomplete"),
            _cr("c-added-fail", "m1", "fail"),
        ],
    )
    res = runner.invoke(app, ["compare", str(old_f), str(new_f)])
    assert res.exit_code == 0
    assert "(verification lost)" in res.stdout
    assert "Improvements (1):" in res.stdout


def test_compare_exits_one_on_regression_and_zero_with_no_fail(tmp_path):
    old_f = _write_run(tmp_path / "old.json", [_cr("c1", "m1", "pass")])
    new_f = _write_run(
        tmp_path / "new.json",
        [
            _cr(
                "c1",
                "m1",
                "fail",
                checks=[CheckResult(type="equals", status="fail", score=0.0, reason="wrong")],
            )
        ],
    )
    res_fail = runner.invoke(app, ["compare", str(old_f), str(new_f)])
    assert res_fail.exit_code == 1
    assert "Regressions (1):" in res_fail.stdout

    res_no_fail = runner.invoke(app, ["compare", str(old_f), str(new_f), "--no-fail"])
    assert res_no_fail.exit_code == 0
    assert "Regressions (1):" in res_no_fail.stdout


def test_compare_exits_one_on_newly_errored_and_zero_with_no_fail(tmp_path):
    old_f = _write_run(tmp_path / "old.json", [_cr("c1", "m1", "pass")])
    new_f = _write_run(tmp_path / "new.json", [_cr("c1", "m1", "error", error="503 unavailable")])

    res = runner.invoke(app, ["compare", str(old_f), str(new_f)])
    assert res.exit_code == 1
    assert "Newly errored (1):" in res.stdout

    res_nf = runner.invoke(app, ["compare", str(old_f), str(new_f), "--no-fail"])
    assert res_nf.exit_code == 0


def test_compare_swapped_order_flips_regressions_and_improvements(tmp_path):
    f1 = _write_run(tmp_path / "r1.json", [_cr("c1", "m1", "pass"), _cr("c2", "m1", "fail")])
    f2 = _write_run(tmp_path / "r2.json", [_cr("c1", "m1", "fail"), _cr("c2", "m1", "pass")])

    r12 = runner.invoke(app, ["compare", str(f1), str(f2)])
    r21 = runner.invoke(app, ["compare", str(f2), str(f1)])
    assert r12.exit_code == 1
    assert r21.exit_code == 1
    assert "c1 m1: pass -> fail" in r12.stdout
    assert "c2 m1: fail -> pass" in r12.stdout
    assert "c2 m1: pass -> fail" in r21.stdout
    assert "c1 m1: fail -> pass" in r21.stdout


def test_compare_missing_file_exits_two_clean_one_line_error(tmp_path):
    valid = _write_run(tmp_path / "valid.json", [_cr("c1", "m1", "pass")])
    res = runner.invoke(app, ["compare", str(valid), str(tmp_path / "missing.json"), "--no-fail"])
    assert res.exit_code == 2
    assert res.stdout == ""
    err_lines = [line for line in res.stderr.splitlines() if line.strip()]
    assert len(err_lines) == 1
    assert err_lines[0].startswith("Error: file not found:")
    assert "Traceback" not in res.stderr


def test_compare_corrupt_and_duplicate_files_exit_two(tmp_path):
    valid = _write_run(tmp_path / "valid.json", [_cr("c1", "m1", "pass")])

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{bad json\nline2", encoding="utf-8")
    res_corrupt = runner.invoke(app, ["compare", str(corrupt), str(valid)])
    assert res_corrupt.exit_code == 2
    err_lines = [line for line in res_corrupt.stderr.splitlines() if line.strip()]
    assert len(err_lines) == 1
    assert err_lines[0].startswith("Error: invalid run file")
    assert "Traceback" not in res_corrupt.stderr

    dup_file = tmp_path / "dup.json"
    dup_payload = {
        "suite_name": "demo-suite",
        "promptverdict_version": "0.1.0",
        "created_at": "20261201T120000.000000Z",
        "results": [
            _cr("c1", "m1", "pass").model_dump(),
            _cr("c1", "m1", "fail").model_dump(),
        ],
    }
    dup_file.write_text(json.dumps(dup_payload), encoding="utf-8")
    res_dup = runner.invoke(app, ["compare", str(valid), str(dup_file)])
    assert res_dup.exit_code == 2
    err_lines_dup = [line for line in res_dup.stderr.splitlines() if line.strip()]
    assert len(err_lines_dup) == 1
    assert "duplicate result for (c1, m1)" in err_lines_dup[0]


def test_compare_no_color_and_stderr_warnings_before_stdout(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    old_f = _write_run(tmp_path / "old.json", [_cr("c1", "m1", "pass")], suite_name="suite-1")
    new_f = _write_run(tmp_path / "new.json", [_cr("c1", "m1", "pass")], suite_name="suite-2")

    res = runner.invoke(app, ["compare", str(old_f), str(new_f)])
    assert res.exit_code == 0
    assert "comparing different suites" in res.stderr
    assert "\x1b[" not in res.stdout
    assert "\x1b[" not in res.stderr
