"""Unit tests for comparing two saved promptverdict runs and report rendering.
Covers classifications, deltas, warnings, labels, widths, encoding, and edge cases.
"""

from __future__ import annotations

import io
import json

import pytest

from promptverdict.compare import RunFileError, compare_runs, load_run_file
from promptverdict.report.compare import get_compare_report_text, render_compare_report
from promptverdict.runner import CaseResult, RunResult
from promptverdict.scorers.base import CheckResult


def _cr(
    case_id: str,
    model_id: str,
    status: str | None,
    *,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
    temperature: float = 0.0,
    prompt: str = "Answer hi",
    latency_ms: float | None = 100.0,
    input_tokens: int | None = 10,
    output_tokens: int | None = 5,
    error: str | None = None,
    checks: list[CheckResult] | None = None,
) -> CaseResult:
    return CaseResult(
        case_id=case_id,
        model_id=model_id,
        provider=provider,
        model=model,
        attempts=1,
        prompt=prompt,
        text="response" if status != "error" else None,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        error=error,
        temperature=temperature,
        status=status,  # type: ignore[arg-type]
        checks=checks or [],
    )


def _run(
    results: list[CaseResult],
    *,
    suite_name: str = "demo-suite",
    version: str = "0.1.0",
) -> RunResult:
    return RunResult(
        suite_name=suite_name,
        promptverdict_version=version,
        created_at="20261201T120000.000000Z",
        results=results,
    )


def test_classifications_and_counts():
    old_run = _run(
        [
            _cr("c-reg", "m1", "pass", latency_ms=100.0, input_tokens=10, output_tokens=5),
            _cr("c-imp", "m1", "fail", latency_ms=200.0, input_tokens=20, output_tokens=10),
            _cr("c-nerr", "m1", "pass"),
            _cr("c-rec-pass", "m1", "error", error="timeout"),
            _cr("c-rec-fail", "m1", "error", error="503"),
            _cr("c-inc", "m1", "pass"),
            _cr("c-rem", "m1", "pass"),
            _cr("c-same", "m1", "pass"),
            _cr("c-unk", "m1", None),
        ]
    )
    new_run = _run(
        [
            _cr(
                "c-reg",
                "m1",
                "fail",
                latency_ms=220.0,
                input_tokens=18,
                output_tokens=12,
                checks=[CheckResult(type="equals", status="fail", score=0.0, reason="mismatch")],
            ),
            _cr("c-imp", "m1", "pass", latency_ms=150.0, input_tokens=15, output_tokens=8),
            _cr("c-nerr", "m1", "error", error="rate limited"),
            _cr("c-rec-pass", "m1", "pass"),
            _cr("c-rec-fail", "m1", "fail"),
            _cr("c-inc", "m1", "incomplete"),
            _cr("c-add", "m1", "fail"),
            _cr("c-same", "m1", "pass"),
            _cr("c-unk", "m1", "fail"),
        ]
    )

    comp = compare_runs(old_run, new_run)
    by_case = {p.case_id: p for p in comp.pairs}

    assert by_case["c-reg"].classification == "regression"
    assert by_case["c-reg"].latency_delta_ms == 120.0
    assert by_case["c-reg"].model_tokens.input_delta == 8
    assert by_case["c-reg"].model_tokens.output_delta == 7
    assert by_case["c-imp"].classification == "improvement"
    assert by_case["c-nerr"].classification == "newly_errored"
    assert by_case["c-rec-pass"].classification == "recovered"
    assert by_case["c-rec-fail"].classification == "recovered"
    assert by_case["c-inc"].classification == "changed"
    assert by_case["c-inc"].verification_lost is True
    assert by_case["c-add"].classification == "added"
    assert by_case["c-rem"].classification == "removed"
    assert by_case["c-same"].classification == "unchanged"
    assert by_case["c-unk"].classification == "unknown"

    assert comp.regression_count == 1
    assert comp.improvement_count == 1
    assert comp.newly_errored_count == 1
    assert comp.recovered_count == 2
    assert comp.changed_count == 1
    assert comp.added_count == 1
    assert comp.removed_count == 1
    assert comp.unchanged_count == 1
    assert comp.unknown_count == 1

    total = (
        comp.regression_count
        + comp.improvement_count
        + comp.newly_errored_count
        + comp.recovered_count
        + comp.changed_count
        + comp.added_count
        + comp.removed_count
        + comp.unchanged_count
        + comp.unknown_count
    )
    assert total == len(comp.pairs)


def test_fail_to_incomplete_also_sets_verification_lost():
    old_run = _run([_cr("c1", "m1", "fail")])
    new_run = _run([_cr("c1", "m1", "incomplete")])
    comp = compare_runs(old_run, new_run)
    assert comp.pairs[0].classification == "changed"
    assert comp.pairs[0].verification_lost is True
    assert comp.regression_count == 0
    stdout, _ = get_compare_report_text(comp)
    assert "(verification lost)" in stdout


def test_judge_scored_and_prompt_changed_labels():
    judge_check_old = CheckResult(
        type="llm_judge",
        status="pass",
        score=1.0,
        reason="clear",
        judge_model="judge-m",
        judge_input_tokens=40,
        judge_output_tokens=10,
    )
    judge_check_new = CheckResult(
        type="llm_judge",
        status="fail",
        score=0.0,
        reason="vague",
        judge_model="judge-m",
        judge_input_tokens=55,
        judge_output_tokens=15,
    )
    old_run = _run([_cr("c1", "m1", "pass", prompt="v1", checks=[judge_check_old])])
    new_run = _run([_cr("c1", "m1", "fail", prompt="v2", checks=[judge_check_new])])

    comp = compare_runs(old_run, new_run)
    pair = comp.pairs[0]
    assert pair.judge_scored is True
    assert pair.prompt_changed is True
    assert pair.judge_tokens.input_delta == 15
    assert pair.judge_tokens.output_delta == 5
    assert comp.warnings == []

    stdout, stderr = get_compare_report_text(comp)
    assert stderr == ""
    assert "judge-scored (may be noisy)" in stdout
    assert "prompt changed" in stdout
    assert "judge in +15 / out +5 tok" in stdout


def test_comparability_warnings_on_stderr():
    old_run = _run(
        [_cr("c1", "m1", "pass", provider="gemini", model="gemini-1.5-flash", temperature=0.0)],
        suite_name="suite-a",
        version="0.1.0",
    )
    new_run = _run(
        [_cr("c1", "m1", "pass", provider="openai_compat", model="gpt-4o", temperature=0.7)],
        suite_name="suite-b",
        version="0.2.0",
    )

    comp = compare_runs(old_run, new_run)
    assert len(comp.warnings) == 3

    stdout, stderr = get_compare_report_text(comp)
    assert "comparing different suites: 'suite-a' vs 'suite-b'" in stderr
    assert "different promptverdict versions: '0.1.0' vs '0.2.0'" in stderr
    assert "model 'm1' configuration changed" in stderr
    assert "provider: gemini -> openai_compat" in stderr
    assert "model: gemini-1.5-flash -> gpt-4o" in stderr
    assert "temperature: 0.0 -> 0.7" in stderr
    assert "Warning:" not in stdout


def test_model_summary_aggregates_exclude_error_latency():
    old_run = _run(
        [
            _cr("c1", "m1", "pass", latency_ms=100.0, input_tokens=10, output_tokens=5),
            _cr("c2", "m1", "error", latency_ms=9999.0, input_tokens=0, output_tokens=0),
        ]
    )
    new_run = _run(
        [
            _cr("c1", "m1", "pass", latency_ms=200.0, input_tokens=20, output_tokens=10),
            _cr("c2", "m1", "pass", latency_ms=400.0, input_tokens=20, output_tokens=10),
        ]
    )

    comp = compare_runs(old_run, new_run)
    ms = comp.model_summaries[0]
    assert ms.old_pass_rate == 50.0
    assert ms.new_pass_rate == 100.0
    assert ms.pass_rate_delta_pct == 50.0
    # Error latency 9999.0 must be excluded from old avg latency
    assert ms.avg_latency_old_ms == 100.0
    assert ms.avg_latency_new_ms == 300.0
    assert ms.avg_latency_delta_ms == 200.0
    assert ms.total_tokens_delta == 45


def test_output_ordering_and_breakdown_and_final_line():
    old_run = _run(
        [
            _cr("c-unchanged", "m1", "pass"),
            _cr("c-imp", "m1", "fail"),
            _cr("c-nerr", "m1", "pass"),
            _cr("c-reg", "m1", "pass"),
        ]
    )
    new_run = _run(
        [
            _cr("c-unchanged", "m1", "pass"),
            _cr("c-imp", "m1", "pass"),
            _cr("c-nerr", "m1", "error", error="api error"),
            _cr("c-reg", "m1", "fail", checks=[CheckResult(type="contains", status="fail", score=0.0, reason="miss")]),
        ]
    )

    comp = compare_runs(old_run, new_run)
    stdout, _ = get_compare_report_text(comp, width=100)

    idx_reg = stdout.index("Regressions (1):")
    idx_imp = stdout.index("Improvements (1):")
    idx_nerr = stdout.index("Newly errored (1):")
    idx_unch = stdout.index("Unchanged (1):")
    idx_summary = stdout.index("Model Summary:")
    idx_breakdown = stdout.index("Breakdown (4 total):")

    assert idx_reg < idx_imp < idx_nerr < idx_unch < idx_summary < idx_breakdown

    lines = [line for line in stdout.splitlines() if line.strip()]
    assert lines[-2].startswith("Breakdown (4 total):")
    assert "0 recovered, 0 changed, 0 added, 0 removed, 1 unchanged, 0 unknown" in lines[-2]
    assert lines[-1] == "Compare: 1 regressions, 1 improvements, 1 newly errored, 1 unchanged"


def test_widths_80_and_40_preserve_all_status_words():
    old_run = _run(
        [
            _cr("c1", "m1", "pass"),
            _cr("c2", "m1", "fail"),
            _cr("c3", "m1", "error", error="boom"),
            _cr("c4", "m1", "pass"),
            _cr("c5", "m1", None),
        ]
    )
    new_run = _run(
        [
            _cr("c1", "m1", "fail"),
            _cr("c2", "m1", "pass"),
            _cr("c3", "m1", "fail"),
            _cr("c4", "m1", "incomplete"),
            _cr("c5", "m1", "pass"),
        ]
    )
    comp = compare_runs(old_run, new_run)

    for w in (80, 40):
        stdout, stderr = get_compare_report_text(comp, width=w)
        assert stderr == ""
        for word in ("pass", "fail", "error", "incomplete", "unknown"):
            assert word in stdout


def test_markup_chars_non_ascii_and_scrub_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-KEY-9876")
    old_run = _run([_cr("[red]case[/red]", "m1", "pass")])
    new_run = _run(
        [
            _cr(
                "[red]case[/red]",
                "m1",
                "fail",
                checks=[
                    CheckResult(
                        type="equals",
                        status="fail",
                        score=0.0,
                        reason="expected café — got [bold]SECRET-KEY-9876[/bold]",
                    )
                ],
            )
        ]
    )
    comp = compare_runs(old_run, new_run)

    # Render through TextIOWrapper with strict ascii encoding to verify SafeStream handles non-ASCII
    raw_out = io.BytesIO()
    wrapper_out = io.TextIOWrapper(raw_out, encoding="ascii", errors="strict")
    raw_err = io.BytesIO()
    wrapper_err = io.TextIOWrapper(raw_err, encoding="ascii", errors="strict")

    render_compare_report(comp, file=wrapper_out, err_file=wrapper_err, width=80, no_color=True)
    wrapper_out.flush()
    wrapper_err.flush()

    rendered = raw_out.getvalue().decode("ascii")
    assert "[red]case[/red]" in rendered
    assert "[bold][REDACTED][/bold]" in rendered
    assert "SECRET-KEY-9876" not in rendered


def test_zero_overlap_runs():
    old_run = _run([_cr("c-old", "m-old", "pass")])
    new_run = _run([_cr("c-new", "m-new", "fail")])
    comp = compare_runs(old_run, new_run)

    assert comp.removed_count == 1
    assert comp.added_count == 1
    assert comp.regression_count == 0
    assert comp.newly_errored_count == 0
    stdout, _ = get_compare_report_text(comp)
    assert "Removed (1):" in stdout
    assert "Added (1):" in stdout


def test_swapped_argument_order_flips_regressions_and_improvements():
    run_a = _run([_cr("c1", "m1", "pass"), _cr("c2", "m1", "fail")])
    run_b = _run([_cr("c1", "m1", "fail"), _cr("c2", "m1", "pass")])

    ab = compare_runs(run_a, run_b)
    ba = compare_runs(run_b, run_a)

    assert ab.regression_count == 1
    assert ab.improvement_count == 1
    assert [p.case_id for p in ab.pairs if p.classification == "regression"] == ["c1"]
    assert [p.case_id for p in ab.pairs if p.classification == "improvement"] == ["c2"]

    assert ba.regression_count == 1
    assert ba.improvement_count == 1
    assert [p.case_id for p in ba.pairs if p.classification == "regression"] == ["c2"]
    assert [p.case_id for p in ba.pairs if p.classification == "improvement"] == ["c1"]


def test_load_run_file_utf8_sig_old_format_and_duplicate_pair(tmp_path):
    old_payload = {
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
                "prompt": "Hi",
                "status": None,
                "checks": [],
            }
        ],
    }
    bom_file = tmp_path / "bom_old.json"
    bom_file.write_text(json.dumps(old_payload), encoding="utf-8-sig")

    loaded = load_run_file(bom_file)
    assert loaded.results[0].status is None

    dup_payload = {
        "suite_name": "dup-suite",
        "promptverdict_version": "0.1.0",
        "created_at": "20261128T100000.000000Z",
        "results": old_payload["results"] * 2,
    }
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(json.dumps(dup_payload), encoding="utf-8")

    with pytest.raises(RunFileError, match="duplicate result"):
        load_run_file(dup_file)
