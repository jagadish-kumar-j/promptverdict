"""Self-contained HTML report builder and Jinja2 template renderer.
Generates standalone HTML files with inline CSS and redacted secrets.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jinja2 import Environment, PackageLoader, select_autoescape

from ..redact import scrub_keys

if TYPE_CHECKING:
    from ..runner import CaseResult, RunResult

_JINJA_ENV = Environment(
    loader=PackageLoader("promptverdict", "report"),
    autoescape=select_autoescape(["html", "xml"]),
)


def _format_latency(latency_ms: float | None) -> str:
    """Format millisecond latency as a short human-readable string."""
    if latency_ms is None:
        return "n/a"
    return f"{latency_ms / 1000.0:.1f}s ({int(round(latency_ms))} ms)"


def _format_short_latency(latency_ms: float | None) -> str:
    """Format short latency string for matrix cells."""
    if latency_ms is None:
        return ""
    return f"{latency_ms / 1000.0:.1f}s"


def _build_model_summaries(
    models: list[str],
    results: list[CaseResult],
) -> list[dict[str, Any]]:
    """Aggregate pass rate, average non-error latency, and token totals per model."""
    summaries: list[dict[str, Any]] = []
    for model_id in models:
        model_results = [r for r in results if r.model_id == model_id]
        total = len(model_results)
        passed = sum(1 for r in model_results if r.status == "pass")
        pass_rate = f"{(passed / total) * 100.0:.1f}% ({passed}/{total})" if total else "n/a (0/0)"

        non_error = [
            r.latency_ms for r in model_results if r.status != "error" and r.latency_ms is not None
        ]
        if non_error:
            avg_ms = sum(non_error) / len(non_error)
            avg_latency = f"{avg_ms / 1000.0:.1f}s ({int(round(avg_ms))} ms)"
        else:
            avg_latency = "-"

        summaries.append(
            {
                "model_id": scrub_keys(model_id),
                "pass_rate": pass_rate,
                "avg_latency": avg_latency,
                "model_in": sum(r.input_tokens or 0 for r in model_results),
                "model_out": sum(r.output_tokens or 0 for r in model_results),
                "judge_in": sum(c.judge_input_tokens or 0 for r in model_results for c in r.checks),
                "judge_out": sum(c.judge_output_tokens or 0 for r in model_results for c in r.checks),
            }
        )
    return summaries


def _format_check(check: Any) -> dict[str, Any]:
    """Build sanitized check dictionary for template rendering."""
    j_lat = _format_short_latency(check.judge_latency_ms)
    if check.judge_input_tokens is not None or check.judge_output_tokens is not None:
        j_in = check.judge_input_tokens if check.judge_input_tokens is not None else "n/a"
        j_out = check.judge_output_tokens if check.judge_output_tokens is not None else "n/a"
        j_tok = f"{j_in} in / {j_out} out"
    else:
        j_tok = ""

    return {
        "type": check.type,
        "status": check.status,
        "score": check.score,
        "reason": scrub_keys(check.reason),
        "judge_model": scrub_keys(check.judge_model) if check.judge_model else None,
        "judge_latency_label": j_lat,
        "judge_tokens_label": j_tok,
    }


def build_html_context(run_result: RunResult) -> dict[str, Any]:
    """Build template context dictionary from a RunResult."""
    models: list[str] = []
    cases: list[str] = []
    for r in run_result.results:
        if r.model_id not in models:
            models.append(r.model_id)
        if r.case_id not in cases:
            cases.append(r.case_id)

    matrix: dict[tuple[str, str], dict[str, str]] = {}
    details: list[dict[str, Any]] = []

    for r in run_result.results:
        status_label = r.status if r.status is not None else "n/a"
        badge_class = r.status if r.status is not None else "na"
        short_lat = "" if r.status == "error" else _format_short_latency(r.latency_ms)

        matrix[(r.case_id, r.model_id)] = {
            "status_label": status_label,
            "badge_class": badge_class,
            "latency_label": short_lat,
        }

        in_tok = r.input_tokens if r.input_tokens is not None else "n/a"
        out_tok = r.output_tokens if r.output_tokens is not None else "n/a"

        details.append(
            {
                "case_id": scrub_keys(r.case_id),
                "model_id": scrub_keys(r.model_id),
                "provider": r.provider,
                "model": r.model,
                "temperature": r.temperature,
                "attempts": r.attempts,
                "status_label": status_label,
                "badge_class": badge_class,
                "latency_label": _format_latency(r.latency_ms),
                "tokens_label": f"{in_tok} in / {out_tok} out",
                "finish_reason": r.finish_reason,
                "prompt": scrub_keys(r.prompt),
                "text": scrub_keys(r.text) if r.text is not None else None,
                "error": scrub_keys(r.error) if r.error is not None else None,
                "checks": [_format_check(c) for c in r.checks],
            }
        )

    return {
        "suite_name": scrub_keys(run_result.suite_name),
        "promptverdict_version": run_result.promptverdict_version,
        "created_at": run_result.created_at,
        "total_results": len(run_result.results),
        "pass_count": run_result.pass_count,
        "fail_count": run_result.fail_count,
        "error_count": run_result.error_count,
        "incomplete_count": run_result.incomplete_count,
        "models": models,
        "cases": cases,
        "matrix": matrix,
        "model_summaries": _build_model_summaries(models, run_result.results),
        "details": details,
    }


def render_html_report(run_result: RunResult) -> str:
    """Render a RunResult as a self-contained HTML string."""
    template = _JINJA_ENV.get_template("template.html")
    context = build_html_context(run_result)
    return template.render(**context)


def write_html_report(run_result: RunResult, output_path: Path | str) -> Path:
    """Atomically write the rendered HTML report to output_path."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    html_content = render_html_report(run_result)

    fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(html_content)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return target
