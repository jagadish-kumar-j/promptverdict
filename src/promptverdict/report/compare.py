"""Terminal comparison report rendering using Rich Text objects.
Displays warnings, grouped pair diffs, model summaries, and breakdown lines.
"""

from __future__ import annotations

import io
import os
import sys
from typing import Any

from rich.console import Console
from rich.text import Text

from ..compare import (
    SECTION_ORDER,
    ComparisonResult,
    ModelSummaryDiff,
    PairComparison,
)
from ..redact import scrub_keys
from ._safe import SafeStream

_STYLE_BY_CLASS = {
    "regression": "red",
    "improvement": "green",
    "newly_errored": "bold red",
    "recovered": "cyan",
    "changed": "yellow",
    "added": "blue",
    "removed": "magenta",
    "unchanged": "dim",
    "unknown": "dim",
}


def _fmt_ms_delta(delta: float | None) -> str:
    """Format a millisecond latency delta cleanly."""
    if delta is None:
        return "n/a ms"
    if float(delta).is_integer():
        return f"{int(delta):+d} ms"
    return f"{delta:+.1f} ms"


def _fmt_ms_abs(value: float | None) -> str:
    """Format an absolute millisecond latency value cleanly."""
    if value is None:
        return "n/a"
    if float(value).is_integer():
        return f"{int(value)} ms"
    return f"{value:.1f} ms"


def _fmt_int_delta(delta: int | None) -> str:
    """Format an integer token delta with explicit sign."""
    if delta is None:
        return "n/a"
    return f"{delta:+d}"


def _format_pair_line(pair: PairComparison) -> str:
    """Format a single compact comparison line for one (case_id, model_id) pair."""
    old_lbl = pair.old_status if pair.old_status is not None else "unknown"
    new_lbl = pair.new_status if pair.new_status is not None else "unknown"

    labels: list[str] = []
    if pair.verification_lost:
        labels.append("(verification lost)")
    if pair.prompt_changed:
        labels.append("prompt changed")
    if pair.judge_scored:
        labels.append("judge-scored (may be noisy)")
    labels_str = f" [{', '.join(labels)}]" if labels else ""

    reason_str = f": {pair.reason}" if pair.reason else ""

    if pair.classification == "added":
        lat_s = _fmt_ms_abs(pair.new_latency_ms)
        tok_s = (
            f"in {pair.model_tokens.new_input if pair.model_tokens.new_input is not None else 'n/a'} / "
            f"out {pair.model_tokens.new_output if pair.model_tokens.new_output is not None else 'n/a'} tok"
        )
        raw = f"{pair.case_id} {pair.model_id}: added ({new_lbl}) ({lat_s}, {tok_s}){labels_str}{reason_str}"
        return scrub_keys(raw)

    if pair.classification == "removed":
        raw = f"{pair.case_id} {pair.model_id}: removed ({old_lbl}){labels_str}"
        return scrub_keys(raw)

    lat_str = _fmt_ms_delta(pair.latency_delta_ms)
    mt = pair.model_tokens
    jt = pair.judge_tokens
    tok_str = (
        f"in {_fmt_int_delta(mt.input_delta)} / out {_fmt_int_delta(mt.output_delta)} tok, "
        f"judge in {_fmt_int_delta(jt.input_delta)} / out {_fmt_int_delta(jt.output_delta)} tok"
    )
    raw = f"{pair.case_id} {pair.model_id}: {old_lbl} -> {new_lbl} ({lat_str}, {tok_str}){labels_str}{reason_str}"
    return scrub_keys(raw)


def _format_model_summary_line(ms: ModelSummaryDiff) -> str:
    """Format one compact per-model aggregate summary line."""
    old_r = f"{ms.old_pass_rate:.1f}% ({ms.old_passed}/{ms.old_total})" if ms.old_pass_rate is not None else "n/a"
    new_r = f"{ms.new_pass_rate:.1f}% ({ms.new_passed}/{ms.new_total})" if ms.new_pass_rate is not None else "n/a"
    delta_r = f"{ms.pass_rate_delta_pct:+.1f}%" if ms.pass_rate_delta_pct is not None else "n/a"
    rate_str = f"pass {old_r} -> {new_r} ({delta_r})"

    lat_old = _fmt_ms_abs(ms.avg_latency_old_ms)
    lat_new = _fmt_ms_abs(ms.avg_latency_new_ms)
    lat_delta = _fmt_ms_delta(ms.avg_latency_delta_ms)
    lat_str = f"avg latency {lat_old} -> {lat_new} ({lat_delta})"

    mt = ms.model_tokens
    jt = ms.judge_tokens
    tot_d = _fmt_int_delta(ms.total_tokens_delta)
    tok_str = (
        f"tokens {tot_d} total "
        f"(model in {_fmt_int_delta(mt.input_delta)} / out {_fmt_int_delta(mt.output_delta)}; "
        f"judge in {_fmt_int_delta(jt.input_delta)} / out {_fmt_int_delta(jt.output_delta)})"
    )
    return scrub_keys(f"{ms.model_id}: {rate_str} | {lat_str} | {tok_str}")


def render_compare_report(
    comparison: ComparisonResult,
    file: Any | None = None,
    err_file: Any | None = None,
    width: int | None = None,
    no_color: bool | None = None,
) -> None:
    """Render comparability warnings to stderr and comparison output to stdout."""
    console_no_color = bool(os.environ.get("NO_COLOR")) if no_color is None else no_color

    target_err = err_file or sys.stderr
    err_console = Console(
        file=SafeStream(target_err),
        width=width,
        no_color=console_no_color,
        safe_box=True,
        highlight=False,
    )
    for warning in comparison.warnings:
        err_console.print(Text(scrub_keys(warning), style="yellow", overflow="fold"))

    target_out = file or sys.stdout
    out_console = Console(
        file=SafeStream(target_out),
        width=width,
        no_color=console_no_color,
        safe_box=True,
        highlight=False,
    )

    for category, heading in SECTION_ORDER:
        items = [p for p in comparison.pairs if p.classification == category]
        if not items:
            continue
        style = _STYLE_BY_CLASS[category]
        out_console.print(Text(f"{heading} ({len(items)}):", style="bold"))
        for pair in items:
            out_console.print(Text(f"  {_format_pair_line(pair)}", style=style, overflow="fold"))
        out_console.print()

    if comparison.model_summaries:
        out_console.print(Text("Model Summary:", style="bold"))
        for ms in comparison.model_summaries:
            out_console.print(Text(f"  {_format_model_summary_line(ms)}", overflow="fold"))
        out_console.print()

    breakdown = (
        f"Breakdown ({len(comparison.pairs)} total): "
        f"{comparison.regression_count} regressions, "
        f"{comparison.improvement_count} improvements, "
        f"{comparison.newly_errored_count} newly errored, "
        f"{comparison.recovered_count} recovered, "
        f"{comparison.changed_count} changed, "
        f"{comparison.added_count} added, "
        f"{comparison.removed_count} removed, "
        f"{comparison.unchanged_count} unchanged, "
        f"{comparison.unknown_count} unknown"
    )
    out_console.print(Text(breakdown), soft_wrap=True)

    summary_line = (
        f"Compare: {comparison.regression_count} regressions, "
        f"{comparison.improvement_count} improvements, "
        f"{comparison.newly_errored_count} newly errored, "
        f"{comparison.unchanged_count} unchanged"
    )
    out_console.print(Text(summary_line), soft_wrap=True)


def get_compare_report_text(
    comparison: ComparisonResult,
    width: int = 80,
    no_color: bool = True,
) -> tuple[str, str]:
    """Render comparison report to (stdout_text, stderr_text) for testing."""
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    render_compare_report(
        comparison,
        file=out_buf,
        err_file=err_buf,
        width=width,
        no_color=no_color,
    )
    return out_buf.getvalue(), err_buf.getvalue()
