"""Terminal report rendering using Rich tables and formatting.
Displays test case results, per-model summaries, and failure details.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from ..runner import CaseResult, RunResult


def _scrub_keys(text: str) -> str:
    """Scrub sensitive API keys from text."""
    for env_var in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        val = os.environ.get(env_var)
        if val and len(val) >= 4:
            text = text.replace(val, "[REDACTED]")
    return text


class _SafeStream:
    """Stream wrapper that replaces characters unencodable by the target stream."""

    def __init__(self, target: Any) -> None:
        self._target = target

    def write(self, s: str) -> int:
        encoding = getattr(self._target, "encoding", None) or "utf-8"
        try:
            encoded = s.encode(encoding, errors="replace")
            s = encoded.decode(encoding)
        except Exception:
            pass
        return self._target.write(s)

    def flush(self) -> None:
        if hasattr(self._target, "flush"):
            self._target.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def format_status_cell(cr: CaseResult | None) -> Text:
    """Format a table cell with status and latency, styled cleanly without markup parsing."""
    if cr is None:
        return Text("-", style="dim")
    if cr.status is None:
        return Text("n/a", style="dim")

    if cr.status == "error":
        return Text("error", style="bold red")

    status_str = cr.status
    if cr.latency_ms is not None:
        latency_s = cr.latency_ms / 1000.0
        text = f"{status_str} ({latency_s:.1f}s)"
    else:
        text = status_str

    if cr.status == "pass":
        style = "green"
    elif cr.status == "fail":
        style = "red"
    elif cr.status == "incomplete":
        style = "yellow"
    else:
        style = "white"

    return Text(text, style=style)


def build_terminal_table(run_result: RunResult) -> Table:
    """Construct a Rich table with cases as rows and models as columns."""
    models: list[str] = []
    for r in run_result.results:
        if r.model_id not in models:
            models.append(r.model_id)

    cases: list[str] = []
    for r in run_result.results:
        if r.case_id not in cases:
            cases.append(r.case_id)

    lookup: dict[tuple[str, str], CaseResult] = {
        (r.case_id, r.model_id): r for r in run_result.results
    }

    table = Table(
        box=box.ROUNDED,
        safe_box=True,
        show_header=True,
        header_style="bold",
    )
    table.add_column("Case", overflow="fold")
    for model_id in models:
        table.add_column(escape(model_id), overflow="fold")

    for case_id in cases:
        row: list[Text] = [Text(case_id, overflow="fold")]
        for model_id in models:
            cr = lookup.get((case_id, model_id))
            row.append(format_status_cell(cr))
        table.add_row(*row)

    return table


def render_terminal_report(
    run_result: RunResult,
    file: Any | None = None,
    width: int | None = None,
    no_color: bool | None = None,
) -> None:
    """Render the full terminal report: table, per-model summary, and failures."""
    target_file = file or sys.stdout
    safe_file = _SafeStream(target_file)

    if no_color is not None:
        console_no_color = no_color
    else:
        console_no_color = bool(os.environ.get("NO_COLOR"))

    console = Console(
        file=safe_file,
        width=width,
        no_color=console_no_color,
        safe_box=True,
        highlight=False,
    )

    models: list[str] = []
    for r in run_result.results:
        if r.model_id not in models:
            models.append(r.model_id)

    # 1. Main Case x Model table
    table = build_terminal_table(run_result)
    console.print(table)
    console.print()

    # 2. Per-model summary
    console.print(Text("Summary:", style="bold"))
    for model_id in models:
        model_results = [r for r in run_result.results if r.model_id == model_id]
        total = len(model_results)
        passed = sum(1 for r in model_results if r.status == "pass")

        if total == 0:
            pass_rate_str = "n/a (0/0)"
        else:
            pct = (passed / total) * 100.0
            pass_rate_str = f"{pct:.1f}% ({passed}/{total})"

        non_error = [
            r for r in model_results if r.status != "error" and r.latency_ms is not None
        ]
        if non_error:
            avg_ms = sum(r.latency_ms for r in non_error) / len(non_error)
            avg_lat_str = f"{avg_ms / 1000.0:.1f}s"
        else:
            avg_lat_str = "-"

        model_in = sum(r.input_tokens or 0 for r in model_results)
        model_out = sum(r.output_tokens or 0 for r in model_results)
        judge_in = sum(
            c.judge_input_tokens or 0 for r in model_results for c in r.checks
        )
        judge_out = sum(
            c.judge_output_tokens or 0 for r in model_results for c in r.checks
        )
        token_str = (
            f"tokens: {model_in} in / {model_out} out; judge: {judge_in} in / {judge_out} out"
        )

        summary_line = (
            f"{model_id}: {pass_rate_str} pass | avg latency {avg_lat_str} | {token_str}"
        )
        console.print(Text(summary_line))

    # 3. Non-pass details
    non_pass_lines: list[str] = []
    for cr in run_result.results:
        if cr.status in ("pass", None):
            continue

        if cr.status == "error":
            err_text = cr.error or "unknown error"
            err_clean = " ".join(err_text.splitlines()).strip()
            line = _scrub_keys(f"{cr.case_id} {cr.model_id}: error: {err_clean}")
            non_pass_lines.append(line[:120])
        else:
            failing = [
                c for c in cr.checks if c.status in ("fail", "error", "skipped")
            ]
            if not failing:
                line = _scrub_keys(f"{cr.case_id} {cr.model_id}: {cr.status}")
                non_pass_lines.append(line[:120])
            else:
                for c in failing[:3]:
                    reason_clean = " ".join(c.reason.splitlines()).strip()
                    line = _scrub_keys(f"{cr.case_id} {cr.model_id}: [{c.type}] {reason_clean}")
                    non_pass_lines.append(line[:120])
                if len(failing) > 3:
                    extra = len(failing) - 3
                    non_pass_lines.append(
                        _scrub_keys(f"{cr.case_id} {cr.model_id}: +{extra} more")
                    )

    if non_pass_lines:
        console.print()
        console.print(Text("Failures and errors:", style="bold red"))
        for line in non_pass_lines:
            console.print(Text(line))


def get_terminal_report_text(
    run_result: RunResult,
    width: int = 80,
    no_color: bool = True,
) -> str:
    """Render terminal report to a string for testing and inspection."""
    import io

    buf = io.StringIO()
    render_terminal_report(run_result, file=buf, width=width, no_color=no_color)
    return buf.getvalue()
