"""Typer command-line interface for promptverdict.
Provides suite validation and model execution commands.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import typer
from dotenv import load_dotenv

from .compare import RunFileError, compare_runs, load_run_file
from .config import load_suite
from .providers.base import Provider
from .providers.gemini import GeminiProvider
from .providers.openai_compat import OpenAICompatProvider
from .redact import scrub_keys
from .report.compare import render_compare_report
from .report.html import write_html_report
from .report.terminal import render_terminal_report
from .runner import CaseResult, RunResult, run_suite

app = typer.Typer(add_completion=False)
validate_app = typer.Typer(add_completion=False)
app.add_typer(validate_app, name="validate")


def _extract_short_reason(error_str: str) -> str:
    """Extract a one-line short reason for progress reporting.

    Uses error.message if the body is JSON, else the first 100 characters.
    """
    if not error_str:
        return "unknown error"
    try:
        data = json.loads(error_str)
        if isinstance(data, dict):
            err_obj = data.get("error")
            if isinstance(err_obj, dict) and "message" in err_obj:
                msg = str(err_obj["message"])
            elif isinstance(err_obj, str):
                msg = err_obj
            elif "message" in data:
                msg = str(data["message"])
            else:
                msg = error_str
            return " ".join(msg.splitlines()).strip()[:100]
    except (ValueError, TypeError):
        pass

    first_line = " ".join(error_str.splitlines()).strip()
    return first_line[:100]


def _default_progress(i: int, total: int, cr: CaseResult) -> None:
    """Print one-line progress for a completed case to stderr."""
    status = cr.status or ("error" if cr.error else "pass")
    latency_s = (cr.latency_ms or 0.0) / 1000.0
    if status == "pass":
        msg = f"[{i}/{total}] {cr.case_id} {cr.model_id}: pass ({latency_s:.1f}s)"
    elif status == "incomplete":
        msg = f"[{i}/{total}] {cr.case_id} {cr.model_id}: incomplete ({latency_s:.1f}s)"
    elif status == "fail":
        first_fail = next((c.reason for c in cr.checks if c.status == "fail"), "check failed")
        short = _extract_short_reason(first_fail)
        msg = f"[{i}/{total}] {cr.case_id} {cr.model_id}: fail: {short}"
    else:
        short = _extract_short_reason(cr.error or "unknown error")
        msg = f"[{i}/{total}] {cr.case_id} {cr.model_id}: error: {short}"
    msg = scrub_keys(msg)
    typer.echo(msg, err=True)


def _default_provider_factory(provider_name: str) -> Provider:
    if provider_name == "gemini":
        return GeminiProvider()
    if provider_name == "openai_compat":
        return OpenAICompatProvider()
    raise ValueError(f"unsupported provider: {provider_name}")


def _has_gemini_model(suite) -> bool:
    return any(m.provider == "gemini" for m in suite.models)


def _needs_openai_key(suite) -> bool:
    return any(m.provider == "openai_compat" and not m.base_url for m in suite.models)


def _fail(message: str) -> None:
    for line in message.splitlines():
        typer.echo(f"Error: {line}", err=True)
    raise typer.Exit(code=1)


@validate_app.callback(invoke_without_command=True)
def validate(file: str = typer.Argument(...)) -> None:
    """Validate a promptverdict YAML suite without calling a model."""
    try:
        suite = load_suite(str(Path(file)))
    except ValueError as exc:
        for line in str(exc).splitlines():
            typer.echo(f"Error: {line}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"Valid suite: {suite.name}")


def run_command(
    file: str,
    provider_factory: Callable[[str], Provider] | None = None,
    on_progress: Callable[[int, int, CaseResult], None] | None = _default_progress,
) -> None:
    """Run a suite against all configured models.

    provider_factory is injectable for tests; defaults to real providers.
    """
    load_dotenv(override=False)

    factory = provider_factory or _default_provider_factory

    try:
        suite = load_suite(str(Path(file)))
    except ValueError as exc:
        for line in str(exc).splitlines():
            typer.echo(f"Error: {line}", err=True)
        raise typer.Exit(code=1) from None

    # Fast-fail: require GEMINI_API_KEY only if suite uses gemini.
    if _has_gemini_model(suite):
        if not os.environ.get("GEMINI_API_KEY"):
            _fail(
                "GEMINI_API_KEY is required to run a suite with a gemini model. "
                "Set it in your environment or a .env file."
            )

    # Fast-fail: require OPENAI_API_KEY when openai_compat uses default OpenAI URL.
    if _needs_openai_key(suite):
        if not os.environ.get("OPENAI_API_KEY"):
            _fail(
                "OPENAI_API_KEY is required to run an openai_compat model without a custom base_url. "
                "Set it in your environment or a .env file."
            )

    try:
        run_result = run_suite(
            str(Path(file)),
            factory,
            on_progress=on_progress,
        )
    except ValueError as exc:
        for line in str(exc).splitlines():
            typer.echo(f"Error: {line}", err=True)
        raise typer.Exit(code=1) from None

    n_pass = run_result.pass_count
    n_fail = run_result.fail_count
    n_error = run_result.error_count
    n_inc = run_result.incomplete_count
    total_results = len(run_result.results)

    render_terminal_report(run_result)

    typer.echo(
        f"Run complete: {run_result.suite_name}, {total_results} results "
        f"({n_pass} passed, {n_fail} failed, {n_error} errored, {n_inc} incomplete)"
    )
    if n_fail > 0 or n_error > 0:
        raise typer.Exit(code=1)


def _load_saved_run(file: str) -> RunResult:
    """Load and validate a saved run JSON file for display or HTML export."""
    path = Path(file)
    if not path.is_file():
        typer.echo(f"Error: file not found: {file}", err=True)
        raise typer.Exit(code=1)

    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        return RunResult.model_validate(data)
    except Exception as exc:
        typer.echo(f"Error: invalid run file: {exc}", err=True)
        raise typer.Exit(code=1) from None


def show_command(file: str) -> None:
    """Display the terminal report for a saved run JSON file."""
    run_result = _load_saved_run(file)
    render_terminal_report(run_result)


def report_command(file: str, *, output: str | None = None) -> None:
    """Generate a self-contained HTML report from a saved run JSON file."""
    run_result = _load_saved_run(file)
    target = Path(output) if output is not None else Path(file).with_suffix(".html")
    written = write_html_report(run_result, target)
    typer.echo(f"HTML report written: {written}")


def compare_command(old_file: str, new_file: str, *, no_fail: bool = False) -> None:
    """Compare two saved run JSON files and print regressions and deltas."""
    try:
        old_run = load_run_file(old_file)
        new_run = load_run_file(new_file)
    except RunFileError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from None

    comparison = compare_runs(old_run, new_run)
    render_compare_report(comparison)

    if not no_fail and (comparison.regression_count > 0 or comparison.newly_errored_count > 0):
        raise typer.Exit(code=1)


@app.command(name="run")
def run(file: str = typer.Argument(...)) -> None:
    """Run a promptverdict suite against all configured models."""
    run_command(file)


@app.command(name="show")
def show(file: str = typer.Argument(..., help="Path to a saved run JSON file")) -> None:
    """Display the report for a saved run JSON file."""
    show_command(file)


@app.command(name="report")
def report(
    file: str = typer.Argument(..., help="Path to a saved run JSON file"),
    output: str | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Destination HTML file path (defaults to <run-file>.html).",
    ),
) -> None:
    """Generate a self-contained HTML report from a saved run JSON file."""
    report_command(file, output=output)


@app.command(name="compare")
def compare(
    old_file: str = typer.Argument(..., help="Path to baseline (old) run JSON file"),
    new_file: str = typer.Argument(..., help="Path to candidate (new) run JSON file"),
    no_fail: bool = typer.Option(
        False,
        "--no-fail",
        help="Always exit 0 when both run files are valid.",
    ),
) -> None:
    """Compare two saved run JSON files for regressions and improvements."""
    compare_command(old_file, new_file, no_fail=no_fail)


if __name__ == "__main__":
    app()
