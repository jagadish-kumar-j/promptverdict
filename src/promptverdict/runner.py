"""Run every case against every model and save run results.
Handles retries with backoff and saves runs atomically to disk.
"""

from __future__ import annotations

import inspect
import math
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from string import Formatter
from typing import Callable, Literal

from pydantic import BaseModel, Field

from . import __version__
from .config import load_suite
from .providers.base import Provider, ProviderResponse
from .scorers import CheckResult, score_check
from .scorers.base import format_reason

_RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
_RETRY_AFTER_CAP = 60
_BACKOFF_BASE = 1.0
_BACKOFF_CAP = 30.0


def _promptverdict_version() -> str:
    """Return the installed package version with a fallback."""
    try:
        return version("promptverdict")
    except PackageNotFoundError:
        return __version__


class CaseResult(BaseModel):
    """Result for a single case/model combination."""

    case_id: str
    model_id: str
    provider: str
    model: str
    attempts: int
    prompt: str
    text: str | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None
    status_code: int | None = None
    finish_reason: str | None = None
    temperature: float = 0.0
    status: Literal["pass", "fail", "error", "incomplete"] | None = None
    checks: list[CheckResult] = Field(default_factory=list)


class RunResult(BaseModel):
    """Result of a full run."""

    suite_name: str
    promptverdict_version: str
    created_at: str
    results: list[CaseResult]

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.results if r.status == "error")

    @property
    def fail_count(self) -> int:
        return sum(1 for r in self.results if r.status == "fail")

    @property
    def pass_count(self) -> int:
        return sum(1 for r in self.results if r.status == "pass")

    @property
    def incomplete_count(self) -> int:
        return sum(1 for r in self.results if r.status == "incomplete")


def _render_prompt(template: str, vars: dict[str, str]) -> str:
    """Render prompt template with simple identifier placeholders."""
    return Formatter().vformat(template, [], vars)


def _parse_retry_after(value: str | float | int | None) -> float | None:
    """Parse Retry-After header as seconds. Ignore invalid values."""
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value.strip()) if isinstance(value, str) else float(value)
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, _RETRY_AFTER_CAP)


def _is_retryable(response: ProviderResponse) -> bool:
    if response.retryable:
        return True
    if response.status_code in _RETRYABLE_STATUSES:
        return True
    return False


def _retry_after_from_response(response: ProviderResponse | None) -> float | None:
    """Extract and cap Retry-After delay in seconds from a 429 response."""
    if response is None or response.status_code != 429:
        return None
    return _parse_retry_after(response.retry_after)


def _retry_delay(response: ProviderResponse | None, attempt: int) -> float:
    """Return Retry-After delay when present on 429, else exponential backoff."""
    delay = _retry_after_from_response(response)
    if delay is not None:
        return delay
    return min(_BACKOFF_BASE * (2 ** (attempt - 1)), _BACKOFF_CAP)


def _call_provider_generate(
    provider: Provider,
    prompt: str,
    *,
    model: str,
    temperature: float,
    timeout: float,
    base_url: str | None,
) -> ProviderResponse:
    """Invoke provider.generate, forwarding base_url if accepted by the provider."""
    params = inspect.signature(provider.generate).parameters
    if "base_url" in params:
        return provider.generate(
            prompt,
            model=model,
            temperature=temperature,
            timeout=timeout,
            base_url=base_url,
        )
    return provider.generate(
        prompt,
        model=model,
        temperature=temperature,
        timeout=timeout,
    )


def run_suite(
    suite_path: str,
    provider_factory: Callable[[str], Provider],
    *,
    sleep: Callable[[float], None] = time.sleep,
    max_attempts: int = 3,
    timeout: float = 30.0,
    runs_dir: Path | str = Path("runs"),
    on_progress: Callable[[int, int, CaseResult], None] | None = None,
) -> RunResult:
    """Run every case against every model and save results.

    Never crashes on provider failures; each failure is recorded as an error.
    Providers are created once per provider type and closed at the end.
    """
    suite = load_suite(suite_path)
    total = len(suite.cases) * len(suite.models)
    models_by_id = {m.id: m for m in suite.models}

    providers: dict[str, Provider] = {}
    results: list[CaseResult] = []

    def _call_judge(judge_model_id: str, judge_prompt: str) -> ProviderResponse:
        if judge_model_id not in models_by_id:
            return ProviderResponse(
                error=f"judge model '{judge_model_id}' is not defined in suite models",
                status_code=None,
                retryable=False,
            )
        judge_cfg = models_by_id[judge_model_id]
        judge_provider_name = judge_cfg.provider
        if judge_provider_name not in providers:
            providers[judge_provider_name] = provider_factory(judge_provider_name)
        j_provider = providers[judge_provider_name]

        j_resp: ProviderResponse | None = None
        for att in range(1, max_attempts + 1):
            try:
                j_resp = _call_provider_generate(
                    j_provider,
                    judge_prompt,
                    model=judge_cfg.model,
                    temperature=0.0,
                    timeout=timeout,
                    base_url=judge_cfg.base_url,
                )
            except Exception as exc:  # noqa: BLE001 - never crash judge call
                j_resp = ProviderResponse(error=str(exc), status_code=None, retryable=False)

            if not _is_retryable(j_resp) or att >= max_attempts:
                break

            sleep(_retry_delay(j_resp, att))

        return j_resp or ProviderResponse(error="no response from judge", status_code=None, retryable=False)

    try:
        for case in suite.cases:
            prompt = _render_prompt(suite.prompt_template, case.vars)

            for model_cfg in suite.models:
                provider_name = model_cfg.provider
                if provider_name not in providers:
                    providers[provider_name] = provider_factory(provider_name)

                provider = providers[provider_name]
                model_name = model_cfg.model
                temperature = model_cfg.temperature

                response: ProviderResponse | None = None
                attempts = 0

                for attempt in range(1, max_attempts + 1):
                    attempts = attempt
                    try:
                        response = _call_provider_generate(
                            provider,
                            prompt,
                            model=model_name,
                            temperature=temperature,
                            timeout=timeout,
                            base_url=model_cfg.base_url,
                        )
                    except Exception as exc:  # noqa: BLE001 - never crash the run
                        response = ProviderResponse(
                            error=str(exc),
                            status_code=None,
                            retryable=False,
                        )

                    if not _is_retryable(response) or attempt >= max_attempts:
                        break

                    sleep(_retry_delay(response, attempt))

                provider_error = response.error if response else "no response"
                if provider_error is not None:
                    overall_status: Literal["pass", "fail", "error", "incomplete"] = "error"
                    check_results: list[CheckResult] = []
                else:
                    check_results = []
                    finish_reason = response.finish_reason if response else None
                    judge_context = {
                        "rendered_prompt": prompt,
                        "call_judge": _call_judge,
                    }
                    for check_cfg in case.checks:
                        if check_cfg.type == "llm_judge" and check_cfg.judge_model == model_cfg.id:
                            sys.stderr.write(
                                f"Warning: case '{case.id}' judge model '{check_cfg.judge_model}' is the same as model under test '{model_cfg.id}'\n"
                            )
                        try:
                            res = score_check(
                                response.text if response else None,
                                check_cfg,
                                judge_context=judge_context,
                            )
                        except Exception as exc:  # noqa: BLE001 - catch exceptions per check
                            res = CheckResult(
                                type=check_cfg.type,
                                status="error",
                                score=None,
                                reason=format_reason(f"check error: {exc}"),
                                judge_model=check_cfg.judge_model if check_cfg.type == "llm_judge" else None,
                            )
                        if res.status == "fail" and finish_reason and finish_reason != "STOP":
                            res.reason = format_reason(f"{res.reason} (response was cut off)")
                        check_results.append(res)

                    if any(c.status == "error" for c in check_results):
                        overall_status = "error"
                    elif any(c.status == "fail" for c in check_results):
                        overall_status = "fail"
                    elif any(c.status == "skipped" for c in check_results):
                        overall_status = "incomplete"
                    else:
                        overall_status = "pass"

                rounded_latency = (
                    float(round(response.latency_ms))
                    if response and response.latency_ms is not None
                    else None
                )

                case_result = CaseResult(
                    case_id=case.id,
                    model_id=model_cfg.id,
                    provider=provider_name,
                    model=model_name,
                    attempts=attempts,
                    prompt=prompt,
                    text=response.text if response else None,
                    latency_ms=rounded_latency,
                    input_tokens=response.input_tokens if response else None,
                    output_tokens=response.output_tokens if response else None,
                    error=provider_error,
                    status_code=response.status_code if response else None,
                    finish_reason=response.finish_reason if response else None,
                    temperature=temperature,
                    status=overall_status,
                    checks=check_results,
                )
                results.append(case_result)
                if on_progress is not None:
                    try:
                        on_progress(len(results), total, case_result)
                    except Exception:  # noqa: BLE001 - progress errors must never abort run
                        pass
    finally:
        for provider in providers.values():
            try:
                provider.close()
            except Exception:  # noqa: BLE001 - never crash on close
                pass

    run_result = RunResult(
        suite_name=suite.name,
        promptverdict_version=_promptverdict_version(),
        created_at=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
        results=results,
    )

    _save_run(run_result, runs_dir)
    return run_result


def _save_run(run_result: RunResult, runs_dir: Path | str) -> None:
    """Atomically save the run result to runs_dir."""
    runs_path = Path(runs_dir)
    runs_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = f"{timestamp}.json"
    target = runs_path / filename

    payload = run_result.model_dump_json(indent=2)
    fd, tmp_path = tempfile.mkstemp(dir=runs_path, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
