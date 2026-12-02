"""Compare two saved promptverdict run JSON files for regressions and deltas.
Classifies case/model pairs, calculates latency/token changes, and collects warnings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .redact import scrub_keys
from .runner import CaseResult, RunResult
from .scorers.base import format_reason

Classification = Literal[
    "regression",
    "improvement",
    "newly_errored",
    "recovered",
    "changed",
    "added",
    "removed",
    "unchanged",
    "unknown",
]

SECTION_ORDER: tuple[tuple[Classification, str], ...] = (
    ("regression", "Regressions"),
    ("improvement", "Improvements"),
    ("newly_errored", "Newly errored"),
    ("recovered", "Recovered"),
    ("changed", "Changed"),
    ("added", "Added"),
    ("removed", "Removed"),
    ("unchanged", "Unchanged"),
    ("unknown", "Unknown"),
)


class RunFileError(ValueError):
    """Raised when a saved run file is missing, unreadable, or invalid."""


class TokenDelta(BaseModel):
    """Input and output token counts and deltas between two runs."""

    model_config = ConfigDict(extra="forbid")

    old_input: int | None = None
    new_input: int | None = None
    input_delta: int | None = None
    old_output: int | None = None
    new_output: int | None = None
    output_delta: int | None = None


class PairComparison(BaseModel):
    """Comparison result for a single (case_id, model_id) pair."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    model_id: str
    classification: Classification
    old_status: str | None = None
    new_status: str | None = None
    old_latency_ms: float | None = None
    new_latency_ms: float | None = None
    latency_delta_ms: float | None = None
    model_tokens: TokenDelta
    judge_tokens: TokenDelta
    prompt_changed: bool = False
    judge_scored: bool = False
    verification_lost: bool = False
    reason: str | None = None


class ModelSummaryDiff(BaseModel):
    """Per-model aggregate comparison metrics between old and new runs."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    old_passed: int
    old_total: int
    old_pass_rate: float | None = None
    new_passed: int
    new_total: int
    new_pass_rate: float | None = None
    pass_rate_delta_pct: float | None = None
    avg_latency_old_ms: float | None = None
    avg_latency_new_ms: float | None = None
    avg_latency_delta_ms: float | None = None
    model_tokens: TokenDelta
    judge_tokens: TokenDelta
    total_tokens_delta: int | None = None


class ComparisonResult(BaseModel):
    """Full structured diff between an old run and a new run."""

    model_config = ConfigDict(extra="forbid")

    old_suite_name: str
    new_suite_name: str
    old_version: str
    new_version: str
    warnings: list[str]
    pairs: list[PairComparison]
    model_summaries: list[ModelSummaryDiff]

    @property
    def regression_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "regression")

    @property
    def improvement_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "improvement")

    @property
    def newly_errored_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "newly_errored")

    @property
    def recovered_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "recovered")

    @property
    def changed_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "changed")

    @property
    def added_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "added")

    @property
    def removed_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "removed")

    @property
    def unchanged_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "unchanged")

    @property
    def unknown_count(self) -> int:
        return sum(1 for p in self.pairs if p.classification == "unknown")


def _one_line(text: object) -> str:
    """Collapse any multiline message into a single clean line."""
    return " ".join(str(text).splitlines()).strip()


def load_run_file(path: str | Path) -> RunResult:
    """Load and validate a saved run JSON file using utf-8-sig encoding."""
    target = Path(path)
    if not target.exists():
        raise RunFileError(f"file not found: {path}")
    if not target.is_file():
        raise RunFileError(f"not a file: {path}")

    try:
        with open(target, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise RunFileError(f"invalid run file '{path}': {_one_line(exc)}") from None

    try:
        run_result = RunResult.model_validate(data)
    except Exception as exc:
        raise RunFileError(f"invalid run file '{path}': {_one_line(exc)}") from None

    seen: set[tuple[str, str]] = set()
    for cr in run_result.results:
        key = (cr.case_id, cr.model_id)
        if key in seen:
            raise RunFileError(
                f"invalid run file '{path}': duplicate result for ({cr.case_id}, {cr.model_id})"
            )
        seen.add(key)

    return run_result


def _classify_pair(
    old_cr: CaseResult | None,
    new_cr: CaseResult | None,
) -> Classification:
    """Classify status transition between two CaseResult records."""
    if old_cr is None:
        return "added"
    if new_cr is None:
        return "removed"

    old_status = old_cr.status
    new_status = new_cr.status

    if old_status is None or new_status is None:
        return "unknown"
    if old_status == new_status:
        return "unchanged"
    if new_status == "error":
        return "newly_errored"
    if old_status == "error" and new_status in {"pass", "fail"}:
        return "recovered"
    if old_status == "pass" and new_status == "fail":
        return "regression"
    if old_status == "fail" and new_status == "pass":
        return "improvement"
    return "changed"


def _diff_int(old_val: int | None, new_val: int | None) -> int | None:
    """Return integer delta when both endpoints are known."""
    if old_val is None or new_val is None:
        return None
    return new_val - old_val


def _sum_judge_tokens(cr: CaseResult | None) -> tuple[int | None, int | None]:
    """Sum judge input/output tokens across checks on a CaseResult."""
    if cr is None:
        return None, None
    judge_checks = [c for c in cr.checks if c.type == "llm_judge"]
    if not judge_checks:
        return 0, 0
    in_vals = [c.judge_input_tokens for c in judge_checks if c.judge_input_tokens is not None]
    out_vals = [c.judge_output_tokens for c in judge_checks if c.judge_output_tokens is not None]
    in_sum = sum(in_vals) if in_vals else None
    out_sum = sum(out_vals) if out_vals else None
    return in_sum, out_sum


def _has_judge_check(cr: CaseResult | None) -> bool:
    """Return True if a CaseResult contains at least one llm_judge check."""
    return bool(cr and any(c.type == "llm_judge" for c in cr.checks))


def _extract_reason(cr: CaseResult | None) -> str | None:
    """Extract a concise, key-scrubbed error or check failure reason."""
    if cr is None:
        return None
    if cr.status == "error":
        raw = cr.error or "unknown error"
        return format_reason(scrub_keys(raw))
    if cr.status in {"fail", "incomplete"}:
        failing = [c for c in cr.checks if c.status in {"fail", "error", "skipped"}]
        if failing:
            return format_reason(scrub_keys(failing[0].reason))
    return None


def _collect_warnings(old_run: RunResult, new_run: RunResult) -> list[str]:
    """Collect comparability warnings for differing suites, versions, or model configs."""
    warnings: list[str] = []
    if old_run.suite_name != new_run.suite_name:
        warnings.append(
            f"Warning: comparing different suites: '{old_run.suite_name}' vs '{new_run.suite_name}'"
        )
    if old_run.promptverdict_version != new_run.promptverdict_version:
        warnings.append(
            "Warning: different promptverdict versions: "
            f"'{old_run.promptverdict_version}' vs '{new_run.promptverdict_version}'"
        )

    old_models: dict[str, tuple[str, str, float]] = {}
    for r in old_run.results:
        old_models.setdefault(r.model_id, (r.provider, r.model, r.temperature))

    new_models: dict[str, tuple[str, str, float]] = {}
    for r in new_run.results:
        new_models.setdefault(r.model_id, (r.provider, r.model, r.temperature))

    seen_models: list[str] = list(old_models.keys())
    for m_id in new_models:
        if m_id not in old_models:
            seen_models.append(m_id)

    for model_id in seen_models:
        if model_id not in old_models or model_id not in new_models:
            continue
        old_cfg = old_models[model_id]
        new_cfg = new_models[model_id]
        diffs: list[str] = []
        if old_cfg[0] != new_cfg[0]:
            diffs.append(f"provider: {old_cfg[0]} -> {new_cfg[0]}")
        if old_cfg[1] != new_cfg[1]:
            diffs.append(f"model: {old_cfg[1]} -> {new_cfg[1]}")
        if old_cfg[2] != new_cfg[2]:
            diffs.append(f"temperature: {old_cfg[2]} -> {new_cfg[2]}")
        if diffs:
            warnings.append(
                scrub_keys(
                    f"Warning: model '{model_id}' configuration changed: {', '.join(diffs)}"
                )
            )

    return warnings


def _build_pair(
    case_id: str,
    model_id: str,
    old_cr: CaseResult | None,
    new_cr: CaseResult | None,
) -> PairComparison:
    """Build a PairComparison for one (case_id, model_id) pair."""
    classification = _classify_pair(old_cr, new_cr)
    old_status = old_cr.status if old_cr else None
    new_status = new_cr.status if new_cr else None

    old_lat = old_cr.latency_ms if old_cr else None
    new_lat = new_cr.latency_ms if new_cr else None
    lat_delta = (
        round(new_lat - old_lat, 2)
        if old_lat is not None and new_lat is not None
        else None
    )

    old_in = old_cr.input_tokens if old_cr else None
    new_in = new_cr.input_tokens if new_cr else None
    old_out = old_cr.output_tokens if old_cr else None
    new_out = new_cr.output_tokens if new_cr else None
    model_tokens = TokenDelta(
        old_input=old_in,
        new_input=new_in,
        input_delta=_diff_int(old_in, new_in),
        old_output=old_out,
        new_output=new_out,
        output_delta=_diff_int(old_out, new_out),
    )

    old_j_in, old_j_out = _sum_judge_tokens(old_cr)
    new_j_in, new_j_out = _sum_judge_tokens(new_cr)
    judge_tokens = TokenDelta(
        old_input=old_j_in,
        new_input=new_j_in,
        input_delta=_diff_int(old_j_in, new_j_in),
        old_output=old_j_out,
        new_output=new_j_out,
        output_delta=_diff_int(old_j_out, new_j_out),
    )

    prompt_changed = (
        old_cr is not None and new_cr is not None and old_cr.prompt != new_cr.prompt
    )
    judge_scored = classification in {"regression", "improvement"} and (
        _has_judge_check(old_cr) or _has_judge_check(new_cr)
    )
    verification_lost = (
        old_status in {"pass", "fail"} and new_status == "incomplete"
    )

    reason = _extract_reason(new_cr if new_cr is not None else old_cr)

    return PairComparison(
        case_id=case_id,
        model_id=model_id,
        classification=classification,
        old_status=old_status,
        new_status=new_status,
        old_latency_ms=old_lat,
        new_latency_ms=new_lat,
        latency_delta_ms=lat_delta,
        model_tokens=model_tokens,
        judge_tokens=judge_tokens,
        prompt_changed=prompt_changed,
        judge_scored=judge_scored,
        verification_lost=verification_lost,
        reason=reason,
    )


def _avg_non_error_latency(results: list[CaseResult]) -> float | None:
    """Compute mean latency in ms over non-error results with latency recorded."""
    vals = [r.latency_ms for r in results if r.status != "error" and r.latency_ms is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def _sum_model_tokens(results: list[CaseResult]) -> tuple[int | None, int | None, int | None, int | None]:
    """Sum model and judge tokens separately for a list of CaseResult objects."""
    if not results:
        return None, None, None, None
    m_in = sum(r.input_tokens or 0 for r in results)
    m_out = sum(r.output_tokens or 0 for r in results)
    j_in = sum(c.judge_input_tokens or 0 for r in results for c in r.checks)
    j_out = sum(c.judge_output_tokens or 0 for r in results for c in r.checks)
    return m_in, m_out, j_in, j_out


def _build_model_summaries(
    old_run: RunResult,
    new_run: RunResult,
) -> list[ModelSummaryDiff]:
    """Build per-model aggregate pass-rate, latency, and token changes."""
    model_ids: list[str] = []
    for r in old_run.results:
        if r.model_id not in model_ids:
            model_ids.append(r.model_id)
    for r in new_run.results:
        if r.model_id not in model_ids:
            model_ids.append(r.model_id)

    summaries: list[ModelSummaryDiff] = []
    for model_id in model_ids:
        old_res = [r for r in old_run.results if r.model_id == model_id]
        new_res = [r for r in new_run.results if r.model_id == model_id]

        old_total = len(old_res)
        old_passed = sum(1 for r in old_res if r.status == "pass")
        old_rate = round((old_passed / old_total) * 100.0, 1) if old_total > 0 else None

        new_total = len(new_res)
        new_passed = sum(1 for r in new_res if r.status == "pass")
        new_rate = round((new_passed / new_total) * 100.0, 1) if new_total > 0 else None

        rate_delta = (
            round(new_rate - old_rate, 1)
            if old_rate is not None and new_rate is not None
            else None
        )

        lat_old = _avg_non_error_latency(old_res)
        lat_new = _avg_non_error_latency(new_res)
        lat_delta = (
            round(lat_new - lat_old, 2)
            if lat_old is not None and lat_new is not None
            else None
        )

        old_m_in, old_m_out, old_j_in, old_j_out = _sum_model_tokens(old_res)
        new_m_in, new_m_out, new_j_in, new_j_out = _sum_model_tokens(new_res)

        model_tokens = TokenDelta(
            old_input=old_m_in,
            new_input=new_m_in,
            input_delta=_diff_int(old_m_in, new_m_in),
            old_output=old_m_out,
            new_output=new_m_out,
            output_delta=_diff_int(old_m_out, new_m_out),
        )
        judge_tokens = TokenDelta(
            old_input=old_j_in,
            new_input=new_j_in,
            input_delta=_diff_int(old_j_in, new_j_in),
            old_output=old_j_out,
            new_output=new_j_out,
            output_delta=_diff_int(old_j_out, new_j_out),
        )

        if (
            old_m_in is not None
            and old_m_out is not None
            and old_j_in is not None
            and old_j_out is not None
            and new_m_in is not None
            and new_m_out is not None
            and new_j_in is not None
            and new_j_out is not None
        ):
            total_delta: int | None = (
                (new_m_in + new_m_out + new_j_in + new_j_out)
                - (old_m_in + old_m_out + old_j_in + old_j_out)
            )
        else:
            total_delta = None

        summaries.append(
            ModelSummaryDiff(
                model_id=model_id,
                old_passed=old_passed,
                old_total=old_total,
                old_pass_rate=old_rate,
                new_passed=new_passed,
                new_total=new_total,
                new_pass_rate=new_rate,
                pass_rate_delta_pct=rate_delta,
                avg_latency_old_ms=lat_old,
                avg_latency_new_ms=lat_new,
                avg_latency_delta_ms=lat_delta,
                model_tokens=model_tokens,
                judge_tokens=judge_tokens,
                total_tokens_delta=total_delta,
            )
        )

    return summaries


def compare_runs(old_run: RunResult, new_run: RunResult) -> ComparisonResult:
    """Compare two validated RunResult instances and return structured diffs."""
    old_map = {(r.case_id, r.model_id): r for r in old_run.results}
    new_map = {(r.case_id, r.model_id): r for r in new_run.results}

    ordered_keys: list[tuple[str, str]] = list(old_map.keys())
    for key in new_map:
        if key not in old_map:
            ordered_keys.append(key)

    raw_pairs = [
        _build_pair(case_id, model_id, old_map.get((case_id, model_id)), new_map.get((case_id, model_id)))
        for case_id, model_id in ordered_keys
    ]

    rank = {cat: idx for idx, (cat, _) in enumerate(SECTION_ORDER)}
    sorted_pairs = sorted(raw_pairs, key=lambda p: rank[p.classification])

    return ComparisonResult(
        old_suite_name=old_run.suite_name,
        new_suite_name=new_run.suite_name,
        old_version=old_run.promptverdict_version,
        new_version=new_run.promptverdict_version,
        warnings=_collect_warnings(old_run, new_run),
        pairs=sorted_pairs,
        model_summaries=_build_model_summaries(old_run, new_run),
    )
