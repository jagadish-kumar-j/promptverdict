"""Scorers package for promptverdict test check evaluation.
Provides scorer implementations and the dispatch function score_check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import CheckResult, Scorer, format_reason
from .exact import ContainsScorer, EqualsScorer, RegexScorer
from .json_schema import JsonSchemaScorer
from .llm_judge import LlmJudgeScorer

if TYPE_CHECKING:
    from ..config import CheckConfig

_SCORERS: dict[str, Scorer] = {
    "equals": EqualsScorer(),
    "contains": ContainsScorer(),
    "regex": RegexScorer(),
    "json_schema": JsonSchemaScorer(),
    "llm_judge": LlmJudgeScorer(),
}


def score_check(
    text: str | None,
    check: CheckConfig,
    *,
    judge_context: dict[str, Any] | None = None,
) -> CheckResult:
    """Score a single check against response text.

    Catches any unexpected exception and records it as status error.
    Optional judge_context is used only by the llm_judge path.
    """
    scorer = _SCORERS.get(check.type)
    if scorer is None:
        return CheckResult(
            type=check.type,
            status="error",
            score=None,
            reason=format_reason(f"unsupported check type '{check.type}'"),
        )

    try:
        if check.type == "llm_judge":
            ctx = judge_context or {}
            return scorer.score(
                text,
                check,
                rendered_prompt=ctx.get("rendered_prompt"),
                call_judge=ctx.get("call_judge"),
            )
        return scorer.score(text, check)
    except Exception as exc:  # noqa: BLE001 - catch exceptions per check
        return CheckResult(
            type=check.type,
            status="error",
            score=None,
            reason=format_reason(f"check error: {exc}"),
            judge_model=check.judge_model if check.type == "llm_judge" else None,
        )
