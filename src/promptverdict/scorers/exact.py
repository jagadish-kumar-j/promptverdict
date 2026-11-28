"""Deterministic exact-matching scorers for promptverdict checks.
Implements equals, contains, and regex pattern matching scorers.
"""

from __future__ import annotations

import re

from ..config import CheckConfig
from .base import CheckResult, Scorer, format_reason


class EqualsScorer(Scorer):
    """Scorer that checks if response equals expected value after stripping."""

    def score(self, text: str | None, check: CheckConfig) -> CheckResult:
        if text is None or not text.strip():
            return CheckResult(
                type=check.type,
                status="fail",
                score=0.0,
                reason=format_reason("empty response"),
            )

        stripped = text.strip()
        expected = check.value or ""
        if check.case_sensitive:
            matched = stripped == expected
        else:
            matched = stripped.casefold() == expected.casefold()

        if matched:
            return CheckResult(
                type=check.type,
                status="pass",
                score=1.0,
                reason=format_reason("exact match"),
            )
        return CheckResult(
            type=check.type,
            status="fail",
            score=0.0,
            reason=format_reason(f"expected '{expected}', got '{stripped}'"),
        )


class ContainsScorer(Scorer):
    """Scorer that checks if expected substring is contained in response."""

    def score(self, text: str | None, check: CheckConfig) -> CheckResult:
        if text is None or not text.strip():
            return CheckResult(
                type=check.type,
                status="fail",
                score=0.0,
                reason=format_reason("empty response"),
            )

        target = check.value or ""
        if check.case_sensitive:
            matched = target in text
        else:
            matched = target.casefold() in text.casefold()

        if matched:
            return CheckResult(
                type=check.type,
                status="pass",
                score=1.0,
                reason=format_reason(f"found '{target}'"),
            )
        return CheckResult(
            type=check.type,
            status="fail",
            score=0.0,
            reason=format_reason(f"substring '{target}' not found"),
        )


class RegexScorer(Scorer):
    """Scorer that matches a regular expression pattern using re.search."""

    def score(self, text: str | None, check: CheckConfig) -> CheckResult:
        if text is None or not text.strip():
            return CheckResult(
                type=check.type,
                status="fail",
                score=0.0,
                reason=format_reason("empty response"),
            )

        pattern = check.value or ""
        flags = 0 if check.case_sensitive else re.IGNORECASE
        match = re.search(pattern, text, flags=flags)

        if match is not None:
            return CheckResult(
                type=check.type,
                status="pass",
                score=1.0,
                reason=format_reason(f"matched pattern '{pattern}'"),
            )
        return CheckResult(
            type=check.type,
            status="fail",
            score=0.0,
            reason=format_reason(f"pattern '{pattern}' did not match"),
        )
