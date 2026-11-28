"""Base interfaces and result models for test check scorers.
Defines CheckResult and the abstract Scorer interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from ..config import CheckConfig


def format_reason(reason: str, max_length: int = 120) -> str:
    """Collapse newlines to spaces and cap at max_length characters."""
    collapsed = " ".join(reason.splitlines()).strip()
    return collapsed[:max_length] if len(collapsed) > max_length else collapsed


class CheckResult(BaseModel):
    """Result of evaluating a single check against model response."""

    model_config = ConfigDict(extra="forbid")

    type: str
    status: Literal["pass", "fail", "error", "skipped"]
    score: float | None = None
    reason: str
    judge_model: str | None = None
    judge_latency_ms: float | None = None
    judge_input_tokens: int | None = None
    judge_output_tokens: int | None = None


class Scorer(ABC):
    """Abstract base class for all check scorers."""

    @abstractmethod
    def score(self, text: str | None, check: CheckConfig) -> CheckResult:
        """Score the response text against the given check configuration."""
        raise NotImplementedError
