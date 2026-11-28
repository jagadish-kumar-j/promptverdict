"""JSON Schema scorer using jsonschema Draft 2020-12 validator.
Strips single markdown code fences and validates JSON structures.
"""

from __future__ import annotations

import json
import re

from jsonschema import Draft202012Validator

from ..config import CheckConfig
from .base import CheckResult, Scorer, format_reason


def _strip_fence(text: str) -> str:
    """Strip a single fenced code block if text starts and ends with ```.

    Returns the text inside the fence if exactly one fenced block exists,
    otherwise returns raw text unchanged.
    """
    trimmed = text.strip()
    if trimmed.count("```") != 2:
        return text
    if not (trimmed.startswith("```") and trimmed.endswith("```")):
        return text

    # Remove opening ``` and closing ```
    content = trimmed[3:-3]

    # Match optional language tag at start (e.g. "json", "JSON", etc.)
    # followed by a newline (\r?\n) or whitespace
    tag_match = re.match(r"^[a-zA-Z0-9_-]*(?:\r?\n|[ \t]+)", content)
    if tag_match:
        content = content[tag_match.end():]
    elif content.startswith("\r\n"):
        content = content[2:]
    elif content.startswith("\n"):
        content = content[1:]

    # Remove trailing newline if present before closing fence
    if content.endswith("\r\n"):
        content = content[:-2]
    elif content.endswith("\n"):
        content = content[:-1]

    return content.strip()


class JsonSchemaScorer(Scorer):
    """Scorer validating response against a JSON schema (Draft 2020-12)."""

    def score(self, text: str | None, check: CheckConfig) -> CheckResult:
        if text is None or not text.strip():
            return CheckResult(
                type=check.type,
                status="fail",
                score=0.0,
                reason=format_reason("empty response"),
            )

        raw = _strip_fence(text)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return CheckResult(
                type=check.type,
                status="fail",
                score=0.0,
                reason=format_reason(f"parse error: {exc.msg}"),
            )

        schema = check.schema_ or {}
        validator = Draft202012Validator(schema)
        errors = list(validator.iter_errors(data))

        if not errors:
            return CheckResult(
                type=check.type,
                status="pass",
                score=1.0,
                reason=format_reason("valid JSON matching schema"),
            )

        # Collect up to 3 schema error descriptions
        error_parts = []
        for err in errors[:3]:
            path = "/" + "/".join(str(p) for p in err.absolute_path) if err.absolute_path else "root"
            error_parts.append(f"{path}: {err.message}")

        details = "; ".join(error_parts)
        return CheckResult(
            type=check.type,
            status="fail",
            score=0.0,
            reason=format_reason(f"schema violation: {details}"),
        )
