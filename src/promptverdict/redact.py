"""Shared secret redaction helpers for error messages and reports.
Scrubs explicit secret strings and configured API key environment variables.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

DEFAULT_SECRET_ENV_VARS: tuple[str, ...] = ("GEMINI_API_KEY", "OPENAI_API_KEY")


def scrub_secret(text: str | None, secret: str | None) -> str | None:
    """Replace occurrences of a specific secret string with [REDACTED]."""
    if not text or not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def scrub_keys(
    text: str,
    env_vars: Iterable[str] = DEFAULT_SECRET_ENV_VARS,
) -> str:
    """Scrub API keys found in environment variables from text."""
    for env_var in env_vars:
        val = os.environ.get(env_var)
        if val and len(val) >= 4:
            text = text.replace(val, "[REDACTED]")
    return text
