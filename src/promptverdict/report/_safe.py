"""Encoding-safe stream wrapper for Rich terminal consoles.
Replaces unencodable characters so non-UTF8 terminals never raise UnicodeEncodeError.
"""

from __future__ import annotations

from typing import Any


class SafeStream:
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
