"""Terminal and HTML reporting implementations.
Provides report formatters for CLI visualization and test summaries.
"""

from .terminal import (
    build_terminal_table,
    format_status_cell,
    get_terminal_report_text,
    render_terminal_report,
)

__all__ = [
    "build_terminal_table",
    "format_status_cell",
    "get_terminal_report_text",
    "render_terminal_report",
]
