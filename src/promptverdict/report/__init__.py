"""Terminal and HTML reporting implementations.
Provides report formatters for CLI visualization and test summaries.
"""

from .compare import (
    get_compare_report_text,
    render_compare_report,
)
from .html import (
    build_html_context,
    render_html_report,
    write_html_report,
)
from .terminal import (
    build_terminal_table,
    format_status_cell,
    get_terminal_report_text,
    render_terminal_report,
)

__all__ = [
    "build_html_context",
    "build_terminal_table",
    "format_status_cell",
    "get_compare_report_text",
    "get_terminal_report_text",
    "render_compare_report",
    "render_html_report",
    "render_terminal_report",
    "write_html_report",
]
