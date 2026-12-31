"""DidItSee — trace what enters a language or vision-language model."""

from .api import inspect_batch, inspect_image, inspect_media, inspect_video
from .audit import sweep
from .catalog import MODELS
from .context import capture_inputs, diff_inputs, trace_request
from .diagnostics import context_report, save_diagnostic
from .report import Report, compare
from .sampling import Event
from .training import audit_batch, audit_row

__version__ = "0.3.0"
__all__ = [
    "MODELS",
    "audit_batch",
    "audit_row",
    "sweep",
    "trace_request",
    "capture_inputs",
    "diff_inputs",
    "save_diagnostic",
    "context_report",
    "inspect_batch",
    "Event",
    "Report",
    "compare",
    "inspect_image",
    "inspect_media",
    "inspect_video",
]
