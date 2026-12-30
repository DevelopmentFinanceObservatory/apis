"""The warning a lost option probe leaves on its answer."""

from __future__ import annotations

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
)
from dfo_apis.search.runtime.errors import READ_DEADLINE_ERRORS


def lost_probe(exc: Exception, probe: str, left: str) -> Warning:
    """The warning on a `probe` lost to `exc`, under `OPTION_COVERAGE_TIMED_OUT` where it
    crossed a deadline, else `OPTION_COVERAGE_PROBE_FAILED`. `left` ends its message."""
    if isinstance(exc, READ_DEADLINE_ERRORS):
        return Warning(
            code=OPTION_COVERAGE_TIMED_OUT,
            severity="warn",
            message=f"{probe} ran past its deadline{left}",
        )
    return Warning(
        code=OPTION_COVERAGE_PROBE_FAILED,
        severity="warn",
        message=f"{probe} failed{left}",
    )
