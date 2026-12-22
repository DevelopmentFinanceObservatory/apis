from __future__ import annotations

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
)
from dfo_apis.search.runtime.errors import READ_DEADLINE_ERRORS
from search.engine.events import (
    EntityOptionsEvent,
    FacetOptionsEvent,
    ObservationsEvent,
    SlotOptionsEvent,
)

# Events and warnings from one trailing option-coverage probe.
_OptionEvent = SlotOptionsEvent | EntityOptionsEvent | FacetOptionsEvent


_OptionProbeResult = tuple[tuple[_OptionEvent, ...], tuple[Warning, ...]]


# One observation event and its warnings. The fetch always returns
# SpecObservations. An omitted preview is recorded in its `omitted` field.
# Its task relaunch rules differ from option coverage.
_ObsProbeResult = tuple[tuple[ObservationsEvent, ...], tuple[Warning, ...]]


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
