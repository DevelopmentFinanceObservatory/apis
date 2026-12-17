from __future__ import annotations

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.resolve.records.events import (
    EntityOptionsEvent,
    FacetOptionsEvent,
    ObservationsEvent,
    SlotOptionsEvent,
)

# Events and warnings from one trailing option-coverage probe.
OptionEvent = SlotOptionsEvent | EntityOptionsEvent | FacetOptionsEvent


OptionProbeResult = tuple[tuple[OptionEvent, ...], tuple[Warning, ...]]


# One observation event and its warnings. The fetch always returns
# SpecObservations. An omitted preview is recorded in its `omitted` field.
# Its task relaunch rules differ from option coverage.
ObsProbeResult = tuple[tuple[ObservationsEvent, ...], tuple[Warning, ...]]
