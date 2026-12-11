from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.datasets.versions.manifests.description_record import summed_refs


def _counts_recorded(trace: Mapping[str, Any]) -> bool:
    """Whether every `StatVar` `trace` resolved records its observation count."""
    entries = trace.get("resolved_stat_vars") or ()
    return all(isinstance(entry.get("observation_count"), int) for entry in entries)


def recorded_contributors(trace: Mapping[str, Any]) -> list[str] | None:
    """The statistical variables with data in a dataset version whose trace is `trace`, as bare dcids, when
    the trace counts the observations of every `StatVar` it resolved (`summed_refs`), else
    `None`: a version minted before traces counted them names its contributors only in its
    stored frame."""
    return summed_refs(trace) if _counts_recorded(trace) else None
