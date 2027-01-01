from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dfo_apis.datasets.versions.manifests.description_record import summed_refs


def counts_recorded(trace: Mapping[str, Any]) -> bool:
    """Whether every `StatVar` `trace` resolved records its observation count."""
    entries = trace.get("resolved_stat_vars") or ()
    return all(isinstance(entry.get("observation_count"), int) for entry in entries)


def recorded_contributors(trace: Mapping[str, Any]) -> list[str] | None:
    """The `StatVar`s with data in a version, `None` for one minted before traces counted
    observations.
    """
    return summed_refs(trace) if counts_recorded(trace) else None
