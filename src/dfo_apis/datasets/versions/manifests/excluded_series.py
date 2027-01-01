"""Whether a stored version has rows of a series the origin registry excludes.

The pairs come from the packaged registry, so they apply whichever catalogue build is bound.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

from dfo_data_tools.indexes.origin_catalogue.tables.registry import base_series_exclusions

_DCID = "dcid:"


def serves_excluded_series(trace: object) -> bool:
    """Whether the version with this stored `trace` has rows of an excluded variable.

    A variable counted at no row is not served. An excluded variable in a trace with no provenance
    selection counts as excluded, because serving could repeat a refused figure. A null provenance
    is a recorded selection, and no exclusion names it.
    """
    return bool(excluded_pairs(trace))


def excluded_pairs(trace: object) -> frozenset[tuple[str, str | None]]:
    if not isinstance(trace, Mapping):
        return frozenset()
    recorded = cast("Mapping[str, object]", trace)
    excluded = base_series_exclusions()
    served = {
        ref
        for entry in _entries(recorded, "resolved_stat_vars")
        if (ref := _bare(entry.get("ref"))) is not None
        and ref in excluded
        and entry.get("observation_count") != 0
    }
    if not served:
        return frozenset()
    components = list(_entries(recorded, "components"))
    if components:
        return frozenset(
            (variable, provenance)
            for component in components
            for variable in map(_bare, cast("list[object]", component.get("stat_vars") or ()))
            if variable in served
            and (provenance := _bare(component.get("provenance"))) in excluded[variable]
        )
    selected = [
        _bare(facet.get("ref"))
        for facet in _entries(recorded, "facets")
        if facet.get("axis") == "provenance"
    ]
    if not selected:
        return frozenset((variable, None) for variable in served)
    return frozenset(
        (variable, ref) for variable in served for ref in selected if ref in excluded[variable]
    )


def _entries(trace: Mapping[str, object], member: str) -> Iterator[Mapping[str, object]]:
    listed = trace.get(member)
    if isinstance(listed, list | tuple):
        yield from (entry for entry in listed if isinstance(entry, Mapping))


def _bare(ref: object) -> str | None:
    return ref.removeprefix(_DCID) if isinstance(ref, str) else None


__all__ = ["excluded_pairs", "serves_excluded_series"]
