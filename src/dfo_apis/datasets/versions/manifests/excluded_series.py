"""Whether a stored version has rows of a series the origin registry excludes.

The registry excludes a statistical variable under a provenance (`Registry.excluded_series`),
and a new build then reads no such row. A version stored before the exclusion still has them,
so `/api` (`head_freshness`) and `/v2` (`staleness`) stop serving one as the current answer of
its dataset. The pairs are read from the packaged registry, so they hold whichever catalogue
build is bound."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import cache
from typing import cast

from dfo_data_tools.indexes.origin_catalogue.tables.registry import load_registry

_DCID = "dcid:"


@cache
def registry_exclusions() -> Mapping[str, frozenset[str]]:
    """Each variable the packaged registry excludes, with the provenances it is excluded under."""
    return load_registry().excluded_series()


def serves_excluded_series(trace: object) -> bool:
    """Whether the version whose stored `trace` this is has rows of a variable the registry
    excludes under the provenance the version read it from.

    The trace names the variables with their row counts (`resolved_stat_vars`) and one
    provenance selection for all of them (`facets`), or one provenance for each component of a
    composite (`components`). A variable counted at no row is not served, so a group rebuilt
    without its excluded member is not judged again. An excluded variable in a trace with no
    provenance selection is judged excluded: one rebuild records the provenance, where serving
    could repeat a refused figure. A selection with a null provenance is a recorded one, and no
    exclusion names it. A trace that names no variable has nothing to compare."""
    if not isinstance(trace, Mapping):
        return False
    recorded = cast("Mapping[str, object]", trace)
    excluded = registry_exclusions()
    served = {
        ref
        for entry in _entries(recorded, "resolved_stat_vars")
        if (ref := _bare(entry.get("ref"))) is not None
        and ref in excluded
        and entry.get("observation_count") != 0
    }
    if not served:
        return False
    components = list(_entries(recorded, "components"))
    if components:
        return any(
            _bare(component.get("provenance")) in excluded[variable]
            for component in components
            for variable in map(_bare, cast("list[object]", component.get("stat_vars") or ()))
            if variable in served
        )
    selected = [
        _bare(facet.get("ref"))
        for facet in _entries(recorded, "facets")
        if facet.get("axis") == "provenance"
    ]
    return not selected or any(ref in excluded[variable] for variable in served for ref in selected)


def _entries(trace: Mapping[str, object], member: str) -> Iterator[Mapping[str, object]]:
    listed = trace.get(member)
    if isinstance(listed, list | tuple):
        yield from (entry for entry in listed if isinstance(entry, Mapping))


def _bare(ref: object) -> str | None:
    return ref.removeprefix(_DCID) if isinstance(ref, str) else None


__all__ = ["registry_exclusions", "serves_excluded_series"]
