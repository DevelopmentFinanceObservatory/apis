"""The sources a frame's rows are cited by.

A row's `provenance` cell names a source its version cites, except on a declared composite
(`dfo_data_tools.indexes.code_index.model.composites`): its rows name the composite, which the
graph has no node for, and its version cites the component tables. `cited_sources` gives the
refs the version cites those rows by, so a card and its version name the same sources.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import cast

from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX

from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    provenance_datasets,
)


def cited_sources(
    manifest: Mapping[str, object], *, provenance: str | None, stat_var: str | None
) -> tuple[str, ...]:
    """The refs the version of `manifest` cites the rows of `stat_var` under `provenance` by:
    none for rows naming no provenance, and `provenance` itself unless it is a composite.

    A composite's rows are cited by the table of the component serving `stat_var`
    (`trace.components`), or by every component's when the trace names none for it, as for a
    sum over the components' variables. A computed version's manifest has no trace, so its
    composite rows are cited by the declared component tables, those its citation lists when it
    lists any."""
    if provenance is None:
        return ()
    if provenance not in DECLARED_COMPOSITES:
        return (provenance,)
    trace = cast("Mapping[str, object]", manifest.get("trace") or {})
    components = [
        component
        for component in cast("Sequence[Mapping[str, object]]", trace.get("components") or ())
        if component.get("provenance") is not None
    ]
    if components:
        serving = [one for one in components if stat_var is not None and _serves(one, stat_var)]
        return tuple(dict.fromkeys(cast("str", one["provenance"]) for one in serving or components))
    declared = provenance_datasets(provenance)
    citation = cast("Mapping[str, object]", manifest.get("citation") or {})
    listed = {
        source["ref"]
        for source in cast("Sequence[Mapping[str, object]]", citation.get("sources") or ())
    }
    return tuple(table for table in declared if table in listed) or declared


def cited_rows(
    manifest: Mapping[str, object], cells: Iterable[tuple[str | None, str | None]]
) -> tuple[str | None, ...]:
    """The distinct refs `cited_sources` gives the rows whose `(provenance, stat_var)` are
    `cells`, in first-seen order, with `None` for rows naming no provenance."""
    return tuple(
        dict.fromkeys(
            ref
            for provenance, stat_var in cells
            for ref in cited_sources(manifest, provenance=provenance, stat_var=stat_var) or (None,)
        )
    )


def _serves(component: Mapping[str, object], stat_var: str) -> bool:
    bare = stat_var.removeprefix(STAT_VAR_REF_PREFIX)
    return any(
        served.removeprefix(STAT_VAR_REF_PREFIX) == bare
        for served in cast("Sequence[str]", component.get("stat_vars") or ())
    )
