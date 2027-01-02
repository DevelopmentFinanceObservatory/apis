"""The sources a frame's rows are cited by. A composite's rows name the composite, but its version
cites the component tables.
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
    """The refs the version cites these rows by."""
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
