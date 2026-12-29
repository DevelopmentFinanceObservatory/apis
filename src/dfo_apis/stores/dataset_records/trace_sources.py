"""The sources a version was read from, by the `trace` of its record."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace


def provenance_refs_of(facets: Iterable[Mapping[str, object]]) -> list[str]:
    """The provenance refs live or stored `trace.facets` entries select: the one a
    materialisation dispatched, and none for one whose facet probe was empty
    (`MaterialisationResult.probe_empty`), which selects no facet."""
    return [cast(str, facet["ref"]) for facet in facets if facet["axis"] == "provenance"]


def source_refs_of(trace: ManifestTrace | Mapping[str, object]) -> list[str]:
    """The provenance refs a version's numbers come from, in first-seen order: for a composite
    each component's (`trace.components`), whose tables its citation names, and otherwise the
    dataset its rows include (`provenance_refs_of`), a plain table's provenance or a declared
    dataset's id, which every row of its member provenances includes. A live `ManifestTrace` or
    a stored or wire trace mapping. The citation cites these, and the parties of their datasets
    decide which rows are totals; `provenance_refs_of` gives what the rows include, which the
    render's source guards read."""
    if isinstance(trace, ManifestTrace):
        components: Sequence[Mapping[str, object]] = trace.components
        facets: Iterable[Mapping[str, object]] = trace.facets
    else:
        components = cast("Sequence[Mapping[str, object]]", trace.get("components") or ())
        facets = cast("Iterable[Mapping[str, object]]", trace.get("facets", ()))
    if components:
        return list(
            dict.fromkeys(
                cast(str, component["provenance"])
                for component in components
                if component.get("provenance") is not None
            )
        )
    return provenance_refs_of(facets)


def can_be_from(source: str | None, stated: Iterable[str], *, index: CodeIndex | None) -> bool:
    """Whether rows that state the sources `stated` can be from `source`, each a bare dcid. The id
    of a declared composite stands for the table of each of its components. A declared dataset and
    the provenances it is made of are one source, since every row of them has the dataset's id;
    without an `index` each of those stands for itself. A `None` for `source` is any source, and
    rows that state none can be from any."""
    if source is None or not (read := _datasets(stated, index)):
        return True
    return not read.isdisjoint(_datasets([source], index))


def _datasets(refs: Iterable[str], index: CodeIndex | None) -> set[str]:
    tables = {
        table
        for ref in refs
        for table in (
            [recipe.dataset for recipe in DECLARED_COMPOSITES[ref].components]
            if ref in DECLARED_COMPOSITES
            else [ref]
        )
    }
    return tables if index is None else set(map(index.dataset_of, tables))


__all__ = ["can_be_from", "provenance_refs_of", "source_refs_of"]


def trace_datasets(trace: Mapping[str, Any]) -> tuple[str, ...]:
    """The datasets a version with `trace` reads rows from: the provenance refs its rows include
    (`provenance_refs_of`) and those of its components (`source_refs_of`),
    each once, in first-seen order."""
    facets = cast("Sequence[Mapping[str, object]]", trace.get("facets") or ())
    return tuple(dict.fromkeys((*provenance_refs_of(facets), *source_refs_of(trace))))
