from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace


def provenance_refs_of(facets: Iterable[Mapping[str, object]]) -> list[str]:
    """A facet whose probe was empty selects none."""
    return [cast(str, facet["ref"]) for facet in facets if facet["axis"] == "provenance"]


def source_refs_of(trace: ManifestTrace | Mapping[str, object]) -> list[str]:
    """The provenances a version's numbers come from: a composite's components, else its dataset.

    The citation cites these, and they decide which rows are totals. `provenance_refs_of` gives what
    the rows include, which the render's source guards read.
    """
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


__all__ = ["provenance_refs_of", "source_refs_of"]


def trace_datasets(trace: Mapping[str, Any]) -> tuple[str, ...]:
    facets = cast("Sequence[Mapping[str, object]]", trace.get("facets") or ())
    return tuple(dict.fromkeys((*provenance_refs_of(facets), *source_refs_of(trace))))
