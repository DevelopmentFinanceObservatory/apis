"""The facts a source card and its documentation page share, and the graph rules that derive them.

The catalogue job and `provenance_doc` use the same functions, so a card agrees with its page. An
entry is a Dataset or an orphan provenance. A Dataset's children are the admitted `Provenance` nodes
naming it anywhere in `isPartOf`. Every function expects arcs with `UNRESOLVED_NODE` removed
(`without_unresolved`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    CardFacts,
    Licence,
    SourceDocumentation,
)
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

DATASET_TYPE = "Dataset"
PROVENANCE_TYPE = "Provenance"

type Arcs = Mapping[str, tuple[str, ...]]
type ChildArcs = Mapping[str, Arcs]
CHILD_PROPERTIES: tuple[str, ...] = (
    "licenseType",
    "sourceReleaseFrequency",
    "earliestObservationDate",
    "latestObservationDate",
    "description",
    "url",
)
LICENCE_PROPERTIES: tuple[str, ...] = ("name",)
DOCUMENTATION_CHILD_PROPERTIES: tuple[str, ...] = (
    "lastDataRefreshDate",
    "nextDataRefreshDate",
    "licenseAttribution",
    "license",
    "sourceDataUrl",
    "partialObservationDate",
)
DOCUMENT_PROPERTIES: tuple[str, ...] = (
    "dataTransformationDescription",
    "dataTransformationChangelog",
    "sourceMethodologyDescription",
    "dataNotes",
)
"""MCF-escaped Markdown documents."""


def without_unresolved(
    arcs_by_dcid: Mapping[str, Mapping[str, tuple[str, ...]] | None],
) -> dict[str, dict[str, tuple[str, ...]] | None]:
    """So an `isPartOf` or `source` lookup never picks the unresolved sentinel."""
    return {
        dcid: (
            {
                prop: tuple(v for v in values if v != UNRESOLVED_NODE)
                for prop, values in arcs.items()
            }
            if arcs is not None
            else None
        )
        for dcid, arcs in arcs_by_dcid.items()
    }


def node_label(arcs: Arcs | None, dcid: str) -> str | None:
    return None if arcs is None else display_name(arcs.get("name", ()), dcid)


def first_dataset_parent[A: Arcs](
    parents: Sequence[str], parent_arcs: Mapping[str, A | None]
) -> tuple[str | None, A | None]:
    """A parent that is absent or another type does not count, so such a provenance is an orphan."""
    for parent in parents:
        arcs = parent_arcs.get(parent)
        if arcs is not None and DATASET_TYPE in arcs.get("typeOf", ()):
            return parent, arcs
    return None, None


def _first(values: tuple[str, ...]) -> str | None:
    return values[0] if values else None


def _sole(values: tuple[str, ...]) -> str | None:
    return values[0] if len(values) == 1 else None


def _leading_year(value: str) -> int | None:
    head = value[:4]
    return int(head) if len(head) == 4 and head.isdigit() else None


def _agree(child_values: Mapping[str, tuple[str, ...]]) -> str | None:
    """`None` unless every child has a value and all agree. Two values from one child conflict."""
    if not child_values:
        return None
    all_values: set[str] = set()
    for values in child_values.values():
        if not values:
            return None
        all_values.update(values)
    return next(iter(all_values)) if len(all_values) == 1 else None


def agreed_child_value(children: ChildArcs, prop: str) -> str | None:
    return _agree({child: arcs.get(prop, ()) for child, arcs in children.items()})


def _shared_values(children: ChildArcs, prop: str) -> tuple[str, ...]:
    stated = {tuple(dict.fromkeys(arcs.get(prop, ()))) for arcs in children.values()}
    return stated.pop() if len(stated) == 1 else ()


def licence_labels_of(licence_arcs: Mapping[str, Arcs | None]) -> dict[str, str]:
    return {dcid: node_label(arcs, dcid) or dcid for dcid, arcs in licence_arcs.items()}


def years_covered_of(children: ChildArcs) -> str | None:
    """`None` when either end has no readable year."""
    earliest = [
        year
        for arcs in children.values()
        for value in arcs.get("earliestObservationDate", ())
        if (year := _leading_year(value)) is not None
    ]
    latest = [
        year
        for arcs in children.values()
        for value in arcs.get("latestObservationDate", ())
        if (year := _leading_year(value)) is not None
    ]
    if not earliest or not latest:
        return None
    start, end = min(earliest), max(latest)
    return str(start) if start == end else f"{start}-{end}"


def source_url_of(dataset_arcs: Arcs | None, sole_child_arcs: Arcs | None) -> str | None:
    dataset_url = _first(dataset_arcs.get("url", ())) if dataset_arcs is not None else None
    if dataset_url is not None:
        return dataset_url
    return _first(sole_child_arcs.get("url", ())) if sole_child_arcs is not None else None


def card_facts_of(
    dataset_arcs: Arcs | None, children: ChildArcs, licence_labels: Mapping[str, str]
) -> CardFacts:
    sole_child = next(iter(children.values())) if len(children) == 1 else None
    licence = agreed_child_value(children, "licenseType")
    return CardFacts(
        description=_first(sole_child.get("description", ())) if sole_child is not None else None,
        license_type=licence_labels.get(licence, licence) if licence is not None else None,
        update_cadence=agreed_child_value(children, "sourceReleaseFrequency"),
        years_covered=years_covered_of(children),
        source_url=source_url_of(dataset_arcs, sole_child),
    )


def licence_of(arcs: Arcs | None, licence_labels: Mapping[str, str]) -> Licence:
    licence = _sole((arcs or {}).get("licenseType", ()))
    return Licence(
        type=licence,
        label=licence_labels.get(licence, licence) if licence is not None else None,
        url=_sole((arcs or {}).get("license", ())),
    )


def publisher_node_of(dataset_arcs: Arcs | None, node_arcs: Arcs) -> str | None:
    """The Dataset's first `isPartOf`, or for an orphan the node's first `source`."""
    if dataset_arcs is not None:
        return _first(dataset_arcs.get("isPartOf", ()))
    return _first(node_arcs.get("source", ()))


def source_documentation_of(children: ChildArcs, publisher: str | None) -> SourceDocumentation:
    """`children` must include `DOCUMENTATION_CHILD_PROPERTIES` and `DOCUMENT_PROPERTIES`."""
    last_dates = [v for arcs in children.values() for v in arcs.get("lastDataRefreshDate", ())]
    next_dates = [v for arcs in children.values() for v in arcs.get("nextDataRefreshDate", ())]
    citation = agreed_child_value(children, "licenseAttribution")
    return SourceDocumentation(
        provenances=tuple(children),
        publisher=publisher,
        source_data_url=agreed_child_value(children, "sourceDataUrl"),
        citation=citation,
        citations={
            child: stated
            for child, arcs in children.items()
            if citation is None and (stated := _sole(arcs.get("licenseAttribution", ())))
        },
        license_url=agreed_child_value(children, "license"),
        last_update=max(last_dates) if last_dates else None,
        next_expected_update=min(next_dates) if next_dates else None,
        # Of several marks the earliest counts. ISO 8601 strings order chronologically: `2025`
        # before `2025-06`.
        partial_periods={
            child: min(marks, key=lambda mark: (mark.split("/")[0], mark))
            for child, arcs in children.items()
            if (marks := arcs.get("partialObservationDate", ()))
        },
        documents={
            prop: values
            for prop in DOCUMENT_PROPERTIES
            if (values := _shared_values(children, prop))
        },
    )


__all__ = [
    "CHILD_PROPERTIES",
    "DATASET_TYPE",
    "DOCUMENTATION_CHILD_PROPERTIES",
    "DOCUMENT_PROPERTIES",
    "LICENCE_PROPERTIES",
    "PROVENANCE_TYPE",
    "Arcs",
    "ChildArcs",
    "agreed_child_value",
    "card_facts_of",
    "first_dataset_parent",
    "licence_labels_of",
    "licence_of",
    "node_label",
    "publisher_node_of",
    "source_documentation_of",
    "source_url_of",
    "without_unresolved",
    "years_covered_of",
]
