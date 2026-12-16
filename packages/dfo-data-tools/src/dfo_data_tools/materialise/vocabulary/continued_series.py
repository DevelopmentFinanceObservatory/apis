"""Track when an estimated method continues earlier rows.

A dataset version records the estimated method in `trace.continuations`
(`facets.FacetSelection.continued_by`) and the selected facet in `trace.facets`.
`continued_series_of_trace` reads both as `ContinuedSeries`. A computed version
stores the entries for its input versions (`ContinuedSeries.as_entry`,
`dfo_apis.datasets.wire.records.lineage_continuations`). `continued_series_of_entries` reads them back.

`continuation_leads` applies the matching rule shared by Presentation's
`dfo_data_tools.assembler.core.frame_view.series_keys` and the statistics fold (`statistics.SeriesStatisticsSink`).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

__all__ = [
    "ContinuedSeries",
    "continuation_leads",
    "continued_series_of_entries",
    "continued_series_of_trace",
]

_METHOD_AXIS = "measurementMethod"
_PROVENANCE_AXIS = "provenance"


@dataclass(frozen=True)
class ContinuedSeries:
    """Describe rows under `method` that continue rows under `continues` for `provenance`.

    `provenance=None` applies regardless of source. `continues=None` represents a null
    `measurementMethod`.
    """

    method: str
    continues: str | None
    provenance: str | None

    def as_entry(self) -> dict[str, object]:
        """The form stored in a computed version's `continuations`."""
        return {
            "axis": _METHOD_AXIS,
            "method": self.method,
            "continues": self.continues,
            "provenance": self.provenance,
        }

    def admits(self, *, method: object, provenance: object) -> bool:
        """Whether a row under `method` from `provenance` is one of the continuing rows."""
        return method == self.method and self.provenance in (None, provenance)


def continued_series_of_trace(trace: Mapping[str, object]) -> tuple[ContinuedSeries, ...]:
    """The continuations a dataset version's trace records, each scoped to the
    `measurementMethod` and `provenance` selections its `facets` name. An entry naming no
    method string is skipped."""
    selected: dict[object, object] = {}
    for facet in _mappings(trace.get("facets")):
        selected.setdefault(facet.get("axis"), facet.get("ref"))
    continues, provenance = selected.get(_METHOD_AXIS), selected.get(_PROVENANCE_AXIS)
    return tuple(
        dict.fromkeys(
            ContinuedSeries(
                method=method,
                continues=continues if isinstance(continues, str) else None,
                provenance=provenance if isinstance(provenance, str) else None,
            )
            for entry in _mappings(trace.get("continuations"))
            if isinstance(method := entry.get("method"), str) and method
        )
    )


def continued_series_of_entries(entries: object) -> tuple[ContinuedSeries, ...]:
    """The `ContinuedSeries` from a computed version's stored `continuations`. An entry not in
    the `as_entry` shape is skipped, so no stored value fails a read."""
    return tuple(
        dict.fromkeys(
            ContinuedSeries(method=method, continues=continues, provenance=provenance)
            for entry in _mappings(entries)
            if isinstance(method := entry.get("method"), str)
            and method
            and isinstance(continues := entry.get("continues"), str | None)
            and isinstance(provenance := entry.get("provenance"), str | None)
        )
    )


def continuation_leads(
    continued: Sequence[ContinuedSeries],
    *,
    identities: Sequence[Hashable],
    methods: Sequence[object],
    provenances: Sequence[object] | None,
) -> list[int | None]:
    """For each row, return the index of the row it continues, or `None` when it has no match.

    `identities` gives each row's grouping key without its method. A row admitted by a
    continuation entry matches the first row with the same key and the entry's `continues`
    method that no continuation entry admits. Without a match, the row counts as a separate
    group. `provenances=None` leaves the match unrestricted by source.
    """
    admitting = [
        [
            series
            for series in continued
            if series.admits(
                method=method,
                provenance=series.provenance if provenances is None else provenances[position],
            )
        ]
        for position, method in enumerate(methods)
    ]
    first: dict[tuple[Hashable, object], int] = {}
    for position, (identity, method) in enumerate(zip(identities, methods, strict=True)):
        if not admitting[position]:
            first.setdefault((identity, method), position)
    return [
        next(
            (
                lead
                for series in admitting[position]
                if (lead := first.get((identity, series.continues))) is not None
            ),
            None,
        )
        for position, identity in enumerate(identities)
    ]


def _mappings(value: object) -> Iterable[Mapping[str, object]]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return ()
    return (cast("Mapping[str, object]", item) for item in value if isinstance(item, Mapping))
