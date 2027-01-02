"""Estimated methods that continue earlier rows.

`continuation_leads` is the one matching rule Presentation and the statistics fold share.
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
    """`provenance=None` applies to any source. `continues=None` is a null `measurementMethod`."""

    method: str
    continues: str | None
    provenance: str | None

    def as_entry(self) -> dict[str, object]:
        return {
            "axis": _METHOD_AXIS,
            "method": self.method,
            "continues": self.continues,
            "provenance": self.provenance,
        }

    def admits(self, *, method: object, provenance: object) -> bool:
        return method == self.method and self.provenance in (None, provenance)


def continued_series_of_trace(trace: Mapping[str, object]) -> tuple[ContinuedSeries, ...]:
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
    """A malformed entry is skipped, so no stored value fails a read."""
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
    """For each row, the index of the row it continues, or `None`.

    `identities` are the grouping keys without method. A continuing row matches the first row of its
    key under `continues` that is not itself continuing. `provenances=None` matches any source.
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
