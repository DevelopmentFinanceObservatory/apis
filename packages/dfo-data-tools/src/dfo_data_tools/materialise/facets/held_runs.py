"""The runs of partial and projected years, which reads exclude unless a window's `include` names
them.

They derive from facet metadata alone, so Search and minting report the same runs whatever the read
window. Every candidate of an observation group is checked, as the read skips excluded projections.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Sequence
from functools import partial
from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import dataset_of
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, Undocumented
from dfo_data_tools.indexes.source_facts.held_back import HeldKind, HeldRun, cut_catalogue
from dfo_data_tools.indexes.source_facts.member_folds import is_projection, partial_mark
from dfo_data_tools.indexes.source_facts.partial_period import start_of
from dfo_data_tools.materialise.facets.candidates import (
    read_as_datasets,
)
from dfo_data_tools.materialise.facets.facets import (
    at_cadence,
    cadences_by_member,
    continues_series,
)

__all__ = [
    "DatedFacet",
    "HeldRun",
    "merged_runs",
    "partial_runs",
    "projected_runs",
    "read_runs",
]


class DatedFacet(Protocol):
    @property
    def provenance_id(self) -> str | None: ...

    @property
    def measurement_method(self) -> str | None: ...

    @property
    def latest_date(self) -> str | None: ...


def _year_of(date: str | None) -> int | None:
    try:
        return int(str(date)[:4])
    except (ValueError, TypeError):
        return None


def _source(facet: DatedFacet) -> str | None:
    return facet.provenance_id if facet.provenance_id is None else dataset_of(facet.provenance_id)


def _is_actual(facet: DatedFacet) -> bool:
    return not is_projection(facet.provenance_id, facet.measurement_method)


def _partial_start(catalogue: Catalogue, source: str) -> int | None:
    """`None` when the mark is absent, undocumented or unreadable."""
    try:
        mark = partial_mark(catalogue, source)
    except Undocumented:
        return None
    if mark is None:
        return None
    try:
        return int(start_of(mark)[:4])
    except ValueError:
        return None


def partial_runs(served: Iterable[DatedFacet], *, catalogue: Catalogue) -> Iterator[HeldRun]:
    newest: dict[str, int] = {}
    for f in served:
        year, source = _year_of(f.latest_date), _source(f)
        if source is not None and year is not None and _is_actual(f):
            newest[source] = max(year, newest.get(source, year))
    for source, end in sorted(newest.items()):
        start = _partial_start(catalogue, source)
        if start is not None and start <= end:
            yield HeldRun(kind="partial", source=source, start_year=start, end_year=end)


def projected_runs(series: Iterable[tuple[Sequence[Facet], Sequence[Facet]]]) -> Iterator[HeldRun]:
    """One projected run per source from the served facets and candidates of each observation group,
    by the rule the mint continues a group by.
    """
    start: dict[str, int] = {}
    end: dict[str, int] = {}

    def held(source: str, first: int, last: int) -> None:
        start[source] = min(first, start.get(source, first))
        end[source] = max(last, end.get(source, last))

    for served, candidates in series:
        actual = [f for f in served if _is_actual(f)]
        if not actual:
            for f in served:
                first, last = _year_of(f.earliest_date), _year_of(f.latest_date)
                source = _source(f)
                if source is not None and first is not None and last is not None:
                    held(source, first, last)
            continue
        lead = actual[0]
        ends = [year for f in actual if (year := _year_of(f.earliest_series_end)) is not None]
        if not ends:
            continue
        actual_end = min(ends)
        (cadence_of,) = cadences_by_member([candidates])
        serves = partial(
            at_cadence, cadence=cadence_of.get(lead.facet_id or ""), cadence_of=cadence_of
        )
        units = {f.unit for f in actual}
        for c in candidates:
            source = _source(c)
            if source is None or _is_actual(c):
                continue
            last = _year_of(c.latest_date)
            if last is not None and continues_series(
                c, provenance=_source(lead), units=units, after=actual_end, serves=serves
            ):
                first = max(actual_end + 1, _year_of(c.earliest_date) or actual_end + 1)
                held(source, first, last)
    for source in sorted(end):
        if start[source] <= end[source]:
            yield HeldRun(
                kind="projected", source=source, start_year=start[source], end_year=end[source]
            )


def merged_runs(runs: Iterable[HeldRun]) -> tuple[HeldRun, ...]:
    by_key: dict[tuple[HeldKind, str], HeldRun] = {}
    for run in runs:
        known = by_key.get((run.kind, run.source))
        by_key[(run.kind, run.source)] = (
            run
            if known is None
            else HeldRun(
                kind=run.kind,
                source=run.source,
                start_year=min(run.start_year, known.start_year),
                end_year=max(run.end_year, known.end_year),
            )
        )
    return tuple(by_key[key] for key in sorted(by_key, key=lambda k: (k[0] != "partial", k[1])))


def read_runs(members: Iterable[tuple[Sequence[Facet], Collection[str]]]) -> tuple[HeldRun, ...]:
    """Partial and projected year runs of `members`, each its candidates and dispatched facet ids.

    Raises:
        CatalogueNotBound: no origin catalogue is bound, so partial marks cannot be read.
    """
    catalogue = cut_catalogue()
    series: list[tuple[list[Facet], list[Facet]]] = []
    for candidates, dispatched in members:
        read = read_as_datasets(candidates)
        series.append(([c for c in read if c.facet_id in dispatched], read))
    return merged_runs(
        [
            *partial_runs((f for served, _ in series for f in served), catalogue=catalogue),
            *projected_runs(series),
        ]
    )
