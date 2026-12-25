"""The figures of a version that the graph holds and their publisher does not.

`series_prices.known_wrong` lists them by series, place, and year. A build leaves out the rows of
those listed `refuse` (`without_refused`), and its version names their places and years in a
`coverage_below_scope` of the reason `FIGURES_KNOWN_WRONG`. Those listed `caution` stay in the rows,
and the version warns of them (`FIGURES_DIFFER`). A build with no other rows than refused ones is
refused (`FiguresKnownWrong`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterator, Mapping

from dfo_frame_grammar import TIME_PERIOD_COLUMN
from dfo_frame_grammar.frame import Frame

from dfo_analysis_engine.vocabulary.place_type import PLACE_ROLE
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.serving.builds.facts import FIGURES_KNOWN_WRONG, EntityFields
from dfo_apis.datasets.wire.codes.materialise import ExcludedByRegistry
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    WrongTreatment,
    known_wrong,
)

FIGURES_DIFFER = "figures_differ_from_source"
"""The warning of a version some of whose figures are not their publisher's."""

type WrongYears = Mapping[str, frozenset[int]]
"""The years of the wrong figures of each place."""


class FiguresKnownWrong(ExcludedByRegistry):
    """422 `excluded_by_registry`: the source's own figure is another one for every figure that a
    dataset asks for of `variables`, in the years `refused`. `fields` have the labels."""

    def __init__(
        self, *, variables: tuple[str, ...], refused: WrongYears, fields: EntityFields
    ) -> None:
        super().__init__(variables=variables, provenances=())
        series = ", ".join(f"{_label(fields, each)} ({each})" for each in variables)
        self.detail = (
            f"The data has figures of {series} for {_in_words(refused, fields)} that differ from "
            "the source's own. Every figure asked for is one of them, so none is served."
        )
        self.args = (self.detail,)


def _listed_rows(chunk: Frame, treatment: WrongTreatment) -> list[tuple[str, int] | None]:
    """The place and year of each row of `chunk` that is listed for `treatment`, `None` for another
    row. Empty where no series of the chunk is listed."""
    table, listed = chunk.table, known_wrong(treatment)
    names = {str(each) for each in table.column("stat_var").unique().to_pylist()}
    if PLACE_ROLE not in table.column_names or not set(map(bare_dcid, names)) & listed.keys():
        return []
    found: list[tuple[str, int] | None] = []
    columns = (table.column(name) for name in ("stat_var", PLACE_ROLE, TIME_PERIOD_COLUMN))
    for name, place, period in zip(*(each.to_pylist() for each in columns), strict=True):
        year = int(str(period)[:4])
        years = listed.get(bare_dcid(str(name)), {}).get(place, ())
        found.append((place, year) if year in years else None)
    return found


def wrong_years(
    frame_chunks: Callable[[], Iterator[Frame]], treatment: WrongTreatment
) -> dict[str, frozenset[int]]:
    """The places and years of the rows of a frame that are listed for `treatment`."""
    listed = {row for chunk in frame_chunks() for row in _listed_rows(chunk, treatment) if row}
    return {
        place: frozenset(year for _, year in rows)
        for place, rows in itertools.groupby(sorted(listed), key=lambda row: row[0])
    }


def without_refused(
    frame_chunks: Callable[[], Iterator[Frame]],
) -> Callable[[], Iterator[Frame]]:
    """A fresh pass over `frame_chunks` less the rows listed `refuse`, on each call. A chunk left
    with no row is skipped."""

    def kept() -> Iterator[Frame]:
        for chunk in frame_chunks():
            if any(rows := _listed_rows(chunk, "refuse")):
                right = [row is None for row in rows]
                chunk = Frame(columns=chunk.columns, table=chunk.table.filter(right))
            if chunk.table.num_rows:
                yield chunk

    return kept


def wrong_figures_cautions(
    *, refused: WrongYears, cautioned: WrongYears, fields: EntityFields
) -> list[dict[str, object]]:
    """The warnings of a version that leaves out the figures `refused` and serves those `cautioned`,
    each with its places by their labels in `fields`."""
    found: list[dict[str, object]] = []
    if refused:
        found.append(
            {
                "code": "coverage_below_scope",
                "severity": "warn",
                "detail": "Some figures are left out, because the source's own are different: "
                f"{_in_words(refused, fields)}.",
                "params": {
                    "reasons": [FIGURES_KNOWN_WRONG],
                    "places": _labelled(refused, fields)[:5],
                    "count": len(refused),
                },
            }
        )
    if cautioned:
        found.append(
            {
                "code": FIGURES_DIFFER,
                "severity": "warn",
                "detail": "Some figures differ from the source's own by more than 3%: "
                f"{_in_words(cautioned, fields)}.",
                "params": {
                    "places": _labelled(cautioned, fields)[:20],
                    "count": len(cautioned),
                },
            }
        )
    return found


def _label(fields: EntityFields, ref: str) -> str:
    return fields.get(ref, {}).get("label") or ref


def _labelled(years: WrongYears, fields: EntityFields) -> list[dict[str, str]]:
    return [{"id": place, "label": _label(fields, place)} for place in years]


def _in_words(places: WrongYears, fields: EntityFields) -> str:
    """Each of `places` with its years, three or more in a row as a span: "Albania (2008, 2021 to
    2023)"."""
    found = []
    for place, years in places.items():
        runs = itertools.groupby(enumerate(sorted(years)), key=lambda item: item[1] - item[0])
        words: list[str] = []
        for _, run in runs:
            every = [year for _, year in run]
            words += [f"{every[0]} to {every[-1]}"] if len(every) > 2 else map(str, every)
        found.append(f"{_label(fields, place)} ({', '.join(words)})")
    return ", ".join(found)


__all__ = [
    "FIGURES_DIFFER",
    "FiguresKnownWrong",
    "WrongYears",
    "without_refused",
    "wrong_figures_cautions",
    "wrong_years",
]
