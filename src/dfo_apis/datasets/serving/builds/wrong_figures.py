"""The figures of a version that the graph holds and their publisher does not.

`series_prices.known_wrong` lists them by series, place, and year. A build leaves out the rows of
those listed `refuse` (`without_refused`), and its version names their places and years in a
`coverage_below_scope` of the reason `FIGURES_KNOWN_WRONG`. Those listed `caution` stay in the rows,
and the version warns of them (`FIGURES_DIFFER`). A build with no other rows than refused ones is
refused (`FiguresKnownWrong`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any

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
            f"The data has figures of {series} for {_in_words(_labelled(refused, fields))} that differ from "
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
    frame_chunks: Callable[[], Iterator[Frame]],
    treatment: WrongTreatment,
    *,
    variables: Iterable[str],
) -> dict[str, frozenset[int]]:
    """The places and years of the rows of a frame that are listed for `treatment`. The frame is read
    only where one of the `variables` it is of is listed."""
    if known_wrong(treatment).keys().isdisjoint(map(bare_dcid, variables)):
        return {}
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
    of = {"refuse": refused, "caution": cautioned}
    return [
        _caution(_labelled(years, fields), treatment) for treatment, years in of.items() if years
    ]


def of_years(caution: Mapping[str, Any], years: Collection[int]) -> Mapping[str, Any] | None:
    """`caution` of the wrong figures among those of `years`, `None` where none is. Any other
    caution, one that an input passed on, and one that does not state the years of every place stay
    as they are."""
    params = caution.get("params") or {}
    refused = params.get("reasons") == [FIGURES_KNOWN_WRONG]
    places = params.get("places", ())
    if (
        not (refused or caution["code"] == FIGURES_DIFFER)
        or "inputs" in caution
        or len(places) != params["count"]
        or any("years" not in place for place in places)
    ):
        return caution
    kept = [
        {**place, "years": found}
        for place in places
        if (found := [year for year in place["years"] if year in years])
    ]
    if kept == list(places):
        return caution
    return _caution(kept, "refuse" if refused else "caution") if kept else None


def _caution(places: Sequence[Mapping[str, Any]], treatment: str) -> dict[str, object]:
    """The warning of the figures of `places`, each with its `years`, that are listed for
    `treatment`."""
    words, count = _in_words(places), len(places)
    if treatment == "refuse":
        return {
            "code": "coverage_below_scope",
            "severity": "warn",
            "detail": "Some figures are left out, because the source's own are different: "
            f"{words}.",
            "params": {
                "reasons": [FIGURES_KNOWN_WRONG],
                "places": list(places[:5]),
                "count": count,
            },
        }
    return {
        "code": FIGURES_DIFFER,
        "severity": "warn",
        "detail": f"Some figures differ from the source's own by more than 3%: {words}.",
        "params": {"places": list(places[:20]), "count": count},
    }


def _label(fields: EntityFields, ref: str) -> str:
    return fields.get(ref, {}).get("label") or ref


def _labelled(places: WrongYears, fields: EntityFields) -> list[dict[str, Any]]:
    return [
        {"id": place, "label": _label(fields, place), "years": sorted(years)}
        for place, years in places.items()
    ]


def _in_words(places: Sequence[Mapping[str, Any]]) -> str:
    """Each of `places` with its years, three or more in a row as a span: "Albania (2008, 2021 to
    2023)"."""
    found = []
    for place in places:
        runs = itertools.groupby(enumerate(place["years"]), key=lambda item: item[1] - item[0])
        words: list[str] = []
        for _, run in runs:
            every = [year for _, year in run]
            words += [f"{every[0]} to {every[-1]}"] if len(every) > 2 else map(str, every)
        found.append(f"{place['label']} ({', '.join(words)})")
    return ", ".join(found)


__all__ = [
    "FIGURES_DIFFER",
    "FiguresKnownWrong",
    "WrongYears",
    "of_years",
    "without_refused",
    "wrong_figures_cautions",
    "wrong_years",
]
