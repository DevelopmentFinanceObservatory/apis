"""The figures of a derived version that rest on two measures of one dataset.

A spliced composite serves each year from one of its components
(`dfo_data_tools.indexes.code_index.model.composites.components_splice`), and the components can
measure unlike things, as net disbursements and grant equivalents are. Its years are one line, so a
growth, a difference, a mean or a sum over them can take years of both. The evaluation states the
rows each value counts (`dfo_analysis_engine.run.amounts`), and the declaration says which component
serves the year of each, so a value whose rows are of two measures is one that mixes them
(`measures_mixed`). A largest or smallest value counts the one row it is taken from, and
where several years share it, one of theirs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_analysis_engine.kernel.memberships import Amounts, CountedRows
from dfo_apis.datasets.analysis.builds.reader_words import Sides, measures_text
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    clipped_window,
    components_splice,
)
from dfo_data_tools.indexes.code_index.model.measure_basis import declared_basis
from dfo_data_tools.indexes.code_index.model.types import ComponentRecipe, CompositeDeclaration
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

MEASURES_MIXED = "measures_mixed"
MAX_SPANS = 20
"""The most spans of years a warning lists. Its `count` counts every one."""


@dataclass(frozen=True, order=True)
class Span:
    """The first and the last year a value counts. `change` says that it takes one of its rows from
    another, as a growth does."""

    first: int
    last: int
    change: bool


@dataclass(frozen=True)
class MeasuresMixed:
    """The `spans` of the values that count years of two measures of `composite`, each once, and
    none where what the values count is not known. `inputs` are the names of the inputs of the
    calculation that are made from it."""

    composite: CompositeDeclaration
    spans: tuple[Span, ...] = ()
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplicedRead:
    """The `measures` of the spliced `composite` that the window of a base, or the windows of the
    bases of a calculation, reach."""

    composite: CompositeDeclaration
    measures: tuple[object, ...]

    @property
    def mixes(self) -> bool:
        """Whether two of its measures can meet in one value."""
        return len(self.measures) > 1


def spliced_read(definition: Mapping[str, Any]) -> SplicedRead | None:
    """What the stored base `definition` reads of a spliced composite, in either identity version,
    `None` where it reads none. A window that names no years, as "all" and "latest" do, can reach
    every measure."""
    facet = (definition.get("facets") or {}).get("provenance")
    ref = facet.get("ref") if isinstance(facet, Mapping) else facet
    composite = DECLARED_COMPOSITES.get(ref) if isinstance(ref, str) else None
    if composite is None or not components_splice(composite):
        return None
    window = _window(definition)
    reached = [
        recipe
        for recipe in composite.components
        if clipped_window(window, recipe.periods) is not None
    ]
    return SplicedRead(composite, tuple(_measures(reached)))


def combined(reads: Iterable[SplicedRead]) -> tuple[SplicedRead, ...]:
    """`reads` with the measures of each composite together. Two bases that each read one measure
    of a composite read two between them."""
    found: dict[str, SplicedRead] = {}
    for read in reads:
        held = found.get(read.composite.provenance)
        measures = (*(held.measures if held else ()), *read.measures)
        found[read.composite.provenance] = replace(read, measures=tuple(dict.fromkeys(measures)))
    return tuple(found.values())


def _window(definition: Mapping[str, Any]) -> dict[str, object]:
    """The window of the stored base `definition` as `clipped_window` reads it. Identity version 2
    names its years `from` and `to`."""
    window = definition.get("requested_window") or definition.get("window") or {"kind": "all"}
    names = {"from": "start_year", "to": "end_year"}
    return {names.get(key, key): value for key, value in window.items()}


def _measures(recipes: Iterable[ComponentRecipe]) -> list[object]:
    """What `recipes` declare to measure, each once. One that declares nothing measures what its
    dataset is asked for."""
    return list(dict.fromkeys(map(_measure, recipes)))


def _measure(recipe: ComponentRecipe) -> object:
    return recipe.basis or recipe.measured_property


def measures_mixed(
    amounts: Amounts | None, *, frame: Frame, composites: Iterable[CompositeDeclaration]
) -> list[MeasuresMixed]:
    """The `composites` whose measures a value of `frame` mixes, given the `amounts` the values
    count, `None` where each row names its own."""
    if amounts is None:
        numbers = pa.array(np.arange(frame.num_rows))
        own = CountedRows(source=frame.table, rows=numbers, values=numbers, sides=numbers)
        amounts = Amounts(parts=(own,))
    if amounts.parts is None:
        return [MeasuresMixed(composite) for composite in composites]
    counted = [(composite, _spans(amounts, composite)) for composite in composites]
    return [MeasuresMixed(composite, tuple(spans)) for composite, spans in counted if spans]


type _Pair = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _Ends:
    """The first and last year, and the first and last measure by number, of the rows each value
    counts, and whether it takes any away. A value with no row of the composite has its first of
    each above its last."""

    first: np.ndarray
    last: np.ndarray
    measures: _Pair
    change: np.ndarray

    @classmethod
    def of(cls, values: int) -> _Ends:
        def none() -> _Pair:
            return np.full(values, np.iinfo(np.int64).max), np.full(values, -1)

        return cls(*none(), measures=none(), change=np.zeros(values, dtype=bool))

    def count(self, part: CountedRows, composite: CompositeDeclaration) -> None:
        if PROVENANCE_COLUMN not in part.source.column_names or not len(part.rows):
            return
        rows = part.rows.to_numpy(zero_copy_only=False)
        provenance = part.source.column(PROVENANCE_COLUMN)
        if composite.provenance not in map(str, provenance.unique().to_pylist()):
            return
        of_it = pc.is_in(
            provenance.cast(pa.string()), value_set=pa.array([composite.provenance], pa.string())
        ).to_numpy()
        held = of_it[rows]
        # The rows of the composite alone, numbered among themselves.
        own = np.flatnonzero(of_it)
        source = part.source.select([TIME_PERIOD_COLUMN]).take(own)
        rows = np.searchsorted(own, rows[held])
        values = part.values.to_numpy(zero_copy_only=False)[held]
        years, measures = _served_by(source, composite)
        served = measures[0][rows] >= 0
        rows, values = rows[served], values[served]
        if part.in_doubt:
            # A value counts one of its rows here, so two of them do not mix. What it mixes
            # with others is known where all of them are of one measure.
            alike = _Ends.of(len(self.first))
            alike._widen(
                values,
                years=(years[0][rows], years[1][rows]),
                measures=(measures[0][rows], measures[1][rows]),
            )
            of_one = alike.measures[0][values] == alike.measures[1][values]
            known = of_one | (measures[0][rows] < measures[1][rows])
            rows, values = rows[known], values[known]
        self._widen(
            values,
            years=(years[0][rows], years[1][rows]),
            measures=(measures[0][rows], measures[1][rows]),
        )
        # A row of a span is a growth, which takes its first year from its last.
        np.logical_or.at(self.change, values, part.taken | (years[0][rows] < years[1][rows]))

    def divide(self, sums: _Ends, *, by: np.ndarray, values: np.ndarray) -> None:
        """Count with each of `values` what the sum it is divided by does, numbered `by` in `sums`."""
        self._widen(
            values,
            years=(sums.first[by], sums.last[by]),
            measures=(sums.measures[0][by], sums.measures[1][by]),
        )
        np.logical_or.at(self.change, values, sums.change[by])

    def _widen(
        self,
        values: np.ndarray,
        *,
        years: _Pair,
        measures: _Pair,
    ) -> None:
        for held, met in (((self.first, self.last), years), (self.measures, measures)):
            np.minimum.at(held[0], values, met[0])
            np.maximum.at(held[1], values, met[1])


def _spans(amounts: Amounts, composite: CompositeDeclaration) -> list[Span]:
    """The years of each value whose rows of `composite` are of two of its measures. A value
    counts the rows of the sum it is divided by too."""
    ends = _ends(
        amounts.parts or (), composite, least=_values(*(d.values for d in amounts.divisors))
    )
    for divisors in amounts.divisors:
        by = divisors.sums.to_numpy(zero_copy_only=False)
        sums = _ends(divisors.parts, composite, least=_values(divisors.sums))
        ends.divide(sums, by=by, values=divisors.values.to_numpy(zero_copy_only=False))
    mixed = ends.measures[0] < ends.measures[1]
    columns = (ends.first[mixed], ends.last[mixed], ends.change[mixed])
    return sorted({Span(*cells) for cells in zip(*(c.tolist() for c in columns), strict=True)})


def _ends(parts: Sequence[CountedRows], composite: CompositeDeclaration, *, least: int) -> _Ends:
    """The ends of what `parts` count, for `least` values or more."""
    ends = _Ends.of(max(least, _values(*(part.values for part in parts))))
    for part in parts:
        ends.count(part, composite)
    return ends


def _values(*numbers: pa.Array) -> int:
    """How many values `numbers` number, by the largest."""
    return max((pc.max(each).as_py() + 1 for each in numbers if len(each)), default=0)


def _served_by(source: pa.Table, composite: CompositeDeclaration) -> tuple[_Pair, _Pair]:
    """The first and the last year of the period of each row of `source`, rows of `composite`, and
    the number of the measure that each is of, -1 for a year it has none in. Only a growth has a
    period of several years that a row names, and it reads the two."""
    periods = source.column(TIME_PERIOD_COLUMN).cast(pa.string()).combine_chunks()
    periods = periods.dictionary_encode()
    codes = periods.indices.to_numpy(zero_copy_only=False)
    named = [
        [int(end[:4]) for end in str(period).split("/")]
        for period in periods.dictionary.to_pylist()
    ]

    def at(end: int) -> _Pair:
        years = np.array([ends[end] for ends in named], dtype=np.int64)
        serving = np.array([_serving(composite, year) for year in years.tolist()], dtype=np.int64)
        return years[codes], serving[codes]

    (first, opening), (last, closing) = at(0), at(-1)
    return (first, last), (opening, closing)


def _serving(composite: CompositeDeclaration, year: int) -> int:
    return next(
        (
            _measures(composite.components).index(_measure(recipe))
            for recipe in composite.components
            if recipe.periods is None or recipe.periods.holds(year)
        ),
        -1,
    )


def measure_warnings(mixed: Iterable[MeasuresMixed], *, sides: Sides) -> list[dict[str, object]]:
    """A `measures_mixed` warning for each composite of `mixed`: what its components measure and in
    which years, and the years of the figures that mix them. `sides` words the inputs."""
    return [_warning(each, sides=sides) for each in mixed]


def _warning(mixed: MeasuresMixed, *, sides: Sides) -> dict[str, object]:
    params: dict[str, Any] = {
        "measures": [
            {
                "label": _words(recipe),
                **{
                    name: year
                    for name, year in (
                        ("from", recipe.periods and recipe.periods.first),
                        ("to", recipe.periods and recipe.periods.last),
                    )
                    if year is not None
                },
            }
            for recipe in mixed.composite.components
        ]
    }
    if spans := list(dict.fromkeys((span.first, span.last) for span in mixed.spans)):
        params["spans"] = [{"from": first, "to": last} for first, last in spans[:MAX_SPANS]]
        params["count"] = len(spans)
    data, _ = sides.all_of(mixed.inputs)
    changes = bool(mixed.spans) and all(span.change for span in mixed.spans)
    return {
        "code": MEASURES_MIXED,
        "severity": "warn",
        "detail": measures_text(params, data=data, changes=changes),
        "params": params,
    }


def _words(recipe: ComponentRecipe) -> str:
    """What the component `recipe` measures, as its declared basis names it."""
    basis = None if recipe.basis is None else declared_basis(*recipe.basis)
    return recipe.role if basis is None else basis.words


__all__ = [
    "MEASURES_MIXED",
    "MeasuresMixed",
    "Span",
    "SplicedRead",
    "combined",
    "measure_warnings",
    "measures_mixed",
    "spliced_read",
]
