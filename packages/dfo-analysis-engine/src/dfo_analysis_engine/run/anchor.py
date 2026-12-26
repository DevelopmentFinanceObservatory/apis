"""Find the reference period for every rolling op-spec in a recipe.

`latest_period` reads every root frame of each population's dataset. It uses
`filter` to apply the population's bindings as `category_match` predicates and
its levels as `place_level` predicates. It then groups the filtered rows on all
columns except `time_period`, `value`, `status` and `reporting_organisation`
(`rolling.NON_SERIES_COLUMNS`), as the assembler does. Each group records the
periods with a row. If two members report the same coordinates in different
years, those years count towards one group.

`dfo_frame_grammar.latest_anchor` picks the newest period present in at least
half of the groups in every population. It also lists the groups that lack that
period.

A pairing population (`op_spec.PairingPopulation`) counts one group per key that
appears on both sides. On each side, the period must reach at least half of the groups for that key
within each flat population and root frame, or within each nested pairing
considered as one unit. For a nested
pairing, read an outer key that is also an inner key under its left name on the
inner left and its paired name on the inner right. Read any other outer key on
each inner side that contains it, matching values when both sides do.
`latest_anchor` counts the resulting key groups as one population alongside the
flat populations. `left_out` lists each key missing the period on either side,
using the pairing's left key columns as coordinates.

Each distinct flat population filters and groups each root frame once. Each
pairing runs once per set of columns used to read it. More than
`MAX_DISTINCT_POPULATIONS` distinct flat or paired populations cause a refusal
before any frame is read.

Every population must match at least one root frame by dataset `spec_id`, and
every root frame must match a population. Refusals use `rolling_anchor_unresolved`
with the failed check in `fix["detail"]`. Where no key of a pairing has a period on
both sides, `fix["latest_periods"]` has the latest period of each side, and
`fix["latest_shared_period"]` the latest that both have, for unlike keys. Periods
other than calendar years use `rolling_grain_unsupported`.

A caller can state how a reader asked for the latest period (`Asked`). Where the reader names the
places or parties, the period is the newest one every one of them has, a pair on both sides. Where
one side alone of a pairing counts from the latest period, the pairs count and not that side alone.
Each holds only where a period meets it, no more than `MAX_YEARS_BACK` years older than the one the
recipe's rule alone gives, so neither refuses a recipe that has a latest period without it, and
`left_out` then names who lacks the period. Where the rule alone gives no period, or one more than
`MAX_YEARS_BACK` years older than the newest any of the named has, the period is the newest shared
by all the named who have one within those years (`_of_those_near`). Where a year without a row counts as zero
(`missing_years.ZeroYears`) and another series of the same root has a row in it, a named place or
party has that year. `ResolvedPeriods.newer` has the newest year any of the named has, where the
period is older.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple, cast

import pyarrow as pa
from dfo_frame_grammar import (
    ANCHOR_RULE,
    ANCHOR_SHARE,
    Anchor,
    RollingAnchorUnresolved,
    RollingGrainUnsupported,
    latest_anchor,
)
from dfo_frame_grammar.grammar import (
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    ComposedUnit,
    UnitCell,
    UnitRequest,
)
from dfo_spec_kit.identity import canonicalize

from dfo_analysis_engine.kernel.columnar import group_rows
from dfo_analysis_engine.kernel.common import Units
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal
from dfo_analysis_engine.run.calls import Input
from dfo_analysis_engine.run.missing_years import ZeroYears
from dfo_analysis_engine.spec.op_spec import (
    CategoryMatchPredicate,
    PairingPopulation,
    PlaceLevelPredicate,
    Population,
    RootPopulation,
)
from dfo_analysis_engine.spec.rolling import NON_SERIES_COLUMNS, UNBOUND_COLUMNS
from dfo_analysis_engine.verbs.filter import (
    FilterPlaceLevelUnknownError,
    FilterPredicateTypeMismatchError,
    FilterPredicateValueTypeMismatchError,
    FilterUnitConversionUnsupportedError,
    FilterUnknownColumnError,
    run_filter,
)
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES
from dfo_analysis_engine.vocabulary.time_grain import is_interval, time_grain

__all__ = [
    "MAX_DISTINCT_POPULATIONS",
    "MAX_NAMED",
    "MAX_YEARS_BACK",
    "NAMED_RULE",
    "Asked",
    "LeftOutSeries",
    "Newer",
    "ResolvedPeriods",
    "SharedYear",
    "latest_period",
    "named_columns_under",
    "shared_year",
]

NAMED_RULE = "named1"
"""The rule of a latest period that every named place or party has, or every one with a recent
figure."""

MAX_NAMED = 16
"""The most members of a list that a reader names, as many as one part of a question may. A longer
list is a group written out."""

MAX_YEARS_BACK = 5
"""How many years older than the latest period of the recipe's rule the one all the named have, or
the pairs, may be. Past that the rule's own stands."""

# How many periods a `rolling_grain_unsupported` refusal names.
_NAMED_PERIODS = 3

# The `fix["detail"]` of a refusal where no period is held by half of every population.
_NO_QUALIFYING_PERIOD = "no_qualifying_period"

# The most distinct populations, flat and pairing, one recipe's latest period
# is taken over. Each is one reading of the root frames of its dataset.
MAX_DISTINCT_POPULATIONS = 64


@dataclass(frozen=True, kw_only=True)
class LeftOutSeries:
    """An observation group counted towards the latest period that has no value at it:
    `root` indexes the populations. `coordinates` gives the group key by column, and `datasets`
    the `spec_id` of each dataset the population is over."""

    root: int
    coordinates: Mapping[str, str]
    datasets: frozenset[str] = frozenset()


@dataclass(frozen=True, kw_only=True)
class Newer:
    """The newest `period` any of the named places or parties has, no more than `MAX_YEARS_BACK` years
    newer than the one of the recipe's rule, where the latest period is older, and those `without` it,
    each its members in the order of their columns. Where no pair of the named has the period of the
    rule, and none a newer one, it is that period."""

    period: str
    without: tuple[tuple[str, ...], ...]


@dataclass(frozen=True, kw_only=True)
class ResolvedPeriods:
    """The latest period a recipe's rolling op-specs count from, the rule that
    chose it (`dfo_frame_grammar.ANCHOR_RULE` or `NAMED_RULE`), the groups it leaves out, and
    the `newer` period that only some of the named have."""

    period: str
    rule: str
    left_out: tuple[LeftOutSeries, ...]
    newer: Newer | None = None

    def as_json(self) -> dict[str, Any]:
        """`{period, rule, left_out}`, the recipe's `anchor` member."""
        return {
            "period": self.period,
            "rule": self.rule,
            "left_out": [
                {"root": series.root, "coordinates": dict(series.coordinates)}
                for series in self.left_out
            ],
        }


@dataclass(frozen=True, kw_only=True)
class Asked:
    """How a reader asked for the latest period. `named` has, by the `spec_id` of a dataset, the
    axes (`place_type.IDENTITY_KEY_AXES`) on which it lists the places or parties the reader names.
    A filter to such a list names them too. `pairs` are the populations to count first, `None` for
    the recipe's own. `zero_years` gives the years without a row that count as zero in the frame of
    a root, by its node of a computed tree. `period` is the latest period a rebuild repeats, whose
    tree has no relative one."""

    named: Mapping[str, frozenset[str]] = field(default_factory=dict)
    pairs: Sequence[Population] | None = None
    zero_years: Callable[[Mapping[str, Any]], ZeroYears | None] | None = None
    period: str | None = None


@dataclass(frozen=True, kw_only=True)
class _Root:
    """One root frame the latest period is taken over, by its dataset's `spec_id`."""

    spec_id: str
    frame: Input


def latest_period(
    populations: Sequence[Population],
    roots: Sequence[tuple[str, Input]],
    *,
    asked: Asked | None = None,
) -> ResolvedPeriods:
    """The latest period of `roots` over `populations`, as `asked`. See the module docstring.

    Args:
        populations: The canonical populations every rolling op-spec includes.
        roots: Each distinct root frame the rolling periods are taken over, by
            its dataset's `spec_id`.
        asked: How the reader asked for the period, `None` for the recipe's rule alone. Its
            `pairs` may read a root that `populations` does not.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved` or `rolling_grain_unsupported`.
    """
    if asked is None:
        return _over(populations, roots)[0]
    own = {population.spec_id for population in _flat(populations)}
    alone, rule_alone = _over(populations, [root for root in roots if root[0] in own], asked=asked)
    if asked.pairs is None:
        return alone
    try:
        paired, _ = _over(asked.pairs, roots, asked=asked, newest=rule_alone)
    except AnalysisRefused as refused:
        if refused.refusal.code != "rolling_anchor_unresolved":
            raise
        return alone
    if paired.period == alone.period or _too_old(paired.period, rule_alone):
        return alone
    return paired


def _too_old(period: str, newest: str) -> bool:
    return int(newest) - int(period) > MAX_YEARS_BACK


def _of_those_near(
    members: Mapping[tuple[str, ...], set[str]],
    counted: Sequence[_Counted],
    rule_alone: str | None,
) -> tuple[Anchor[tuple[int, int]], Newer | None] | None:
    """The newest period shared by all the named, `members` with their periods, that have one no
    more than `MAX_YEARS_BACK` years older than the newest any of them has, and that newest one
    where some of those lack it. `None` where they share none, or `rule_alone`, the period of the
    recipe's rule, is itself no older than that."""
    newest = max((year for years in members.values() for year in years), default=None)
    if newest is None or (rule_alone is not None and not _too_old(rule_alone, newest)):
        return None
    near = {
        key: {year for year in years if not _too_old(year, newest)}
        for key, years in members.items()
    }
    of_each = [set[str]().union(*series.values()) for series in counted]
    if not (shared := set.intersection(*filter(None, near.values()), *of_each)):
        return None
    period = max(shared)
    left_out = tuple(
        (position, key)
        for position, series in enumerate(counted)
        for key, years in series.items()
        if period not in years
    )
    without = sorted(key for key, years in near.items() if years and newest not in years)
    newer = Newer(period=newest, without=tuple(without)) if without else None
    return Anchor(period=period, left_out=left_out), newer


@dataclass(frozen=True, kw_only=True)
class _Chosen:
    """The latest period of a list of named members (`_of_named`), `None` where nothing gives one,
    the rule that gave it, the newer one some of them have, and the period `MAX_YEARS_BACK` counts
    `back_from`."""

    anchor: Anchor[tuple[int, int]] | None
    rule: str = ANCHOR_RULE
    newer: Newer | None = None
    back_from: str | None = None


def _of_named(
    members: Mapping[tuple[str, ...], set[str]],
    counted: Sequence[_Counted],
    alone: Anchor[tuple[int, int]] | None,
    *,
    newest: str | None = None,
) -> _Chosen:
    """The latest period over `counted` where a reader names `members`, which have those periods.
    `alone` is the one of the recipe's rule, `None` where it gives none, and `newest` the period to
    count `MAX_YEARS_BACK` from in its place."""
    near = _of_those_near(members, counted, None if alone is None else alone.period)
    if near is not None:
        anchor, newer = near
        back_from = None if newer is None else newer.period
        return _Chosen(anchor=anchor, rule=NAMED_RULE, newer=newer, back_from=back_from)
    if alone is None:
        return _Chosen(anchor=None)
    of_rule = newest or alone.period
    held = [{(-1, number): years} for number, years in enumerate(members.values())]
    anchor, rule = alone, ANCHOR_RULE
    try:
        of_all = latest_anchor([*counted, *held])
    except RollingAnchorUnresolved:
        of_all = alone
    if of_all.period == alone.period:
        anchor = of_all
    elif not _too_old(of_all.period, of_rule):
        anchor, rule = of_all, NAMED_RULE
    held_by_any = {year for years in members.values() for year in years}
    late = max({of_rule, *(year for year in held_by_any if not _too_old(of_rule, year))})
    without = sorted(key for key, years in members.items() if late not in years)
    newer = Newer(period=late, without=tuple(without)) if without and anchor.period < late else None
    back_from = of_rule if anchor.period < of_rule else None
    return _Chosen(anchor=anchor, rule=rule, newer=newer, back_from=back_from)


class SharedYear(NamedTuple):
    """The latest `year` that the named places of a plain read share, with the `newer` year that only
    some of them have and the places without it (`Newer`)."""

    year: int
    newer: tuple[str, tuple[str, ...]] | None = None


def shared_year(lines: Mapping[tuple[str, str], Collection[int]]) -> SharedYear | None:
    """The latest year of the plain read of `lines`, the years of each `(variable, place)`, where a
    reader names the places: the one a calculation over the same rows counts from
    (`latest_period`). `None` where fewer than two places have a year, or no year meets the rule."""
    counted: _Counted = {
        (0, number): set(map(str, years)) for number, years in enumerate(lines.values()) if years
    }
    members: defaultdict[tuple[str, ...], set[str]] = defaultdict(set)
    for (_, place), years in lines.items():
        if years:
            members[place,] |= set(map(str, years))
    if len(members) < 2:
        return None
    try:
        alone = latest_anchor([counted])
    except RollingAnchorUnresolved:
        alone = None
    found = _of_named(members, [counted], alone)
    if found.anchor is None:
        return None
    newer = found.newer
    return SharedYear(
        year=int(found.anchor.period),
        newer=None if newer is None else (newer.period, tuple(place for (place,) in newer.without)),
    )


def _over(
    populations: Sequence[Population],
    roots: Sequence[tuple[str, Input]],
    *,
    asked: Asked | None = None,
    newest: str | None = None,
) -> tuple[ResolvedPeriods, str]:
    """The latest period over `populations`, which every one of the names `asked` for has where one
    is no more than `MAX_YEARS_BACK` years older than `newest`, or than the rule's own, or else those
    of them with a recent figure (`_of_those_near`). Beside it is the period those years count back
    from."""
    frames = [_Root(spec_id=spec_id, frame=frame) for spec_id, frame in roots]
    _too_many(populations)
    _unmatched(populations, frames)
    reading = _Reading(frames)
    counted, owners, coordinates = _counted(populations, reading)
    anchor: Anchor[tuple[int, int]] | None = None
    refusal: AnalysisRefused | None = None
    try:
        anchor = _latest(counted, read=reading.held)
    except AnalysisRefused as refused:
        fix = refused.refusal.fix
        if fix.get("detail") != _NO_QUALIFYING_PERIOD:
            raise
        apart = (
            reading.sides_apart(population)
            for population in populations
            if isinstance(population, PairingPopulation)
        )
        years = next((found for found in apart if found is not None), {})
        refusal = AnalysisRefused(replace(refused.refusal, fix={**fix, **years}))
        refusal.__cause__ = refused.__cause__
    chosen = _Chosen(anchor=anchor)
    if asked is not None:
        with_zeros = _Reading(frames, plain=reading, asked=asked)
        if members := _named_members(populations, with_zeros, asked.named):
            counted, owners, coordinates = _counted(populations, with_zeros)
            chosen = _of_named(members, counted, anchor, newest=newest)
    if (anchor := chosen.anchor) is None:
        assert refusal is not None
        raise refusal
    datasets = [
        frozenset(each.spec_id for each in _flat([population])) for population in populations
    ]
    found = ResolvedPeriods(
        period=anchor.period,
        rule=chosen.rule,
        left_out=tuple(
            LeftOutSeries(
                root=owners[position],
                coordinates=coordinates[key],
                datasets=datasets[owners[position]],
            )
            for position, key in anchor.left_out
            if position < len(counted)
        ),
        newer=chosen.newer,
    )
    return found, chosen.back_from or found.period


def _named_columns(
    population: RootPopulation, columns: Iterable[str], named: Mapping[str, frozenset[str]]
) -> set[str]:
    """The role columns among `columns` whose members a reader names in `population`: those its
    dataset lists on the axis, and those a filter keeps a list of."""
    axes = named.get(population.spec_id, frozenset[str]())
    return {
        column
        for column in columns
        if (axis := IDENTITY_KEY_AXES.get(column)) is not None
        and (axis in axes or 1 < len(population.bindings.get(column, ())) <= MAX_NAMED)
    }


def named_columns_under(
    tree: Mapping[str, Any], columns: Iterable[str], named: Mapping[str, frozenset[str]]
) -> tuple[str, ...]:
    """The role columns among `columns`, those of the frame the computed `tree` gives, whose members
    a reader names, sorted: those its dataset lists on the axis, by `named`, and those a filter
    keeps a list of. None where the rows are of two inputs."""
    listed: set[str] = set()
    while "root" not in tree:
        if len(tree["inputs"]) != 1:
            return ()
        listed |= {
            each["column"]
            for each in tree["op_spec"]["parameters"].get("predicates", ())
            if each["kind"] == "category_match" and 1 < len(each["values"]) <= MAX_NAMED
        }
        [tree] = tree["inputs"].values()
    axes = named.get(tree["frame"]["spec_id"], frozenset[str]())
    return tuple(
        sorted(
            column
            for column in columns
            if (axis := IDENTITY_KEY_AXES.get(column)) is not None
            and (axis in axes or column in listed)
        )
    )


def _named_members(
    populations: Sequence[Population], reading: _Reading, named: Mapping[str, frozenset[str]]
) -> dict[tuple[str, ...], set[str]]:
    """Each named member of `populations`, or combination of them on several columns, with every
    period it has in all that name it. A key of a pairing is named where either side names it, and
    has the periods both sides have."""
    found: dict[tuple[str, ...], set[str]] = {}

    def add(columns: set[str], series: Iterable[tuple[Mapping[str, str], set[str]]]) -> None:
        ordered = sorted(columns)
        periods: defaultdict[tuple[str, ...], set[str]] = defaultdict(set)
        for cells, held in series:
            if all(column in cells for column in ordered):
                periods[tuple(cells[column] for column in ordered)] |= held
        if ordered and len(periods) > 1:
            for key, held in periods.items():
                found[key] = found[key] & held if key in found else held

    def flat(population: RootPopulation, keys: frozenset[str]) -> None:
        for columns, series in reading.frames(population):
            add(_named_columns(population, columns - keys, named), series)

    def names(side: Sequence[Population], columns: Iterable[str]) -> set[str]:
        wanted = set(columns)
        return {column for each in _flat(side) for column in _named_columns(each, wanted, named)}

    for population in populations:
        if not isinstance(population, PairingPopulation):
            flat(population, frozenset())
            continue
        left, right = population.pair
        of_right = names(right, population.keys.values())
        keys = names(left, population.keys) | {
            key for key, paired in population.keys.items() if paired in of_right
        }
        wanted, by_key = reading.pseudo_series(population)
        add(keys, ((dict(zip(wanted, key, strict=True)), held) for key, held in by_key.items()))
        paired = frozenset(
            column
            for each in _pairings(population)
            for pair in each.keys.items()
            for column in pair
        )
        for each in _flat([population]):
            flat(each, paired)
    return found


def _pairings(population: PairingPopulation) -> Iterator[PairingPopulation]:
    """`population` and every pairing on a side of it."""
    yield population
    for side in population.pair:
        for each in side:
            if isinstance(each, PairingPopulation):
                yield from _pairings(each)


def _unresolved(detail: str, reason: str, **context: object) -> AnalysisRefused:
    return AnalysisRefused(
        Refusal.rolling_anchor_unresolved(detail=detail, reason=reason, context=context)
    )


def _flat(populations: Iterable[Population]) -> Iterator[RootPopulation]:
    """Every flat population of `populations`, those on each side of a pairing included."""
    for population in populations:
        if isinstance(population, PairingPopulation):
            for side in population.pair:
                yield from _flat(side)
        else:
            yield population


def _content(population: Population) -> str:
    """`population`'s identity: its JSON text, one for each content since a
    population is stored in its one spelling."""
    return population.model_dump_json()


def _too_many(populations: Sequence[Population]) -> None:
    """Refuse populations of more than `MAX_DISTINCT_POPULATIONS` distinct
    entries. A repeated entry is walked once.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, detail `populations_too_many`.
    """
    seen: set[str] = set()
    pending: list[Population] = list(populations)
    while pending:
        population = pending.pop()
        if (key := _content(population)) in seen:
            continue
        seen.add(key)
        if len(seen) > MAX_DISTINCT_POPULATIONS:
            raise _unresolved(
                "populations_too_many",
                f"the populations hold more than {MAX_DISTINCT_POPULATIONS} distinct entries",
                ceiling=MAX_DISTINCT_POPULATIONS,
            )
        if isinstance(population, PairingPopulation):
            for side in population.pair:
                pending.extend(side)
    return None


def _unmatched(populations: Sequence[Population], roots: Sequence[_Root]) -> None:
    """Refuse a flat population or a root frame with no counterpart.

    Raises:
        AnalysisRefused: `rolling_anchor_unresolved`, detail `population_without_root`
            or `root_without_population`.
    """
    flat = list(_flat(populations))
    for population in flat:
        if all(root.spec_id != population.spec_id for root in roots):
            raise _unresolved(
                "population_without_root",
                f"no root frame was given for the population over {population.spec_id}",
                spec_id=population.spec_id,
            )
    for root in roots:
        if all(root.spec_id != population.spec_id for population in flat):
            raise _unresolved(
                "root_without_population",
                f"the root frame {root.spec_id} matches the spec_id of no population",
                spec_id=root.spec_id,
            )


def _narrowed(population: RootPopulation, admitted: Input) -> pa.Table:
    """The rows of `admitted` that `population`'s bindings keep."""
    frame = admitted.frame
    narrowing = {*population.bindings, *population.levels}
    unknown = sorted(column for column in narrowing if column not in frame.columns)
    if unknown:
        raise _unresolved(
            "binding_column_unknown",
            f"the root frame of {population.spec_id} has no column named {unknown[0]!r}",
            spec_id=population.spec_id,
            columns=unknown,
            available=list(frame.columns),
        )
    if not narrowing:
        return frame.table
    if off_series := sorted(set(population.bindings) & UNBOUND_COLUMNS):
        raise _unresolved(
            "binding_unusable",
            f"{off_series[0]!r} is no part of a series, so no population binds it",
            spec_id=population.spec_id,
            columns=off_series,
        )
    binding_predicates = [
        CategoryMatchPredicate(column=column, values=values)
        for column, values in population.bindings.items()
    ]
    level_predicates = [
        PlaceLevelPredicate(column=column, level=level, strict=column in population.strict_levels)
        for column, level in population.levels.items()
    ]
    try:
        narrowed = frame
        if binding_predicates:
            narrowed = run_filter(narrowed, predicates=binding_predicates, span=admitted.span).frame
        if level_predicates:
            narrowed = run_filter(narrowed, predicates=level_predicates, span=admitted.span).frame
        return narrowed.table
    except (
        FilterUnknownColumnError,
        FilterPredicateTypeMismatchError,
        FilterPredicateValueTypeMismatchError,
        FilterPlaceLevelUnknownError,
        FilterUnitConversionUnsupportedError,
    ) as exc:
        raise _unresolved(
            "binding_unusable",
            f"a binding of the population over {population.spec_id} cannot narrow its "
            f"root frame: {exc}",
            spec_id=population.spec_id,
            columns=sorted(narrowing),
        ) from exc


def coordinate_text(cell: str | UnitCell | None) -> str | None:
    """One cell of an observation group key as text, in the form `apis`' assembler
    groups it under (`dfo_data_tools.materialise.output.unit_cells.unit_key_text`): a converted unit as
    `currency/prices[/base_year][/deflation_basis]`, a composed unit as the RFC 8785
    text of its JSON object, and any other cell as itself."""
    if isinstance(cell, UnitRequest):
        parts = (cell.currency, cell.prices, cell.base_year, cell.deflation_basis)
        return "/".join(str(part) for part in parts if part is not None)
    if isinstance(cell, ComposedUnit):
        return canonicalize(cell.as_json()).decode()
    return cell


def _series(table: pa.Table) -> Iterator[tuple[dict[str, str], set[str]]]:
    """Each observation group of `table`, in order of its first row: its coordinates, a
    column it has no value in left out, and the periods it has a row at."""
    dimensions = [column for column in table.column_names if column not in NON_SERIES_COLUMNS]
    groups = group_rows(table, dimensions)
    periods = cast("list[str]", table.column(TIME_PERIOD_COLUMN).to_pylist())
    indices = cast("list[int]", groups.indices.to_pylist())
    plain = [column for column in dimensions if column != UNIT_COLUMN]
    keys = cast("list[dict[str, str | None]]", groups.keys.select(plain).to_pylist())
    units = Units.of(groups.keys) if UNIT_COLUMN in dimensions else None
    unit_codes = cast("list[int]", units.codes.to_pylist()) if units is not None else []
    for group in range(groups.count):
        cells: dict[str, str | UnitCell | None] = dict(keys[group]) if plain else {}
        if units is not None:
            cells[UNIT_COLUMN] = units.cells[unit_codes[group]]
        coordinates = {
            column: text
            for column in dimensions
            if (text := coordinate_text(cells[column])) is not None
        }
        rows = indices[groups.offsets[group] : groups.offsets[group + 1]]
        yield coordinates, {periods[row] for row in rows}


# A population's observation groups by position in the call,
# with the periods present in each group: one `latest_anchor` population.
type _Counted = dict[tuple[int, int], set[str]]
# The groups produced on one side by a flat population over one root frame, or
# by a nested pairing. The key is the projection onto the pairing's key columns.
# Each group lists its periods.
type _Grouped = dict[tuple[str, ...], list[set[str]]]


def _half_held(series: Sequence[set[str]]) -> set[str]:
    """The periods present in at least `ANCHOR_SHARE` of `series`."""
    held = Counter(period for periods in series for period in periods)
    return {period for period, count in held.items() if count >= ANCHOR_SHARE * len(series)}


def _held_by_key(units: Sequence[_Grouped]) -> dict[tuple[str, ...], set[str]]:
    """Each key present in all of a side's `units`, with the periods present in at
    least half of the groups for that key in each unit."""
    keys = set.intersection(*(set(unit) for unit in units))
    return {key: set.intersection(*(_half_held(unit[key]) for unit in units)) for key in keys}


type _Frames = list[tuple[frozenset[str], list[tuple[dict[str, str], set[str]]]]]
type _Pseudo = tuple[tuple[str, ...], dict[tuple[str, ...], set[str]]]


class _Reading:
    """The observation groups `resolve_anchor` counts, read from the admitted root frames.
    `held` gathers every period read, which must all be calendar years. Each
    reading is kept by the content of its population, so a population stated
    on several branches is read once; the kept values are shared, never changed. With `plain`, the
    reading of the rows alone, each group of a root that names members as `asked` has the years
    that count as zero too."""

    def __init__(
        self,
        roots: Sequence[_Root],
        *,
        plain: _Reading | None = None,
        asked: Asked | None = None,
    ) -> None:
        self.roots = roots
        self.plain = plain
        self.asked = asked
        self.held: set[str] = set()
        self._frames: dict[str, _Frames] = {}
        self._carried: dict[str, frozenset[str]] = {}
        self._pseudo: dict[tuple[str, tuple[str, ...]], _Pseudo] = {}

    def frames(self, population: RootPopulation) -> _Frames:
        """The observation groups `population` keeps of each root frame of its dataset, in
        the call's root order, beside that frame's column names. Read once."""
        key = _content(population)
        if (read := self._frames.get(key)) is not None:
            return read
        found: _Frames = []
        if self.plain is not None:
            found = self._with_zero_years(population, self.plain.frames(population))
            self._frames[key] = found
            return found
        for root in self.roots:
            if root.spec_id != population.spec_id:
                continue
            table = _narrowed(population, root.frame)
            series = list(_series(table))
            self.held.update(period for _, periods in series for period in periods)
            found.append((frozenset(table.column_names), series))
        self._frames[key] = found
        return found

    def _with_zero_years(self, population: RootPopulation, frames: _Frames) -> _Frames:
        """`frames`, what `population` keeps of each root, with the years that count as zero in
        each group where any group of the root has a row."""
        asked = self.asked
        if asked is None or asked.zero_years is None:
            return frames
        roots = [root for root in self.roots if root.spec_id == population.spec_id]
        found: _Frames = []
        for root, (columns, series) in zip(roots, frames, strict=True):
            pair = {"spec_id": root.spec_id, "content_version": root.frame.content_version}
            if not _named_columns(population, columns, asked.named) or (
                (zeros := asked.zero_years({"frame": pair, "root": 0})) is None
            ):
                found.append((columns, series))
                continue
            years = [
                int(each) for each in set().union(*(held for _, held in series)) if each.isdigit()
            ]
            found.append(
                (
                    columns,
                    [
                        (cells, held | set(map(str, zeros.among(cells, years))))
                        for cells, held in series
                    ],
                )
            )
        return found

    def carried(self, populations: Sequence[Population]) -> frozenset[str]:
        """The columns every unit of one side includes: each root frame of a flat
        population, and a pairing's frame, which has each key under its left
        name and every other column a side of it includes."""
        found: frozenset[str] | None = None
        for population in populations:
            if isinstance(population, PairingPopulation):
                key = _content(population)
                if (pairing_columns := self._carried.get(key)) is None:
                    left = self.carried(population.pair[0])
                    right = self.carried(population.pair[1])
                    left_name = {paired: name for name, paired in population.keys.items()}
                    pairing_columns = left | {left_name.get(column, column) for column in right}
                    self._carried[key] = pairing_columns
                units = [pairing_columns]
            else:
                frames = self.frames(population)
                units = [columns for columns, _ in frames]
            for columns in units:
                found = columns if found is None else found & columns
        return found or frozenset()

    def grouped(
        self, populations: Sequence[Population], columns: tuple[str, ...]
    ) -> list[_Grouped]:
        """One `_Grouped` for each flat population of one side over each root
        frame of its dataset, and one for each pairing on it, by `columns`. A
        group missing a value in `columns` has no partner."""
        units: list[_Grouped] = []
        for population in populations:
            if isinstance(population, PairingPopulation):
                pseudo = self.pseudo_series(population, columns)
                wanted, by_key = pseudo
                at = [wanted.index(column) for column in columns]
                unit: _Grouped = {}
                for key, periods in by_key.items():
                    unit.setdefault(tuple(key[i] for i in at), []).append(periods)
                units.append(unit)
                continue
            frames = self.frames(population)
            for frame_columns, series in frames:
                if missing := sorted(set(columns) - frame_columns):
                    raise _unresolved(
                        "pairing_key_column_unknown",
                        f"the root frame of {population.spec_id} has no key column "
                        f"named {missing[0]!r}",
                        spec_id=population.spec_id,
                        columns=missing,
                        available=sorted(frame_columns),
                    )
                unit = {}
                for coordinates, periods in series:
                    if all(column in coordinates for column in columns):
                        key = tuple(coordinates[column] for column in columns)
                        unit.setdefault(key, []).append(periods)
                units.append(unit)
        return units

    def pseudo_series(self, pairing: PairingPopulation, columns: tuple[str, ...] = ()) -> _Pseudo:
        """One group for each `pairing` key present on both sides,
        over the pairing's left key columns and then each of `columns` it does
        not key on, with the periods at which at least half of that key's
        observation groups have them on each side. Returned beside those column names.
        Paired once for each `columns`.

        The pairing's frame keeps the left name of each key and any other column
        of either side under its name, so such a column is read on each side
        that includes it, and matched where both do.
        """
        key = (_content(pairing), columns)
        if (read := self._pseudo.get(key)) is not None:
            return read
        pseudo = self._paired(pairing, columns)
        self._pseudo[key] = pseudo
        return pseudo

    def sides_apart(self, pairing: PairingPopulation) -> dict[str, Any] | None:
        """The `keys` of a `pairing` no key of which has a period on both sides, with the latest
        period of each side as `latest_periods`, and as `latest_shared_period` the latest that
        both sides have, each for other keys. `None` for any other pairing."""
        if any(self.pseudo_series(pairing)[1].values()):
            return None
        left, right = (
            self._periods_by_key(side, columns)
            for side, columns in zip(
                pairing.pair, (tuple(pairing.keys), tuple(pairing.keys.values())), strict=True
            )
        )
        if any(periods & right.get(key, set()) for key, periods in left.items()):
            # Fewer than half of a key's groups have the period on each side.
            return None
        held = [set().union(*side.values()) for side in (left, right)]
        if not all(held):
            # A side that is a pairing itself, whose own sides share no period.
            return None
        found: dict[str, Any] = {
            "keys": dict(pairing.keys),
            "latest_periods": [max(periods) for periods in held],
        }
        if shared := held[0] & held[1]:
            found["latest_shared_period"] = max(shared)
        return found

    def _periods_by_key(
        self, side: Sequence[Population], columns: tuple[str, ...]
    ) -> dict[tuple[str, ...], set[str]]:
        """Every period that a group of `side` has, by its key of `columns`."""
        found: dict[tuple[str, ...], set[str]] = {}
        for unit in self.grouped(side, columns):
            for key, series in unit.items():
                found.setdefault(key, set()).update(*series)
        return found

    def _paired(self, pairing: PairingPopulation, columns: tuple[str, ...]) -> _Pseudo:
        """`pseudo_series`, computed."""
        keys = tuple(pairing.keys)
        extra = tuple(column for column in columns if column not in pairing.keys)
        left_side, right_side = pairing.pair
        left_carried = self.carried(left_side)
        right_carried = self.carried(right_side)
        right_carried -= set(pairing.keys.values())
        if missing := [c for c in extra if c not in left_carried | right_carried]:
            raise _unresolved(
                "pairing_key_column_unknown",
                f"neither side of the pairing on {list(keys)!r} has a key column named "
                f"{missing[0]!r}",
                columns=missing,
            )
        on_left = tuple(column for column in extra if column in left_carried)
        on_right = tuple(column for column in extra if column in right_carried)
        left = self.grouped(left_side, (*keys, *on_left))
        right = self.grouped(right_side, (*pairing.keys.values(), *on_right))
        shared = [column for column in on_left if column in on_right]

        def matched(key: tuple[str, ...], side: tuple[str, ...]) -> tuple[str, ...]:
            """`key`'s pairing keys and its values in the columns both sides include."""
            values = dict(zip(side, key[len(keys) :], strict=True))
            return (*key[: len(keys)], *(values[column] for column in shared))

        by_match: dict[tuple[str, ...], list[tuple[tuple[str, ...], set[str]]]] = {}
        for key, periods in _held_by_key(right).items():
            by_match.setdefault(matched(key, on_right), []).append((key, periods))
        pseudo: dict[tuple[str, ...], set[str]] = {}
        for key, periods in sorted(_held_by_key(left).items()):
            for other, other_periods in by_match.get(matched(key, on_left), ()):
                values = dict(zip(on_left, key[len(keys) :], strict=True)) | dict(
                    zip(on_right, other[len(keys) :], strict=True)
                )
                pseudo[(*key[: len(keys)], *(values[column] for column in extra))] = (
                    periods & other_periods
                )
        return (*keys, *extra), pseudo


def _counted(
    populations: Sequence[Population], reading: _Reading
) -> tuple[list[_Counted], list[int], dict[tuple[int, int], dict[str, str]]]:
    """The `latest_anchor` populations of `populations`, the index in
    populations each stands for, and each observation group's coordinates by key.

    A flat population gives one for each root frame of its dataset, so two
    groups with identical coordinates in different frames stay separate. A pairing
    gives one group per pairing key, which serves as its coordinates.
    """
    counted: list[_Counted] = []
    owners: list[int] = []
    coordinates: dict[tuple[int, int], dict[str, str]] = {}

    def count(index: int, series: Iterable[tuple[dict[str, str], set[str]]]) -> None:
        """Add one `latest_anchor` population of `series`, standing for `index`."""
        position = len(counted)
        counted.append({})
        owners.append(index)
        for number, (cells, periods) in enumerate(series):
            counted[position][position, number] = periods
            coordinates[position, number] = cells

    for index, population in enumerate(populations):
        if isinstance(population, PairingPopulation):
            pseudo = reading.pseudo_series(population)
            wanted, by_key = pseudo
            if not by_key:
                raise _unresolved(
                    "pairing_shares_no_key",
                    f"the two sides of the pairing on {list(population.keys)!r} name no "
                    "entity in common",
                    keys=dict(population.keys),
                )
            count(
                index,
                ((dict(zip(wanted, key, strict=True)), periods) for key, periods in by_key.items()),
            )
            continue
        frames = reading.frames(population)
        for _, series in frames:
            count(index, series)
    return counted, owners, coordinates


def _latest(counted: Sequence[_Counted], *, read: set[str]) -> Anchor[tuple[int, int]]:
    """`latest_anchor` over `counted`. Every period `read` must be a calendar year."""
    held = sorted(read)
    off_grain = [period for period in held if is_interval(period) or time_grain(period) != "year"]
    if off_grain:
        raise AnalysisRefused(
            Refusal.rolling_grain_unsupported(
                reason="a root frame holds periods that are no calendar year",
                periods=off_grain[:_NAMED_PERIODS],
            )
        )
    try:
        return latest_anchor(counted)
    except RollingAnchorUnresolved as exc:
        raise _unresolved(_NO_QUALIFYING_PERIOD, str(exc)) from exc
    except RollingGrainUnsupported as exc:
        raise AnalysisRefused(
            Refusal.rolling_grain_unsupported(reason=str(exc), periods=held[:_NAMED_PERIODS])
        ) from exc
