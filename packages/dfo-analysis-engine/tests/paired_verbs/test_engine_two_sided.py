"""`two_sided.sum_side` and `two_sided.pair_periods` have one side's cells a column
at a time. These tests compare them, on random frames and observation groups, with the
per-cell rules they implement: a dict of each (key, period)'s values summed by
`sums.summed_total`, keys in order of their first row and each key's periods in
order of theirs, and a per-key walk of the periods two sides share. They also
compare `run_share_of` and `run_quotient_of`, whose division, refusals,
coverage, exclusion records and pooled parties read those columns, with a walk
of one matched cell at a time.
"""

from __future__ import annotations

import heapq
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_analysis_engine.kernel.common import (
    DATA_GAP_REASONS,
    ExclusionReason,
    Exclusions,
    PooledParties,
    combine_exclusions,
    entity_roles,
    narrow_and_resolve,
    pooled_parties,
    record_counted_exclusion,
    role_columns,
    series_rows,
    without_party_totals,
)
from dfo_analysis_engine.paired_verbs.quotient_of import (
    QuotientOfNoKeyMatchedError,
    QuotientOfPeriodsDisjointError,
    QuotientOfResult,
    QuotientOfZeroDenominatorError,
    run_quotient_of,
)
from dfo_analysis_engine.paired_verbs.share_of import (
    ShareOfGrainMismatchError,
    ShareOfKeyUnmatchedError,
    ShareOfNonFiniteResultError,
    ShareOfResult,
    run_share_of,
)
from dfo_analysis_engine.paired_verbs.two_sided import (
    CellCodes,
    Cells,
    Key,
    KeyPairs,
    KeyPeriods,
    NonFiniteCellError,
    ResultCoverage,
    Side,
    SideSums,
    divide_cell,
    pair_periods,
    split_keys,
    sum_side,
)
from dfo_analysis_engine.vocabulary.sums import summed_total

# Ties, signed zeros, and magnitudes whose sums cancel or overflow; and a
# pool where several cells overflow, so the one refused depends on the order
# cells are read in.
_VALUES = (1.0, 1.0, -1.0, 0.1, 0.2, 0.3, 0.0, -0.0, 1e16, -1e16, 3.5, 1e308, -1e308)
_OVERFLOWING = (1.0, 1e308, 1e308)
_ROLES = ("donor", "recipient", "sector")


def _random_frame(rng: random.Random) -> Frame:
    """Rows over three roles and a handful of periods, some leaving `unit`
    unbound so a side excludes them, with several rows in many cells. Some
    rows have a twin declaring `measurementMethod`, a second row of the same
    entity."""
    values = _OVERFLOWING if rng.random() < 0.3 else _VALUES
    rows = []
    for donor in range(rng.randint(1, 4)):
        for recipient in range(rng.randint(1, 4)):
            for sector in range(rng.randint(1, 3)):
                for year in rng.sample(range(2010, 2016), rng.randint(1, 6)):
                    row: dict[str, object] = {
                        "stat_var": "dcid:X",
                        "donor": f"dcid:D{donor}",
                        "recipient": f"dcid:R{recipient}",
                        "sector": f"dcid:S{sector}",
                        "time_period": str(year),
                        "value": rng.choice(values),
                    }
                    if rng.random() > 0.15:
                        row["unit"] = "dcid:USDollar"
                    rows.append(row)
                    if rng.random() < 0.2:
                        twin = {**row, "measurementMethod": "dcid:M", "value": rng.choice(values)}
                        rows.append(twin)
    rng.shuffle(rows)
    return Frame.build(role_keys=list(_ROLES), rows=rows)


def _per_cell(
    frame: Frame, *, entity: Mapping[str, str], by: Sequence[str]
) -> tuple[dict[Key, dict[str, float]], dict[Key, dict[str, int]], dict[Key, dict[str, int]]]:
    """Each (key, period)'s sum, row count and entity count, read row by row
    from the rows `sum_side` narrows `frame` to. Raises `NonFiniteCellError` for
    the first sum that is not finite, key by key."""
    frame, _ = without_party_totals(
        frame,
        (column for column in role_columns(frame) if column not in entity),
        keyed=tuple(by),
        side="numerator",
    )
    table, _, _ = narrow_and_resolve(
        frame, entity=entity, pinned_unit=None, exclude_unitless=True, side="numerator"
    )
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    held: dict[Key, dict[str, list[float]]] = {}
    entities: dict[Key, dict[str, set[tuple[object, ...]]]] = {}
    for row in range(table.num_rows):
        key = tuple(columns[column][row] for column in by)
        period = columns[TIME_PERIOD_COLUMN][row]
        held.setdefault(key, {}).setdefault(period, []).append(columns[VALUE_COLUMN][row])
        entities.setdefault(key, {}).setdefault(period, set()).add(
            tuple(columns[column][row] for column in entity_roles(frame))
        )
    sums = {
        key: {period: summed_total(values) for period, values in series.items()}
        for key, series in held.items()
    }
    for series in sums.values():
        for period, total in series.items():
            if not math.isfinite(total):
                raise NonFiniteCellError(time_period=period, reason="overflow")
    rows = {key: {period: len(values) for period, values in s.items()} for key, s in held.items()}
    counts = {key: {period: len(e) for period, e in s.items()} for key, s in entities.items()}
    return sums, rows, counts


def _bits(series: Mapping[Key, Mapping[str, float]]) -> list[tuple[Key, list[tuple[str, str]]]]:
    """`series` with every value as its exact bits, keys and periods in order."""
    return [(key, [(p, v.hex()) for p, v in values.items()]) for key, values in series.items()]


def _side_series(values: Sequence[int], cells: Cells) -> dict[Key, dict[str, int]]:
    series: dict[Key, dict[str, int]] = {}
    for (key, period), value in zip(cells.pairs(_all(cells)), values, strict=True):
        series.setdefault(key, {})[period] = value
    return series


def _all(cells: Cells) -> pa.Array:
    return pa.array(range(len(cells)), type=pa.int64())


@pytest.mark.parametrize("seed", range(300))
def test_column_sums_match_the_per_cell_sums(seed: int) -> None:
    rng = random.Random(seed)
    frame = _random_frame(rng)
    by = tuple(rng.sample(_ROLES, rng.randint(0, 2)))
    entity = {"donor": "dcid:D0"} if rng.random() < 0.3 and "donor" not in by else {}
    try:
        expected = _per_cell(frame, entity=entity, by=by)
    except NonFiniteCellError as exc:
        with pytest.raises(NonFiniteCellError) as raised:
            sum_side(frame, side="numerator", entity=entity, by=by, pinned_unit=None)
        assert raised.value.time_period == exc.time_period
        return

    side = sum_side(frame, side="numerator", entity=entity, by=by, pinned_unit=None)

    sums, rows, entities = expected
    assert _bits(side.cells.series()) == _bits(sums)
    assert _side_series(side.rows.to_pylist(), side.cells) == rows
    assert _side_series(side.entities.to_pylist(), side.cells) == entities
    assert list(side.cells.periods) == sorted({p for series in sums.values() for p in series})


def _per_key_pairing(
    numerator: Mapping[Key, Mapping[str, float]],
    denominator: Mapping[Key, Mapping[str, float]],
    *,
    columns: Sequence[str],
    paired_keys: Sequence[Key],
    pooled: bool,
) -> dict[str, object]:
    """The pairing walked key by key over each side's `{period: value}` observations."""
    groups: list[Key] = [()] if pooled else list(paired_keys)
    shared: dict[Key, tuple[str, ...]] = {}
    denominator_shared: set[tuple[Key, str]] = set()
    numerator_unmatched: list[tuple[Key, str]] = []
    numerator_only: list[object] = []
    denominator_only: list[object] = []
    for key in paired_keys:
        group = () if pooled else key
        own, other = numerator.get(key, {}), denominator.get(group, {})
        periods = tuple(sorted(own.keys() & other.keys()))
        shared[key] = periods
        denominator_shared.update((group, period) for period in periods)
        numerator_unmatched.extend((key, period) for period in own if period not in other)
        if periods and columns:
            pairs = tuple(zip(columns, key, strict=True))
            sides = [(numerator_only, own, other)]
            if not pooled:
                sides.append((denominator_only, other, own))
            for collected, held, against in sides:
                alone = tuple(sorted(held.keys() - against.keys()))
                if alone:
                    collected.append((pairs, alone))
    numerator_cells = sum(len(numerator.get(key, {})) for key in paired_keys)
    denominator_cells = sum(len(denominator.get(group, {})) for group in groups)
    matched = sum(len(periods) for periods in shared.values())
    return {
        "matched": [(key, period) for key, periods in shared.items() for period in periods],
        "keys_without_shared_period": tuple(
            tuple(zip(columns, key, strict=True)) for key, periods in shared.items() if not periods
        ),
        "numerator_periods": tuple(
            sorted({period for key in paired_keys for period in numerator.get(key, {})})
        ),
        "denominator_periods": tuple(
            sorted({period for group in groups for period in denominator.get(group, {})})
        ),
        "matched_periods": tuple(sorted({period for _, period in denominator_shared})),
        "numerator_coverage_fraction": matched / numerator_cells if numerator_cells else 0.0,
        "denominator_coverage_fraction": (
            len(denominator_shared) / denominator_cells if denominator_cells else 0.0
        ),
        "numerator_unmatched": numerator_unmatched,
        "denominator_unmatched": [
            (group, period)
            for group in groups
            for period in denominator.get(group, {})
            if (group, period) not in denominator_shared
        ],
        "numerator_only_periods": tuple(numerator_only),
        "denominator_only_periods": tuple(denominator_only),
    }


def _random_series(rng: random.Random, keys: Sequence[Key]) -> dict[Key, dict[str, float]]:
    series: dict[Key, dict[str, float]] = {}
    for key in keys:
        periods = rng.sample([str(year) for year in range(2000, 2012)], rng.randint(0, 6))
        if periods:
            series[key] = {period: rng.random() for period in periods}
    return series


def _random_keys(rng: random.Random, width: int, count: int) -> list[Key]:
    """`count` distinct keys of `width` columns drawn from a small pool, so
    two draws share some keys and multi-column keys share a first value."""
    pool = [
        tuple(f"dcid:K{index // 3**at % 3}" if at else f"dcid:K{index}" for at in range(width))
        for index in range(12)
    ]
    return rng.sample(pool, count)


@pytest.mark.parametrize("denominator_shape", ["keyed", "pooled", "pooled_empty"])
@pytest.mark.parametrize("width", [1, 2])
@pytest.mark.parametrize("seed", range(100))
def test_column_pairing_matches_the_per_key_walk(
    seed: int, width: int, denominator_shape: str
) -> None:
    rng = random.Random(seed)
    pooled = denominator_shape != "keyed"
    columns = ("donor", "recipient")[:width]
    keys = _random_keys(rng, width, rng.randint(1, 8))
    numerator = _random_series(rng, keys)
    if denominator_shape == "keyed":
        denominator = _random_series(rng, _random_keys(rng, width, 6))
    elif denominator_shape == "pooled":
        denominator = {(): _random_series(rng, [()]).get((), {"2005": 1.0})}
    else:
        denominator = {}
    paired_keys = sorted(
        key for key in {*numerator, *rng.sample(keys, 1)} if pooled or key in denominator
    )
    numerator_cells, denominator_cells = (
        CellCodes.from_mapping(numerator),
        CellCodes.from_mapping(denominator),
    )
    # `share_of` adds the pooled key `()` to a denominator with no row.
    # `quotient_of` pairs against one with no key at all.
    if denominator_shape == "pooled_empty" and rng.random() < 0.5:
        denominator_cells = denominator_cells.with_key(())

    pairing = pair_periods(
        numerator_cells,
        denominator_cells,
        numerator_by=columns,
        paired_keys=paired_keys,
        pooled=pooled,
    )

    expected = _per_key_pairing(
        numerator, denominator, columns=columns, paired_keys=paired_keys, pooled=pooled
    )
    assert numerator_cells.pairs(pairing.matched) == expected["matched"]
    assert [
        (() if pooled else key, period) for key, period in expected["matched"]
    ] == denominator_cells.pairs(pairing.matched_denominator)
    assert numerator_cells.pairs(pairing.numerator_unmatched) == expected["numerator_unmatched"]
    assert (
        denominator_cells.pairs(pairing.denominator_unmatched) == expected["denominator_unmatched"]
    )
    for name in (
        "keys_without_shared_period",
        "numerator_periods",
        "denominator_periods",
        "matched_periods",
        "numerator_coverage_fraction",
        "denominator_coverage_fraction",
        "numerator_only_periods",
        "denominator_only_periods",
    ):
        assert getattr(pairing, name) == expected[name], name


class _CountingKeys(tuple[tuple[str, ...], ...]):
    """A tuple of keys that counts membership tests and passes over it."""

    contains = 0
    passes = 0

    def __contains__(self, key: object) -> bool:
        type(self).contains += 1
        return super().__contains__(key)

    def __iter__(self):
        type(self).passes += 1
        return super().__iter__()


def test_split_keys_reads_a_tuple_of_keys_once() -> None:
    """100,000 keys a side, half shared, the denominator is a tuple
    `Cells.keys` is. A test of each numerator key against the tuple scans it,
    some 9e9 comparisons. One pass into a set takes about 0.05 s. The tuple
    counts its membership tests and passes, so the check passes on a slow
    runner."""
    numerator = [(f"dcid:D{index % 1000}", f"dcid:R{index}") for index in range(100_000)]
    denominator = _CountingKeys(
        (f"dcid:D{index % 1000}", f"dcid:R{index}") for index in range(149_999, 49_999, -1)
    )
    _CountingKeys.contains = _CountingKeys.passes = 0

    paired, unmatched = split_keys(numerator, denominator, pooled=False)

    assert (_CountingKeys.contains, _CountingKeys.passes) == (0, 1)
    assert paired == numerator[50_000:]
    assert unmatched == numerator[:50_000]


# Values whose sums and ratios reach every refusal and edge of division: a
# denominator of exactly zero (alone, or as 1.0 beside -1.0), a near-zero one
# whose quotient overflows, a numerator whose per cent overflows where its
# quotient does not, and a zero numerator over a negative denominator.
_DIVISION_VALUES = (1.0, -1.0, 2.5, 0.1, 0.2, 0.3, 7.0, -3.0)
_DIVISION_HAZARDS = (0.0, 5e-324, 1e-300, 1e307, 1.5e306)
_FLOW_ROLES = ("financingProvider", "financingRecipient", "sector")
_PARTY_COLUMNS = (
    "financingProvider_party_kind",
    "financingProvider_party_class",
    "financingRecipient_party_kind",
)


def _division_frame(rng: random.Random, *, hazard: float) -> Frame:
    """Rows over the two flow party roles and a sector and a handful of
    periods, as `_random_frame` builds them, each value a hazard with
    probability `hazard`. A side summing across a party role pools its
    parties (`SideSums.pooled_over`)."""
    rows = []
    for donor in range(rng.randint(1, 3)):
        for recipient in range(rng.randint(1, 3)):
            for sector in range(rng.randint(1, 2)):
                for year in rng.sample(range(2010, 2016), rng.randint(1, 5)):
                    pool = _DIVISION_HAZARDS if rng.random() < hazard else _DIVISION_VALUES
                    row: dict[str, object] = {
                        "stat_var": "dcid:X",
                        "financingProvider": f"dcid:D{donor}",
                        "financingProvider_party_kind": "party",
                        "financingProvider_party_class": "private" if donor % 2 else "official",
                        "financingRecipient_party_kind": "party",
                        "financingRecipient": f"dcid:R{recipient}",
                        "sector": f"dcid:S{sector}",
                        "time_period": str(year),
                        "value": rng.choice(pool),
                    }
                    if rng.random() > 0.1:
                        row["unit"] = "dcid:USDollar"
                    rows.append(row)
    rng.shuffle(rows)
    return Frame.build(role_keys=[*_FLOW_ROLES, *_PARTY_COLUMNS], rows=rows)


@dataclass(frozen=True, kw_only=True)
class _OldSide:
    """One side's cells as `SideSums` had them before the sums moved to
    columns: per key, each period's sum, row count and entity count in order
    of first row, and the narrowed rows behind each (key, period)."""

    sums: dict[Key, dict[str, float]]
    rows: dict[Key, dict[str, int]]
    entities: dict[Key, dict[str, int]]
    cell_rows: dict[tuple[Key, str], list[int]]
    side: SideSums


def _old_side(side: SideSums, frame: Frame, by: Sequence[str]) -> _OldSide:
    """`side`'s cells read row by row from its narrowed rows."""
    table = side.table
    entity_columns = entity_roles(frame)
    columns = {
        name: table.column(name).to_pylist()
        for name in {*by, *entity_columns, TIME_PERIOD_COLUMN, VALUE_COLUMN}
    }
    values: dict[Key, dict[str, list[float]]] = {}
    entities: dict[Key, dict[str, set[tuple[object, ...]]]] = {}
    cell_rows: dict[tuple[Key, str], list[int]] = {}
    for row in range(table.num_rows):
        key = tuple(columns[column][row] for column in by)
        period = columns[TIME_PERIOD_COLUMN][row]
        values.setdefault(key, {}).setdefault(period, []).append(columns[VALUE_COLUMN][row])
        entities.setdefault(key, {}).setdefault(period, set()).add(
            tuple(columns[column][row] for column in entity_columns)
        )
        cell_rows.setdefault((key, period), []).append(row)
    return _OldSide(
        sums={k: {p: summed_total(v) for p, v in s.items()} for k, s in values.items()},
        rows={k: {p: len(v) for p, v in s.items()} for k, s in values.items()},
        entities={k: {p: len(e) for p, e in s.items()} for k, s in entities.items()},
        cell_rows=cell_rows,
        side=side,
    )


def _old_record_cells(
    exclusions: Exclusions,
    *,
    reason: ExclusionReason,
    side: Side,
    sums: _OldSide,
    columns: Sequence[str],
    cells: Sequence[tuple[Key, str]],
) -> Exclusions:
    """`two_sided.record_cells` as it read one (key, period) at a time."""
    rows = [sums.rows[key][period] for key, period in cells]
    return record_counted_exclusion(
        exclusions,
        reason=reason,
        row_count=sum(rows),
        entities={column: [key[index] for key, _ in cells] for index, column in enumerate(columns)},
        side=side,
        series=series_rows(columns, zip((key for key, _ in cells), rows, strict=True))
        if reason in DATA_GAP_REASONS
        else None,
    )


def _old_pooled_over(sums: _OldSide, cells: Sequence[tuple[Key, str]]) -> tuple[PooledParties, ...]:
    """`SideSums.pooled_over` as it took each (key, period)'s rows."""
    rows = [sums.cell_rows[cell] for cell in dict.fromkeys(cells)]
    table = sums.side.table
    contributing = table.take(pa.array([r for held in rows for r in held], type=pa.int64()))
    return pooled_parties(contributing, sums.side.pooled_roles)


def _old_coverage(
    cells: Sequence[tuple[Key, str]], *, keyed: bool, denominator: _OldSide, pooled: bool
) -> ResultCoverage:
    """`two_sided.result_coverage` as it walked the result's (key, period) cells."""
    periods_by_key: dict[Key, set[str]] = {}
    groups: set[tuple[Key, str]] = set()
    for key, period in cells:
        periods_by_key.setdefault(key, set()).add(period)
        groups.add(((() if pooled else key), period))
    periods = {period for held in periods_by_key.values() for period in held}
    period_entities = dict.fromkeys(sorted(periods), 0)
    for group, period in groups:
        period_entities[period] += denominator.entities[group][period]
    return ResultCoverage(
        entities=len(periods_by_key) if keyed else None,
        entities_with_fewer_periods=(
            sum(len(held) < len(periods) for held in periods_by_key.values()) if keyed else None
        ),
        periods=len(periods),
        period_entities=tuple(period_entities.items()),
    )


def _sample(sums: Mapping[Key, object], columns: Sequence[str]) -> tuple[KeyPairs, ...]:
    return tuple(tuple(zip(columns, key, strict=True)) for key in heapq.nsmallest(20, sums))


def _periods_of(sums: Mapping[Key, Mapping[str, float]], keys: Sequence[Key]) -> list[str]:
    return sorted({period for key in keys for period in sums.get(key, {})})


def _old_two_sided(
    verb: str,
    numerator_frame: Frame,
    denominator_frame: Frame,
    *,
    numerator_entity: Mapping[str, str],
    denominator_entity: Mapping[str, str],
    numerator_by: tuple[str, ...],
    pooled: bool,
) -> dict[str, object]:
    """What `run_share_of` or `run_quotient_of` returned when each walked
    its matched cells one at a time, from the same summed sides."""
    denominator_columns = () if pooled else numerator_by
    numerator_side = sum_side(
        numerator_frame,
        side="numerator",
        entity=numerator_entity,
        by=numerator_by,
        pinned_unit=None,
    )
    denominator_side = sum_side(
        denominator_frame,
        side="denominator",
        entity=denominator_entity,
        by=denominator_columns,
        pinned_unit=None,
        numerator_by=numerator_by,
    )
    numerator = _old_side(numerator_side, numerator_frame, numerator_by)
    denominator = _old_side(denominator_side, denominator_frame, denominator_columns)
    numerator_sums, denominator_sums = numerator.sums, denominator.sums
    share = verb == "share_of"
    if share:
        if not numerator_by:
            numerator_sums.setdefault((), {})
        if pooled:
            denominator_sums.setdefault((), {})
        if numerator_by and not numerator_sums:
            raise ShareOfGrainMismatchError(numerator_periods=(), denominator_periods=())
        keys = sorted(numerator_sums)
    else:
        keys = sorted(numerator_sums) if numerator_by else [()]
        if not keys or not (pooled or denominator_sums):
            raise QuotientOfPeriodsDisjointError(
                numerator_periods=_periods_of(numerator_sums, list(numerator_sums)),
                denominator_periods=_periods_of(denominator_sums, list(denominator_sums)),
            )
    paired = [key for key in keys if pooled or key in denominator_sums]
    unmatched = [key for key in keys if not (pooled or key in denominator_sums)]
    if not paired:
        refusal = ShareOfKeyUnmatchedError if share else QuotientOfNoKeyMatchedError
        raise refusal(
            numerator_keys=_sample(numerator_sums, numerator_by),
            denominator_keys=_sample(denominator_sums, denominator_columns),
            numerator_key_count=len(numerator_sums),
            denominator_key_count=len(denominator_sums),
        )
    pairing = _per_key_pairing(
        numerator_sums, denominator_sums, columns=numerator_by, paired_keys=paired, pooled=pooled
    )
    if not pairing["matched_periods"]:
        if share:
            unshared = cast("tuple[KeyPairs, ...]", pairing["keys_without_shared_period"])
            raise ShareOfGrainMismatchError(
                numerator_periods=pairing["numerator_periods"],
                denominator_periods=pairing["denominator_periods"],
                key=unshared[0] if len(unshared) == 1 else (),
            )
        raise QuotientOfPeriodsDisjointError(
            numerator_periods=pairing["numerator_periods"],
            denominator_periods=pairing["denominator_periods"],
        )

    matched = cast("list[tuple[Key, str]]", pairing["matched"])
    results: list[tuple[object, ...]] = []
    kept: list[tuple[Key, str]] = []
    zero_cells: list[tuple[object, ...]] = []
    zero_numerator: list[tuple[Key, str]] = []
    zero_denominator: set[tuple[Key, str]] = set()
    zero_keys: list[Key] = []
    for key in paired:
        shared = [period for cell_key, period in matched if cell_key == key]
        group = () if pooled else key
        pairs = tuple(zip(numerator_by, key, strict=True))
        if not share and shared and all(denominator_sums[group][p] == 0.0 for p in shared):
            zero_keys.append(key)
        for period in shared:
            numerator_value = numerator_sums[key][period]
            denominator_value = denominator_sums[group][period]
            if not share and denominator_value == 0.0:
                zero_denominator.add((group, period))
                zero_numerator.append((key, period))
                zero_cells.append((period, numerator_value.hex(), pairs))
                continue
            try:
                ratio = divide_cell(
                    numerator_value=numerator_value,
                    denominator_value=denominator_value,
                    time_period=period,
                )
            except NonFiniteCellError as exc:
                if share:
                    raise ShareOfNonFiniteResultError(
                        time_period=exc.time_period, reason=exc.reason
                    ) from exc
                raise
            if share:
                ratio *= 100.0
                if not math.isfinite(ratio):
                    raise ShareOfNonFiniteResultError(time_period=period, reason="overflow")
            kept.append((key, period))
            results.append(
                (period, numerator_value.hex(), denominator_value.hex(), ratio.hex(), pairs)
            )
    if not results:
        raise QuotientOfZeroDenominatorError(
            time_periods=sorted({cell[0] for cell in zero_cells}), cell_count=len(zero_cells)
        )

    exclusions = combine_exclusions(numerator_side.exclusions, denominator_side.exclusions)
    exclusions = _old_record_cells(
        exclusions,
        reason="unmatched_key",
        side="numerator",
        sums=numerator,
        columns=numerator_by,
        cells=[(key, period) for key in unmatched for period in numerator_sums[key]],
    )
    for name, side, sums, columns in (
        ("numerator_unmatched", "numerator", numerator, numerator_by),
        ("denominator_unmatched", "denominator", denominator, denominator_columns),
    ):
        exclusions = _old_record_cells(
            exclusions,
            reason="period_unmatched",
            side=side,
            sums=sums,
            columns=columns,
            cells=cast("list[tuple[Key, str]]", pairing[name]),
        )
    if not share:
        exclusions = _old_record_cells(
            exclusions,
            reason="zero_denominator",
            side="numerator",
            sums=numerator,
            columns=numerator_by,
            cells=zero_numerator,
        )
        exclusions = _old_record_cells(
            exclusions,
            reason="zero_denominator",
            side="denominator",
            sums=denominator,
            columns=denominator_columns,
            cells=sorted(zero_denominator),
        )
    zero_pairs = {tuple(zip(numerator_by, key, strict=True)) for key in zero_keys}
    return {
        "results": results,
        "zero_cells": zero_cells,
        "keys_with_zero_denominator": [
            tuple(zip(numerator_by, key, strict=True)) for key in zero_keys
        ],
        "unmatched_keys": [tuple(zip(numerator_by, key, strict=True)) for key in unmatched],
        "keys_without_shared_period": pairing["keys_without_shared_period"],
        "numerator_only_periods": tuple(
            entry
            for entry in cast("tuple[KeyPeriods, ...]", pairing["numerator_only_periods"])
            if entry[0] not in zero_pairs
        ),
        "denominator_only_periods": tuple(
            entry
            for entry in cast("tuple[KeyPeriods, ...]", pairing["denominator_only_periods"])
            if entry[0] not in zero_pairs
        ),
        "coverage": _old_coverage(
            kept, keyed=bool(numerator_by), denominator=denominator, pooled=pooled
        ),
        "exclusions": exclusions,
        "numerator_pooled": _old_pooled_over(numerator, kept),
        "denominator_pooled": _old_pooled_over(
            denominator, [(() if pooled else key, period) for key, period in kept]
        ),
    }


def _new_two_sided(
    verb: str,
    numerator_frame: Frame,
    denominator_frame: Frame,
    *,
    numerator_entity: Mapping[str, str],
    denominator_entity: Mapping[str, str],
    numerator_by: tuple[str, ...],
    pooled: bool,
) -> dict[str, object]:
    """`run_share_of` or `run_quotient_of`'s result in `_old_two_sided`'s terms."""
    arguments = {
        "stat_var": "dcid:Y",
        "numerator_entity": numerator_entity,
        "denominator_entity": denominator_entity,
        "numerator_by": numerator_by,
        "denominator_by": {} if pooled else {column: column for column in numerator_by},
    }
    if verb == "share_of":
        shared = run_share_of(numerator_frame, denominator_frame, **arguments)
        results = [
            (
                c.time_period,
                c.numerator_value.hex(),
                c.denominator_value.hex(),
                c.percent.hex(),
                c.key,
            )
            for c in shared.period_shares
        ]
        zero_cells: list[tuple[object, ...]] = []
        zero_keys: list[KeyPairs] = []
        result: ShareOfResult | QuotientOfResult = shared
    else:
        divided = run_quotient_of(numerator_frame, denominator_frame, **arguments)
        results = [
            (
                c.time_period,
                c.numerator_value.hex(),
                c.denominator_value.hex(),
                c.quotient.hex(),
                c.key,
            )
            for c in divided.period_quotients
        ]
        zero_cells = [
            (c.time_period, c.numerator_value.hex(), c.key) for c in divided.zero_denominator_cells
        ]
        zero_keys = list(divided.keys_with_zero_denominator)
        result = divided
    columns = (*numerator_by, TIME_PERIOD_COLUMN, VALUE_COLUMN)
    positions = [result.frame.columns.index(column) for column in columns]
    frame_rows = sorted(
        (*row[:-1], row[-1].hex())
        for row in ([record[position] for position in positions] for record in result.frame.rows)
    )
    return {
        "frame_rows": frame_rows,
        "results": results,
        "zero_cells": zero_cells,
        "keys_with_zero_denominator": zero_keys,
        "unmatched_keys": list(result.unmatched_keys),
        "keys_without_shared_period": result.keys_without_shared_period,
        "numerator_only_periods": result.numerator_only_periods,
        "denominator_only_periods": result.denominator_only_periods,
        "coverage": result.coverage,
        "exclusions": result.exclusions,
        "numerator_pooled": result.numerator_pooled,
        "denominator_pooled": result.denominator_pooled,
    }


def _outcome(run: Callable[[], dict[str, object]]) -> dict[str, object]:
    """`run`'s result, or the refusal it raised as its class name and fields."""
    try:
        return run()
    except (
        NonFiniteCellError,
        ShareOfNonFiniteResultError,
        ShareOfGrainMismatchError,
        ShareOfKeyUnmatchedError,
        QuotientOfPeriodsDisjointError,
        QuotientOfNoKeyMatchedError,
        QuotientOfZeroDenominatorError,
    ) as exc:
        return {"refused": type(exc).__name__, **vars(exc)}


@pytest.mark.parametrize("verb", ["share_of", "quotient_of"])
@pytest.mark.parametrize("seed", range(200))
def test_two_sided_verbs_match_the_per_cell_walk(seed: int, verb: str) -> None:
    """Every result, refusal, coverage count, exclusion record and pooled
    party count of the two verbs, against the walk of one matched cell at a
    time that they replaced, on random frames keyed by none, one or two
    roles, over a keyed, pooled or empty pooled denominator."""
    rng = random.Random(seed)
    hazard = rng.choice((0.0, 0.0, 0.05, 0.2))
    numerator_frame = _division_frame(rng, hazard=hazard)
    denominator_frame = _division_frame(rng, hazard=hazard)
    numerator_by = tuple(rng.sample(_FLOW_ROLES[:2], rng.randint(0, 2)))
    pooled = not numerator_by or rng.random() < 0.4
    numerator_entity = {"sector": "dcid:S0"} if rng.random() < 0.3 else {}
    # A pooled denominator bound to a sector no row has has no cell.
    denominator_entity = {"sector": "dcid:S9"} if pooled and rng.random() < 0.15 else {}
    arguments = {
        "numerator_entity": numerator_entity,
        "denominator_entity": denominator_entity,
        "numerator_by": numerator_by,
        "pooled": pooled,
    }

    expected = _outcome(
        lambda: _old_two_sided(verb, numerator_frame, denominator_frame, **arguments)
    )
    actual = _outcome(lambda: _new_two_sided(verb, numerator_frame, denominator_frame, **arguments))

    # The frame's rows are the results, each keyed by its `(column, value)` pairs.
    frame_rows = actual.pop("frame_rows", None)
    if frame_rows is not None:
        assert frame_rows == sorted(
            (*(value for _, value in cast("KeyPairs", record[4])), record[0], record[3])
            for record in cast("list[tuple[object, ...]]", expected["results"])
        )
    assert actual == expected
