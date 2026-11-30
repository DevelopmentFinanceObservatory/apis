"""`two_sided.sum_side` and `two_sided.pair_periods` hold one side's cells a column
at a time. These tests compare them, on random frames and series, with the
per-cell rules they implement: a dict of each (key, period)'s values summed by
`sums.summed_total`, keys in order of their first row and each key's periods in
order of theirs, and a per-key walk of the periods two sides share.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN, VALUE_COLUMN

from dfo_analysis_engine.engine.common import (
    entity_roles,
    narrow_and_resolve,
    role_columns,
    without_party_totals,
)
from dfo_analysis_engine.engine.two_sided import (
    Cells,
    Key,
    NonFiniteCellError,
    pair_periods,
    sum_side,
)
from dfo_analysis_engine.sums import summed_total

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
    """The pairing walked key by key over each side's `{period: value}` series."""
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


@pytest.mark.parametrize("seed", range(300))
def test_column_pairing_matches_the_per_key_walk(seed: int) -> None:
    rng = random.Random(seed)
    pooled = rng.random() < 0.4
    keys: list[Key] = [(f"dcid:K{index}",) for index in rng.sample(range(12), rng.randint(1, 8))]
    numerator = _random_series(rng, keys)
    denominator = (
        {(): _random_series(rng, [()]).get((), {"2005": 1.0})}
        if pooled
        else _random_series(rng, [(f"dcid:K{index}",) for index in rng.sample(range(12), 6)])
    )
    paired_keys = sorted(
        key for key in {*numerator, *rng.sample(keys, 1)} if pooled or key in denominator
    )
    numerator_cells, denominator_cells = (
        Cells.from_mapping(numerator),
        Cells.from_mapping(denominator),
    )

    pairing = pair_periods(
        numerator_cells,
        denominator_cells,
        numerator_by=("donor",),
        paired_keys=paired_keys,
        pooled=pooled,
    )

    expected = _per_key_pairing(
        numerator, denominator, columns=("donor",), paired_keys=paired_keys, pooled=pooled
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
