"""Checks the Arrow groupby fold and sum against the row engines they stand in for."""

from __future__ import annotations

import random
from collections.abc import Callable
from functools import partial, reduce
from operator import add
from typing import Any

import pyarrow as pa
import pytest
from dfo_frame_grammar import UnitCodes, unit_codes

from materialise import groupby_columnar, reshape
from materialise.errors import MaterialisationUsageError
from materialise.frame_build import build_frame
from materialise.groupby_columnar import (
    decode_table,
    fold_groupby_sum_table,
    groupby_sum_table,
    rows_table,
)
from materialise.reshape import (
    ExpectedPopulation,
    GroupbyPlan,
    ReshapePlan,
    apply_reshapes,
    classify_columns,
    decode_columns,
    groupby_sum,
)

_LOOKUP = {
    "dcid:SV_A": {"sector": "health"},
    "dcid:SV_B": {"sector": "health"},
    "dcid:SV_C": {"sector": "water"},
    "dcid:SV_D": {"sector": "health"},
}
_SUMMABLE = frozenset({"stat_var", "stat_var_sector"})
_USD = {"currency": "USD", "prices": "constant", "base_year": 2024}

# One group sums 1e16, 1.0 and -1e16. Left to right that is 0.0 and Python's compensated `sum`
# gives 1.0, so the fold and the whole-table sum must each keep their own order.
_CANCELLING = {"dcid:SV_A": 1e16, "dcid:SV_B": 1.0, "dcid:SV_D": -1e16}


def _row(stat_var: str, recipient: str, year: str, value: float, **cells: object) -> dict:
    return {
        "stat_var": stat_var,
        "recipient": recipient,
        "time_period": year,
        "value": value,
        "unit": _USD,
        "measurementMethod": "Reported",
        **cells,
    }


def _plain_rows() -> list[dict]:
    rows = [
        _row(stat_var, recipient, year, 0.1 * (index + 1) + 1 / 3)
        for index, (stat_var, recipient, year) in enumerate(
            (s, r, y)
            for s in ("dcid:SV_A", "dcid:SV_B", "dcid:SV_C")
            for r in ("country/KEN", "country/TZA", "country/UGA")
            for y in ("2015", "2016")
        )
    ]
    rows += [_row(s, "country/ZMB", "2015", v) for s, v in _CANCELLING.items()]
    return rows


def _table(rows: list[dict]) -> pa.Table:
    table = build_frame(role_keys=("recipient",), rows=rows).table
    decoded, _ = decode_table(table, requests=(("stat_var", "sector"),), lookup=_LOOKUP)
    return decoded


def _population(members: list[tuple[str, str]]) -> ExpectedPopulation:
    return ExpectedPopulation(columns=("stat_var", "stat_var_sector"), members=frozenset(members))


# Every member the plain rows hold. ZMB's group also holds SV_D, which no group expects.
_FULL_POPULATION = _population(
    [("dcid:SV_A", "health"), ("dcid:SV_B", "health"), ("dcid:SV_C", "water")]
)
_POPULATION_WITH_ABSENT = _population([*_FULL_POPULATION.members, ("dcid:SV_E", "water")])


def _twice(table: pa.Table) -> pa.Table:
    return pa.concat_tables([table.slice(0, 1), table.slice(0, 1), table.slice(1)])


def _reversed(table: pa.Table) -> pa.Table:
    return table.take(pa.array(range(table.num_rows - 1, -1, -1)))


_CASES = [
    pytest.param(_plain_rows(), None, {}, id="plain"),
    pytest.param(
        _plain_rows(), None, {"expected_population": _FULL_POPULATION}, id="population-whole"
    ),
    pytest.param(
        _plain_rows(),
        None,
        {"expected_population": _POPULATION_WITH_ABSENT},
        id="absent-member",
    ),
    pytest.param(
        _plain_rows(),
        None,
        {
            "expected_population": _POPULATION_WITH_ABSENT,
            "missing_declared_as_zero": True,
        },
        id="absent-member-reads-zero",
    ),
    pytest.param(
        _plain_rows(),
        None,
        {"expected_population": _population([("dcid:SV_A", "health")])},
        id="undescribed-group",
    ),
    pytest.param(
        [
            *_plain_rows(),
            _row("dcid:SV_A", "country/RWA", "2015", 1.0),
            _row("dcid:SV_B", "country/RWA", "2015", 2.0, measurementMethod="Modelled"),
        ],
        None,
        {},
        id="estimated-total",
    ),
    pytest.param(
        [
            *_plain_rows(),
            _row("dcid:SV_A", "country/RWA", "2015", 1.0),
            _row("dcid:SV_B", "country/RWA", "2015", 2.0, unit="unit/EUR"),
        ],
        None,
        {},
        id="unit-mix",
    ),
    pytest.param(
        [
            *_plain_rows(),
            _row("dcid:SV_A", "country/RWA", "2015", 1.7e308),
            _row("dcid:SV_B", "country/RWA", "2015", 1.7e308),
        ],
        None,
        {},
        id="not-finite",
    ),
    # The value and unit columns sit before the grouping column `stat_var_sector`, and
    # KEN's health total passes its water total, so the value orders KEN's two groups.
    pytest.param(
        [
            _row(s, r, y, 100.0 if s == "dcid:SV_A" else v)
            for s, r, y, v in (
                (row["stat_var"], row["recipient"], row["time_period"], row["value"])
                for row in _plain_rows()
            )
        ],
        None,
        {},
        id="value-before-grouping-column",
    ),
    pytest.param(_plain_rows(), _twice, {}, id="repeated-grain"),
    pytest.param(_plain_rows(), _reversed, {}, id="out-of-order"),
]


def _outcome(call: Callable[[], object]) -> tuple:
    """What a call gives, in comparable form: its rows, or its refusal's type, precondition
    and arguments."""
    try:
        result = call()
    except Exception as error:
        return ("raised", type(error), getattr(error, "precondition", None), error.args)
    table = getattr(result, "table", result)
    violation = getattr(result, "violation", None)
    if violation is not None:
        return (
            "violation",
            type(violation),
            getattr(violation, "precondition", None),
            violation.args,
        )
    return ("table", rows_table(table))


def _summed_in_row_order(table: reshape.Table, **arguments: Any) -> reshape.Table:
    """`groupby_sum` over `table` with each group's values added left to right from `0.0`, as
    the fold adds them, where `groupby_sum` itself compensates rounding (`_CANCELLING`)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reshape, "sum", lambda values: reduce(add, values, 0.0), raising=False)
        return groupby_sum(table, **arguments)


@pytest.mark.parametrize(("rows", "rearrange", "options"), _CASES)
def test_the_arrow_fold_gives_groupby_sum_s_outcome(monkeypatch, rows, rearrange, options):
    """The Arrow fold gives `groupby_sum`'s outcome summed in row order, and converts to Python
    no row, only the distinct cells of the one column a refusal names. Rows out of grain order
    raise `MaterialisationUsageError`."""
    table = _table(rows)
    if rearrange is not None:
        table = rearrange(table)
    arguments = {
        "axis": "stat_var",
        "classification": classify_columns(tuple(table.column_names)),
        "summable_axes": _SUMMABLE,
        **options,
    }
    converted: list[pa.Table] = []
    real_rows = groupby_columnar.canonical_frame_rows
    monkeypatch.setattr(
        groupby_columnar,
        "canonical_frame_rows",
        lambda arrow_table: converted.append(arrow_table) or real_rows(arrow_table),
    )

    def arrow_fold():
        try:
            return fold_groupby_sum_table(table, **arguments)
        finally:
            monkeypatch.undo()

    arrow = _summed_or_refused(arrow_fold)

    assert all(len(cells.column_names) == 1 for cells in converted)
    if rearrange is _reversed:
        assert arrow[1] is MaterialisationUsageError
    else:
        assert arrow == _summed_or_refused(
            partial(_summed_in_row_order, rows_table(table), **arguments)
        )


# The cells a generated frame draws from: each row holds the frame's own method, unit and
# provenance, and one row in `mix` draws another. `Estimated` and `Modelled` are the estimated
# methods (`method_status.method_status_classes`); a group holding one beside one other method
# sums to a total carrying it, and any other mix refuses.
_METHODS = ("Reported", None, "Estimated", "Modelled", "Survey")
_UNITS = (_USD, {**_USD, "base_year": 2023})
_PROVENANCES = ("OECD_DAC2A", "OECD_CRS")
_RECIPIENTS = ("country/KEN", "country/TZA", "country/UGA", "country/RWA")
_YEARS = ("2015", "2016", "2017")
_POPULATIONS = (
    {},
    {},
    {},
    {"expected_population": _FULL_POPULATION},
    {"expected_population": _POPULATION_WITH_ABSENT},
    {"expected_population": _POPULATION_WITH_ABSENT, "missing_declared_as_zero": True},
    {"expected_population": _population([("dcid:SV_A", "health"), ("dcid:SV_B", "health")])},
)


def _drawn(rng: random.Random, cells: tuple, *, mix: float) -> object:
    """`cells[0]`, or with chance `mix` any of `cells`."""
    return rng.choice(cells) if rng.random() < mix else cells[0]


def _swap_two(table: pa.Table, rng: random.Random) -> pa.Table:
    """`table` with one pair of neighbouring rows swapped, out of grain order."""
    first = rng.randrange(table.num_rows - 1)
    order = list(range(table.num_rows))
    order[first], order[first + 1] = order[first + 1], order[first]
    return table.take(pa.array(order))


def _generated_frame(seed: int) -> tuple[pa.Table, dict, bool]:
    """A decoded frame of up to 48 rows over `_LOOKUP`'s StatVars, its facet cells drawn from
    `_METHODS`, `_UNITS` and `_PROVENANCES` (`_drawn`), and the fold's options. Values are quarters, so
    every order of summing a group gives the same total. One frame in four holds a group
    whose total overflows, one in ten repeats a row and one in ten swaps two rows, which the
    third result tells."""
    rng = random.Random(seed)
    base = rng.choice(_METHODS[:2])
    methods = (base, base, "Estimated", "Estimated", "Modelled", "Survey", *_METHODS[:2])
    mix = rng.choice((0.0, 0.05, 0.2))
    rows = [
        _row(
            stat_var,
            recipient,
            year,
            rng.randint(-400, 400) / 4,
            measurementMethod=_drawn(rng, methods, mix=mix),
            unit=_drawn(rng, _UNITS, mix=mix / 8),
            provenance=_drawn(rng, _PROVENANCES, mix=mix / 8),
        )
        for stat_var in _LOOKUP
        for recipient in _RECIPIENTS
        for year in _YEARS
        if rng.random() < 0.7
    ]
    if rng.random() < 1 / 4:
        recipient, year = rng.choice(_RECIPIENTS), rng.choice(_YEARS)
        rows = [
            {**row, "value": 1.7e308}
            if (row["recipient"], row["time_period"]) == (recipient, year)
            else row
            for row in rows
        ]
    table = _table(rows)
    draw = rng.random()
    swapped = 0.1 <= draw < 0.2 and table.num_rows > 1
    if draw < 0.1:
        table = _twice(table)
    elif swapped:
        table = _swap_two(table, rng)
    return table, rng.choice(_POPULATIONS), swapped


def _summed_or_refused(call: Callable[[], object]) -> tuple:
    """`_outcome` with a raised refusal and a returned violation alike."""
    outcome = _outcome(call)
    return ("refused", *outcome[1:]) if outcome[0] in ("raised", "violation") else outcome


def test_the_arrow_fold_gives_groupby_sum_s_outcome_on_generated_frames():
    """Over 300 generated frames whose groups mix methods, units and provenances, the Arrow
    fold gives `groupby_sum`'s outcome, and raises `MaterialisationUsageError` for each frame
    whose rows leave grain order. The frames cover every outcome. Two engines over 300 frames
    take about two seconds."""
    seen: set[str] = set()
    for seed in range(300):
        table, options, swapped = _generated_frame(seed)
        arguments = {
            "axis": "stat_var",
            "classification": classify_columns(tuple(table.column_names)),
            "summable_axes": _SUMMABLE,
            **options,
        }

        arrow = _summed_or_refused(partial(fold_groupby_sum_table, table, **arguments))

        if swapped:
            assert arrow[1] is MaterialisationUsageError, seed
            seen.add("out of order")
            continue
        whole = _summed_or_refused(partial(groupby_sum, rows_table(table), **arguments))
        assert arrow == whole, seed
        if arrow[0] == "refused":
            seen.add(arrow[2] or arrow[1].__name__)
        else:
            seen.add("estimated total" if _mixes_methods(table) else "summed")

    assert seen >= {
        "summed",
        "estimated total",
        "facet_homogeneity",
        "missing_members",
        "unique_input_grain",
        "finite_total",
        "out of order",
        "ValueError",
    }


def _mixes_methods(table: pa.Table) -> bool:
    """Whether a group the fold over `stat_var` sums holds two `measurementMethod`s."""
    methods: dict[tuple, set[object]] = {}
    for row in table.to_pylist():
        key = (row["recipient"], row["time_period"], row["stat_var_sector"])
        methods.setdefault(key, set()).add(row["measurementMethod"])
    return any(len(cells) > 1 for cells in methods.values())


@pytest.mark.parametrize(("rows", "rearrange", "options"), _CASES)
def test_the_arrow_sum_gives_groupby_sum_s_outcome(rows, rearrange, options):
    """The second axis of a collapse, `stat_var_sector`, summed over the first fold's groups."""
    table = _table(rows)
    if rearrange is not None:
        table = rearrange(table)
    population = options.get("expected_population")
    arguments = {
        "axis": "stat_var_sector",
        "summable_axes": _SUMMABLE,
        "missing_declared_as_zero": options.get("missing_declared_as_zero", False),
        "expected_population": (
            None
            if population is None
            else ExpectedPopulation(
                columns=("stat_var_sector",),
                members=frozenset((sector,) for _sv, sector in population.members),
            )
        ),
    }
    without_stat_var = table.drop_columns(["stat_var"])

    arrow = _outcome(lambda: groupby_sum_table(without_stat_var, **arguments))
    rows_sum = _outcome(
        lambda: apply_reshapes(
            rows_table(without_stat_var), plan=ReshapePlan(groupby=GroupbyPlan(**arguments))
        )[0]
    )

    assert arrow == rows_sum


def test_each_engine_keeps_its_own_summation_order():
    """The fold adds left to right and the whole-table sum compensates, as the row engines do.
    The cancelling group tells them apart."""
    table = _table([_row(s, "country/ZMB", "2015", v) for s, v in _CANCELLING.items()])

    folded = fold_groupby_sum_table(
        table,
        axis="stat_var",
        classification=classify_columns(tuple(table.column_names)),
        summable_axes=_SUMMABLE,
    ).table
    summed = groupby_sum_table(
        table.drop_columns(["stat_var", "stat_var_sector"]).append_column(
            "stat_var_sector", pa.array(["health", "water", "food"])
        ),
        axis="stat_var_sector",
        summable_axes=_SUMMABLE,
    )

    assert isinstance(folded, pa.Table)
    assert isinstance(summed, pa.Table)
    assert folded.column("value").to_pylist() == [0.0]
    assert summed.column("value").to_pylist() == [1.0]


def test_a_plain_fold_reads_no_row_as_python(monkeypatch):
    """A fold with no refusal converts no row to Python objects."""
    table = _table(_plain_rows())
    converted: list[pa.Table] = []
    real_rows = groupby_columnar.canonical_frame_rows
    monkeypatch.setattr(
        groupby_columnar,
        "canonical_frame_rows",
        lambda arrow_table: converted.append(arrow_table) or real_rows(arrow_table),
    )

    outcome = fold_groupby_sum_table(
        table,
        axis="stat_var",
        classification=classify_columns(tuple(table.column_names)),
        summable_axes=_SUMMABLE,
    )

    assert isinstance(outcome.table, pa.Table)
    # (recipient, year, sector) groups: 3 x 2 x 2, and ZMB's one.
    assert outcome.table.num_rows == 3 * 2 * 2 + 1
    assert converted == []


def test_decode_table_gives_decode_columns_cells_and_warnings():
    rows = [*_plain_rows(), _row("dcid:SV_Z", "country/KEN", "2015", 4.0)]
    table = build_frame(role_keys=("recipient",), rows=rows).table
    requests = (("stat_var", "sector"),)

    decoded, warnings = decode_table(table, requests=requests, lookup=_LOOKUP)

    assert (rows_table(decoded), warnings) == decode_columns(
        rows_table(table), requests=requests, lookup=_LOOKUP
    )
    assert [warning["code"] for warning in warnings] == ["enrichment_unavailable"]


@pytest.mark.parametrize(
    ("cells", "one_each"),
    [
        pytest.param(pa.array([None, None, "a"], pa.string()), True, id="null-repeated"),
        pytest.param(pa.array(["a", "a", "b"]), True, id="repeated"),
        pytest.param(pa.array(["a", "b", "b"]), False, id="distinct"),
        pytest.param(pa.array([None, "a", "a"], pa.string()), False, id="null-and-value"),
        pytest.param(pa.nulls(3), True, id="null-column"),
        pytest.param(pa.array([_USD, _USD, None]), True, id="struct-repeated"),
        pytest.param(pa.array([_USD, None, None]), False, id="struct-null-and-value"),
        pytest.param(
            pa.array([_USD, {**_USD, "base_year": 2023}, None]), False, id="struct-distinct"
        ),
    ],
)
def test_one_cell_per_group_counts_a_null_as_one_value(cells, one_each):
    """The first two rows share a group; the third is alone. Each column of a table is
    counted alone and all of them in one pass."""
    groups = groupby_columnar._codes(pa.table({"g": ["x", "x", "y"]}), ["g"])
    table = pa.table({"same": pa.array(["s", "s", "t"]), "cells": cells})

    assert _one_cell_per_group(table, [1], groups) is one_each
    assert _one_cell_per_group(table, [0, 1], groups) is one_each
    assert _one_cell_per_group(table, [0], groups) is True


def _one_cell_per_group(table: pa.Table, positions: list[int], groups: UnitCodes) -> bool:
    """Whether `_distinct_per_group` counts one cell in every group of every column."""
    return all(
        max(count.to_pylist()) <= 1
        for count in groupby_columnar._distinct_per_group(table, positions, groups)
    )


def _pair_count_check(table: pa.Table, positions: list[int], groups: UnitCodes) -> bool:
    """The check `_distinct_per_group` replaced: per column, more distinct (group, cell) pairs
    than groups means some group holds two cells."""
    for position in positions:
        cell_codes = unit_codes(table.column(position)).codes
        pairs = unit_codes(
            pa.StructArray.from_arrays([groups.codes, cell_codes], names=["group", "cell"])
        )
        if pairs.count > groups.count:
            return False
    return True


# Rows 0-1 form group x and rows 2-3 group y.
_CELL_COLUMNS = [
    pytest.param(pa.array([1, 1, 2, 2], pa.int64()), id="int64-one-each"),
    pytest.param(pa.array([1, 2, 3, 3], pa.int64()), id="int64-two"),
    pytest.param(pa.array([None, None, 3, 3], pa.int64()), id="int64-null-pair"),
    pytest.param(pa.array([-0.0, 0.0, 1.0, 1.0]), id="float64-signed-zeros"),
    pytest.param(pa.array([float("nan"), float("nan"), 1.0, 1.0]), id="float64-nan-pair"),
    pytest.param(pa.array([float("nan"), 1.0, None, None]), id="float64-nan-and-value"),
    pytest.param(pa.array(["a", "a", "b", "b"], pa.large_string()), id="large-string-one-each"),
    pytest.param(pa.array(["a", None, "b", "b"], pa.large_string()), id="large-string-null"),
    pytest.param(pa.array(["a", "a", "b", "c"]).dictionary_encode(), id="dictionary-two"),
    pytest.param(pa.array(["a", "a", "b", "b"]).dictionary_encode(), id="dictionary-one-each"),
    pytest.param(pa.chunked_array([["a", "a", "b"], ["b"]]), id="chunked-one-each"),
    pytest.param(pa.chunked_array([["a", "a", "b"], ["c"]]), id="chunked-split-group"),
    pytest.param(pa.chunked_array([[1.0], [2.0, 3.0, 3.0]]), id="chunked-float-two"),
]


@pytest.mark.parametrize("cells", _CELL_COLUMNS)
def test_one_cell_per_group_answers_as_the_pair_count_did(cells):
    groups = groupby_columnar._codes(pa.table({"g": ["x", "x", "y", "y"]}), ["g"])
    table = pa.table({"cells": cells, "same": ["s", "s", "t", "t"]})

    for positions in ([0], [0, 1]):
        assert _one_cell_per_group(table, positions, groups) is _pair_count_check(
            table, positions, groups
        )
