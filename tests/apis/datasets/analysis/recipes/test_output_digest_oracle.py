"""`output_digest` against a row-wise oracle (`_oracle_digest`) that reads each frame row as
a Python list and writes the whole digest document with one JCS call. The digest names every
analysis output, so the two must give the same bytes on every frame."""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
import pytest
import rfc8785
from dfo_frame_grammar import Frame, unit_cell_to_json, unit_cells, unit_codes
from dfo_frame_grammar.grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
)

from dfo_apis.datasets.analysis.recipes.output_digest import output_digest
from dfo_data_tools.materialise.frames.frame_build import build_frame


def _oracle_without_recipe(unit: object) -> object:
    if not isinstance(unit, Mapping):
        return unit
    if any(part in unit for part in ("numerator", "denominator")):
        return {key: _oracle_without_recipe(value) for key, value in unit.items()}
    return {key: value for key, value in unit.items() if key != "recipe"}


def _oracle_named(stat_var: str, names: Mapping[str, str]) -> str:
    if stat_var.startswith("dcid:"):
        return names.get(stat_var.removeprefix("dcid:"), stat_var)
    return stat_var


def _oracle_digest(frame: Frame, names: Mapping[str, str]) -> str:
    role_columns = frame.columns[1 : frame.columns.index(TIME_PERIOD_COLUMN)]
    table = frame.table
    unit_column = table.column(UNIT_COLUMN)
    codes = unit_codes(unit_column)
    units = [
        None if cell is None else unit_cell_to_json(cell) for cell in unit_cells(unit_column, codes)
    ]
    stat_var_cells = cast("list[str]", table.column(STAT_VAR_COLUMN).to_pylist())
    columns = [
        [_oracle_named(stat_var, names) for stat_var in stat_var_cells],
        *(
            table.column(name).to_pylist()
            for name in (*role_columns, TIME_PERIOD_COLUMN, VALUE_COLUMN)
        ),
    ]
    rows = [
        [*(column[index] for column in columns), units[code]]
        for index, code in enumerate(cast("list[int]", codes.codes.to_pylist()))
    ]
    cells = [[*row[:-1], _oracle_without_recipe(row[-1])] for row in rows]
    document = rfc8785.dumps(
        {
            "digest_version": "out2",
            "columns": [
                STAT_VAR_COLUMN,
                *role_columns,
                TIME_PERIOD_COLUMN,
                VALUE_COLUMN,
                UNIT_COLUMN,
            ],
            "rows": sorted(cells, key=rfc8785.dumps),
        }
    )
    return f"out_{hashlib.sha256(document).hexdigest()[:32]}"


_MINTED = "ops_" + "4b" * 16
_NAMES = {_MINTED: "mv_" + "0" * 32}
_STAT_VARS = [
    "dcid:Amount_FinancialFlow_ODA",
    f"dcid:{_MINTED}",
    "dcid:ops_" + "f" * 32,
    "dcid:Count_Person",
    "dcid:Montant_Aide_Été",
]
_ROLE_CELLS = [
    "country/KEN",
    "country/NGA",
    "Côte d\u2019Ivoire",
    "日本",
    "Ελλάδα",
    "emoji 🌍",
    'a "quoted" \\ cell',
    "line\nbreak\ttab\x01\x1f\x7f",
    "\u2028\u2029",
    "country/KEN ",
]
_PERIODS = ["2020", "2021", "2022", "2018/2022", "2023-01-31", "2023-06"]
_EDGE_FLOATS = [
    0.1,
    1 / 3,
    2.0 / 3,
    3.0,
    100.0,
    1e21,
    9.999999999999999e20,
    1.0000000000000001e21,
    1e-7,
    1.5e-7,
    9.999999999999999e-7,
    1e-6,
    1e-5,
    1.2345e-5,
    0.0001,
    1e15,
    1e16,
    1.2345678901234567e16,
    123456789012345680000.0,
    2.0**53,
    2.0**53 + 2,
    5e-324,
    2.2250738585072014e-308,
    1.7976931348623157e308,
    12345.678,
    104000.0,
]
_REQUEST = {"currency": "EUR", "prices": "constant", "base_year": 2021}
_UNITS: list[object] = [
    "USDollar",
    "Euro",
    "Person",
    _REQUEST,
    {**_REQUEST, "recipe": "fx_oecd_2025_10"},
    {**_REQUEST, "recipe": "fx_oecd_2026_01"},
    {**_REQUEST, "deflation_basis": "donor"},
    {"currency": "USD", "prices": "current"},
    {"numerator": "USDollar", "denominator": "Person"},
    {"numerator": {**_REQUEST, "recipe": "fx_oecd_2025_10"}, "denominator": "Person"},
    {"numerator": _REQUEST, "denominator": {"stat_var": "dcid:Count_Person"}},
    {
        "numerator": {**_REQUEST, "recipe": "a"},
        "denominator": {"currency": "USD", "prices": "current", "recipe": "b"},
    },
]


def _value(rng: random.Random) -> float:
    pick = rng.random()
    if pick < 0.3:
        edge = rng.choice(_EDGE_FLOATS)
        return -edge if rng.random() < 0.3 else edge
    if pick < 0.5:
        return float(rng.randint(-(10**6), 10**6))
    if pick < 0.7:
        return round(rng.uniform(-1e6, 1e6), rng.randint(0, 6))
    value = math.ldexp(rng.random(), rng.randint(-1070, 1020))
    return -value if rng.random() < 0.5 else value


def _frame(seed: int, rows: int, role_keys: Sequence[str]) -> Frame:
    """A frame of `rows` rows drawn with replacement from a built frame a tenth its size, in
    several chunks, with null role cells, null and `-0.0` values, and rows that differ only in
    a facet or a unit's recipe."""
    rng = random.Random(seed)
    distinct = [
        {
            "stat_var": rng.choice(_STAT_VARS),
            **{key: rng.choice(_ROLE_CELLS) for key in role_keys},
            "time_period": rng.choice(_PERIODS),
            "value": _value(rng),
            "unit": rng.choice(_UNITS),
            "provenance": f"p{index}",
        }
        for index in range(max(8, rows // 10))
    ]
    base = build_frame(role_keys=role_keys, rows=distinct).table
    pieces = []
    taken = 0
    while taken < rows:
        size = min(rows - taken, rng.randint(1, max(1, rows // 3)))
        indices = pa.array([rng.randrange(base.num_rows) for _ in range(size)], pa.int64())
        pieces.append(base.take(indices))
        taken += size
    table = pa.concat_tables(pieces)

    def masked(name: str, replacement: pa.Scalar, share: float) -> None:
        nonlocal table
        mask = pa.array([rng.random() < share for _ in range(table.num_rows)], pa.bool_())
        index = table.schema.get_field_index(name)
        column = pc.if_else(mask, replacement, table.column(name))
        table = table.set_column(index, table.schema.field(index), column)

    for key in role_keys:
        masked(key, pa.scalar(None, pa.string()), 0.05)
    masked(VALUE_COLUMN, pa.scalar(None, pa.float64()), 0.02)
    masked(VALUE_COLUMN, pa.scalar(-0.0, pa.float64()), 0.02)
    return Frame.from_table(columns=build_frame(role_keys=role_keys, rows=[]).columns, table=table)


@pytest.mark.parametrize(
    ("seed", "rows", "role_keys"),
    [
        (1, 1, ["destination"]),
        (2, 40, []),
        (3, 600, ["destination", "origin"]),
        (4, 5_000, ["recipient"]),
        # One frame past the size a row-at-a-time sort handles in a second, so the sort and
        # the per-column spellings run over many chunks and many repeated cells.
        (5, 200_000, ["destination", "origin"]),
    ],
)
def test_the_digest_matches_the_row_wise_oracle(seed: int, rows: int, role_keys: list[str]) -> None:
    frame = _frame(seed, rows, role_keys)
    assert frame.table.num_rows == rows

    assert output_digest(frame, _NAMES) == _oracle_digest(frame, _NAMES)


def test_an_empty_frame_matches_the_oracle() -> None:
    frame = build_frame(role_keys=["destination"], rows=[])

    assert output_digest(frame, _NAMES) == _oracle_digest(frame, _NAMES)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_value_jcs_cannot_write_raises_as_the_oracle_does(value: float) -> None:
    frame = _frame(6, 50, ["destination"])
    table = frame.table
    index = table.schema.get_field_index(VALUE_COLUMN)
    values = pc.if_else(
        pa.array([row == 7 for row in range(table.num_rows)]),
        pa.scalar(value, pa.float64()),
        table.column(VALUE_COLUMN),
    )
    broken = Frame.from_table(
        columns=frame.columns, table=table.set_column(index, table.schema.field(index), values)
    )

    with pytest.raises(rfc8785.FloatDomainError):
        _oracle_digest(broken, _NAMES)
    with pytest.raises(rfc8785.FloatDomainError):
        output_digest(broken, _NAMES)
