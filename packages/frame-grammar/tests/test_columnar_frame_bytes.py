"""`stream_canonical_frame_bytes` serialises a column at a time; these tests
hold it to the per-row serialisation in `tests.per_row_reference`, which
calls `rfc8785.dumps` once per row.

Each differential case compares the bytes both streams yield, then the
error each raises, so a refused input must also yield the same rows before
its refusal. The `value` rules have absolute expectations from RFC 8785
Appendix B and a seeded corpus of float64 bit patterns compared with
`rfc8785.dumps` value by value. `DFO_FRAME_FLOAT_SAMPLE` sets the corpus's
random bit patterns (100,000 by default, about 0.3 s).
"""

from __future__ import annotations

import array
import hashlib
import math
import os
import random
import struct
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import pyarrow as pa
import pytest
import rfc8785

from dfo_frame_grammar import frame as frame_module
from dfo_frame_grammar import grammar
from dfo_frame_grammar.content_version import stream_frame_sha256
from dfo_frame_grammar.frame import (
    Frame,
    stream_canonical_frame_bytes,
    widen_frame_table,
)
from dfo_frame_grammar.grammar import FrameError
from tests.per_row_reference import reference_stream_bytes

_ROLE_KEYS = ("provider", "recipient")
_SLICE_SIZES = [1, 2, 7, frame_module.CANONICAL_SLICE_ROWS]


def _outcome(
    stream: Callable[[Iterable[Frame]], Iterator[bytes]], chunks: list[Frame]
) -> tuple[bytes, Exception | None]:
    pieces: list[bytes] = []
    try:
        pieces.extend(stream(chunks))
    except (FrameError, rfc8785.CanonicalizationError, UnicodeDecodeError) as error:
        return b"".join(pieces), error
    return b"".join(pieces), None


def _assert_matches_reference(chunks: list[Frame]) -> Exception | None:
    """Assert both streams yield the same bytes and raise alike; return the
    reference's error."""
    expected, expected_error = _outcome(reference_stream_bytes, chunks)
    actual, actual_error = _outcome(stream_canonical_frame_bytes, chunks)
    assert actual == expected
    assert type(actual_error) is type(expected_error)
    if isinstance(expected_error, FrameError):
        assert isinstance(actual_error, FrameError)
        assert actual_error.category == expected_error.category
    if expected_error is None:
        assert stream_frame_sha256(chunks) == hashlib.sha256(expected).hexdigest()
    return expected_error


def _row(index: int, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "stat_var": "dcid:MalariaGrantDisbursements",
        "provider": "country/FRA",
        "recipient": f"country/R{index:05d}",
        "time_period": "2015",
        "value": float(index),
    }
    row.update(overrides)
    return row


def _frame(rows: list[dict[str, object]]) -> Frame:
    return Frame.build(role_keys=_ROLE_KEYS, rows=rows)


def _replace(frame: Frame, column: str, cells: pa.Array) -> Frame:
    """`frame` with `column`'s cells replaced, wrapped by `Frame.from_table`,
    which trusts cells `Frame.build` would normalise or refuse."""
    position = frame.columns.index(column)
    table = frame.table.set_column(position, frame.table.schema.field(position), cells)
    return Frame.from_table(columns=frame.columns, table=table)


def _with_values(values: list[float | None]) -> Frame:
    frame = _frame([_row(index) for index in range(len(values))])
    return _replace(frame, grammar.VALUE_COLUMN, pa.array(values, pa.float64()))


def _chunks(frame: Frame, sizes: list[int], *, recipe_every: int = 0) -> list[Frame]:
    """`frame` cut into chunks of `sizes` rows; with `recipe_every`, every
    such chunk takes the recipe unit layout."""
    chunks, start = [], 0
    for index, size in enumerate(sizes):
        recipe = bool(recipe_every) and index % recipe_every == recipe_every - 1
        table = widen_frame_table(frame.table.slice(start, size), recipe=recipe)
        chunks.append(Frame(columns=frame.columns, table=table))
        start += size
    assert start == frame.num_rows
    return chunks


# RFC 8785 Appendix B: IEEE 754 bit pattern and the JCS text.
_APPENDIX_B = [
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),
    ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
]
_NON_FINITE = ["7fffffffffffffff", "7ff0000000000000", "fff0000000000000"]


def _double(bits: str) -> float:
    return struct.unpack(">d", bytes.fromhex(bits))[0]


def _value_bytes(values: list[float | None]) -> list[bytes]:
    cells, refusal = frame_module._cell_bytes(
        pa.chunked_array([pa.array(values, pa.float64())]), unit=False
    )
    assert refusal is None
    return cells.to_pylist()


class TestValueCells:
    @pytest.mark.parametrize(("bits", "text"), _APPENDIX_B)
    def test_appendix_b(self, bits: str, text: str) -> None:
        assert _value_bytes([_double(bits)]) == [text.encode()]

    def test_appendix_b_values_stream_as_the_reference(self) -> None:
        frame = _with_values([_double(bits) for bits, _ in _APPENDIX_B])
        assert _assert_matches_reference([frame]) is None

    @pytest.mark.parametrize("bits", _NON_FINITE)
    @pytest.mark.parametrize("position", [0, 3])
    def test_non_finite_refuses_after_the_rows_before_it(
        self, bits: str, position: int
    ) -> None:
        values: list[float | None] = [1.5, 2.5, 3.5, 4.5, 5.5]
        values[position] = _double(bits)
        error = _assert_matches_reference([_with_values(values)])
        assert isinstance(error, rfc8785.FloatDomainError)

    def test_null_value_cells_are_null(self) -> None:
        assert _value_bytes([None, 1.0, None]) == [b"null", b"1", b"null"]

    def test_threshold_neighbours_match_rfc8785(self) -> None:
        values = _threshold_values()
        assert _value_bytes(values) == [rfc8785.dumps(value) for value in values]

    def test_threshold_neighbours_stream_as_the_reference(self) -> None:
        assert _assert_matches_reference([_with_values(_threshold_values())]) is None

    def test_seeded_bit_patterns_match_rfc8785(self) -> None:
        values = _seeded_values(int(os.environ.get("DFO_FRAME_FLOAT_SAMPLE", "100000")))
        size = frame_module.CANONICAL_SLICE_ROWS
        for start in range(0, len(values), size):
            chunk = values[start : start + size]
            assert _value_bytes(chunk) == [rfc8785.dumps(value) for value in chunk]

    def test_the_legacy_repr_style_takes_rfc8785_for_every_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(frame_module, "_SHORT_FLOAT_REPR", False)
        values = _threshold_values()
        assert _value_bytes(values) == [rfc8785.dumps(value) for value in values]


def _threshold_values() -> list[float]:
    """One ulp either side of each layout threshold, the thresholds
    themselves, signed zeros, the extremes, and doubles near 2**53."""
    values = [
        0.0,
        -0.0,
        5e-324,
        1.7976931348623157e308,
        2.0**53 - 1,
        2.0**53,
        2.0**53 + 2,
        1e23,
        0.1 + 0.2,
        12.0,
    ]
    for threshold in (1e-7, 1e-6, 1e-4, 1e16, 1e21):
        values += [
            math.nextafter(threshold, 0.0),
            threshold,
            math.nextafter(threshold, math.inf),
        ]
    return values + [-value for value in values]


def _seeded_values(count: int) -> list[float]:
    """`count` random 64-bit patterns, finite ones only, then a quarter as
    many log-uniform magnitudes from 1e-8 to 1e23 and as many integral
    values, both of either sign, so the repr range holds a share of the
    corpus that random bit patterns alone give it rarely."""
    rng = random.Random(20261129)
    bits = array.array("d", rng.randbytes(8 * count))
    values = [value for value in bits if math.isfinite(value)]
    for _ in range(count // 4):
        sign = rng.choice((-1.0, 1.0))
        values.append(sign * 10 ** rng.uniform(-8, 23))
        values.append(float(rng.randint(-(2**60), 2**60)))
    return values


_STRINGS = [
    *(f"country/c{chr(code)}" for code in range(0x20)),
    'country/"',
    "country/\\",
    "country//",
    "country/\x7f",
    "country/\u2028",
    "country/\uffff",
    "country/\U0001f600",
    "country/a,b",
    "country/[x]",
    "country/\u00e9",
]


class TestStringCells:
    def test_escapes_and_separators_stream_as_the_reference(self) -> None:
        rows = [
            _row(0, recipient=text, reporting_organisation=text, provenance=text)
            for text in _STRINGS
        ]
        assert _assert_matches_reference([_frame(rows)]) is None

    def test_a_decomposed_cell_keeps_its_bytes(self) -> None:
        # `Frame.build` composes NFC; `Frame.from_table` trusts the cell, so
        # the decomposed spelling reaches the bytes as stored.
        frame = _frame([_row(0, reporting_organisation="org/\u00e9")])
        decomposed = _replace(
            frame,
            grammar.REPORTING_ORGANISATION_COLUMN,
            pa.array(["org/e\u0301"], pa.string()),
        )
        assert _assert_matches_reference([decomposed]) is None
        assert "org/e\u0301".encode() in b"".join(
            stream_canonical_frame_bytes([decomposed])
        )

    def test_invalid_utf8_refuses_alike(self) -> None:
        # An encoded lone surrogate: Arrow stores the bytes, Python refuses
        # to decode them.
        cell = pa.Array.from_buffers(
            pa.string(),
            1,
            [
                None,
                pa.py_buffer(array.array("i", [0, 3]).tobytes()),
                pa.py_buffer(b"\xed\xa0\x80"),
            ],
        )
        frame = _replace(
            _frame([_row(0, provenance="p")]), "provenance", pa.chunked_array([cell])
        )
        assert isinstance(_assert_matches_reference([frame]), UnicodeDecodeError)

    def test_null_cells_stream_as_the_reference(self) -> None:
        frame = _frame(
            [_row(0), _row(1, provenance="p"), _row(2, reporting_organisation="o")]
        )
        null_grain = _replace(
            frame, grammar.STAT_VAR_COLUMN, pa.array([None, "dcid:A", "dcid:A"])
        )
        assert _assert_matches_reference([frame]) is None
        assert _assert_matches_reference([null_grain]) is None

    def test_each_distinct_cell_is_serialised_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = [
            _row(index // 2, stat_var=f"dcid:Var{index % 2}", unit="USDollar")
            for index in range(2_000)
        ]
        frame = _frame(rows)
        calls = 0
        dumps = rfc8785.dumps

        def counting(value: Any) -> bytes:
            nonlocal calls
            calls += 1
            return dumps(value)

        monkeypatch.setattr(frame_module.rfc8785, "dumps", counting)
        list(
            frame_module._stream_rows(
                frame, None, slice_rows=frame_module.CANONICAL_SLICE_ROWS
            )
        )
        # stat_var 2, provider 1, recipient 1,000, time_period 1, unit 1,
        # and one null each for measurementMethod and provenance. Values
        # take `repr`, and `status` is the constant `null`.
        assert calls == 2 + 1 + 1_000 + 1 + 1 + 1 + 1


_UNITS: list[object] = [
    None,
    "USDollar",
    {"currency": "USD", "prices": "current"},
    {"currency": "EUR", "prices": "constant", "base_year": 2020},
    {"currency": "EUR", "prices": "current", "recipe": "recipe/eur"},
    {
        "currency": "EUR",
        "prices": "constant",
        "base_year": 2021,
        "recipe": "recipe/eur",
        "deflation_basis": "donor",
    },
    {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
    {"numerator": {"currency": "USD", "prices": "current"}, "denominator": "Person"},
]


def _mixed_frame(count: int) -> Frame:
    rows = []
    for index in range(count):
        row = _row(index, value=[0.1, -5.5, 12.0, 1e21, 1e-7, 0.0][index % 6])
        if (unit := _UNITS[index % len(_UNITS)]) is not None:
            row["unit"] = unit
        if index % 3:
            row["measurementMethod"] = _STRINGS[index % len(_STRINGS)]
        rows.append(row)
    return _frame(rows)


class TestShapes:
    @pytest.mark.parametrize("slice_rows", _SLICE_SIZES)
    def test_both_unit_layouts_across_chunks_and_slices(
        self, monkeypatch: pytest.MonkeyPatch, slice_rows: int
    ) -> None:
        monkeypatch.setattr(frame_module, "CANONICAL_SLICE_ROWS", slice_rows)
        frame = _mixed_frame(40)
        assert _assert_matches_reference([frame]) is None
        for recipe_every in (1, 2):
            chunks = _chunks(frame, [1, 12, 0, 20, 7], recipe_every=recipe_every)
            assert _assert_matches_reference(chunks) is None

    def test_units_without_recipe_in_the_narrow_layout(self) -> None:
        frame = _frame(
            [
                _row(index, unit=unit)
                for index, unit in enumerate(_UNITS[:4] + _UNITS[6:])
            ]
        )
        assert (
            frame.table.schema.field("unit").type
            != widen_frame_table(frame.table, recipe=True).schema.field("unit").type
        )
        assert _assert_matches_reference([frame]) is None

    @pytest.mark.parametrize("count", [0, 1, 6, 7, 8, 15, 50])
    def test_row_counts_around_the_slice_size(
        self, monkeypatch: pytest.MonkeyPatch, count: int
    ) -> None:
        # 50 rows hold more distinct recipients than a 7-row slice.
        monkeypatch.setattr(frame_module, "CANONICAL_SLICE_ROWS", 7)
        frame = _mixed_frame(count)
        assert _assert_matches_reference([frame]) is None
        assert (
            _assert_matches_reference(_chunks(frame, [count // 2, count - count // 2]))
            is None
        )

    @pytest.mark.parametrize("delta", [-1, 0, 1])
    def test_row_counts_around_the_shipped_slice_size(self, delta: int) -> None:
        frame = _frame(
            [_row(index) for index in range(frame_module.CANONICAL_SLICE_ROWS + delta)]
        )
        assert _assert_matches_reference([frame]) is None

    def test_a_slice_of_a_larger_table(self) -> None:
        # Chunks whose arrays start at a non-zero offset, the `unit` struct's
        # children included.
        frame = _mixed_frame(40)
        inner = Frame(columns=frame.columns, table=frame.table.slice(5, 30))
        assert inner.table.column("unit").chunks[0].offset == 5
        assert _assert_matches_reference([inner]) is None
        assert _assert_matches_reference(_chunks(inner, [3, 0, 27])) is None


def _swap(frame: Frame, first: int, second: int) -> Frame:
    order = list(range(frame.num_rows))
    order[first], order[second] = order[second], order[first]
    return Frame(columns=frame.columns, table=frame.table.take(pa.array(order)))


def _duplicate(frame: Frame, row: int) -> Frame:
    order = [*range(row + 1), *range(row, frame.num_rows)]
    return Frame(columns=frame.columns, table=frame.table.take(pa.array(order)))


class TestRefusals:
    @pytest.mark.parametrize("slice_rows", [3, 7, frame_module.CANONICAL_SLICE_ROWS])
    @pytest.mark.parametrize("row", [1, 6, 7, 8])
    @pytest.mark.parametrize(
        "fault", [_swap, _duplicate], ids=["disorder", "duplicate"]
    )
    def test_order_refusals_inside_and_across_slices(
        self,
        monkeypatch: pytest.MonkeyPatch,
        slice_rows: int,
        row: int,
        fault: Callable[..., Frame],
    ) -> None:
        monkeypatch.setattr(frame_module, "CANONICAL_SLICE_ROWS", slice_rows)
        frame = _mixed_frame(12)
        broken = (
            _swap(frame, row - 1, row) if fault is _swap else _duplicate(frame, row)
        )
        error = _assert_matches_reference([broken])
        assert isinstance(error, FrameError)
        assert error.category == "row_key_not_increasing"

    @pytest.mark.parametrize("slice_rows", [1, 4, frame_module.CANONICAL_SLICE_ROWS])
    @pytest.mark.parametrize(
        "repeat_last", [False, True], ids=["disorder", "duplicate"]
    )
    def test_order_refusals_across_chunks(
        self, monkeypatch: pytest.MonkeyPatch, slice_rows: int, repeat_last: bool
    ) -> None:
        monkeypatch.setattr(frame_module, "CANONICAL_SLICE_ROWS", slice_rows)
        frame = _mixed_frame(12)
        table = frame.table
        first = Frame(columns=frame.columns, table=table.slice(0, 6))
        tail = table.slice(5, 1) if repeat_last else table.slice(0, 1)
        later = Frame(
            columns=frame.columns, table=pa.concat_tables([tail, table.slice(6)])
        )
        error = _assert_matches_reference([first, later])
        assert isinstance(error, FrameError)
        assert error.category == "row_key_not_increasing"

    @pytest.mark.parametrize("disordered", [False, True])
    def test_column_mismatch_after_buffered_rows(self, disordered: bool) -> None:
        frame = _mixed_frame(5)
        first = _swap(frame, 2, 3) if disordered else frame
        other = Frame.build(
            role_keys=("provider",),
            rows=[
                {
                    "stat_var": "dcid:V",
                    "provider": "p",
                    "time_period": "2020",
                    "value": 1,
                }
            ],
        )
        error = _assert_matches_reference([first, other])
        assert isinstance(error, FrameError)
        expected = "row_key_not_increasing" if disordered else "column_mismatch"
        assert error.category == expected

    def test_no_chunks(self) -> None:
        error = _assert_matches_reference([])
        assert isinstance(error, FrameError)
        assert error.category == "schema_violation"

    def test_a_non_canonical_column_type_refuses_alike(self) -> None:
        # The `Frame` constructor checks no schema; the stream refuses one
        # outside `canonical_frame_schema` before it reads a cell.
        frame = _frame([_row(index) for index in range(3)])
        position = frame.columns.index(grammar.VALUE_COLUMN)
        table = frame.table.set_column(
            position, grammar.VALUE_COLUMN, pa.array([1, 2, 3], pa.int64())
        )
        error = _assert_matches_reference([Frame(columns=frame.columns, table=table)])
        assert isinstance(error, FrameError)
        assert error.category == "schema_violation"

    def test_a_unit_outside_its_forms_refuses_alike(self) -> None:
        frame = _frame([_row(0, unit="USDollar"), _row(1, unit="USDollar")])
        unit = frame.table.column("unit").combine_chunks()
        both = pa.StructArray.from_arrays(
            [
                pa.array(["USDollar", "USDollar"]),
                unit.field("request"),
                pa.array(['"x"', '"x"']),
            ],
            fields=list(unit.type),
        )
        error = _assert_matches_reference([_replace(frame, "unit", both)])
        assert isinstance(error, FrameError)
