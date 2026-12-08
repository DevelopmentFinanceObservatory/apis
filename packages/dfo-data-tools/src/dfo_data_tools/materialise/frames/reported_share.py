"""How much of a partial year a frame's source has reported, against the year before it.

A read records the share of its source's partial year reported so far on the frame's
`held_back` run and, when its window opts in to the year, on its `incomplete_after` entry
(`dfo_apis.datasets.wire.models.manifest.DatasetsReportedShare`). The mint folds the rows it read of that year
and the year before, unconverted and before its window and exclusion filters
(`fold_observations`), into `YearTotals` per `(provenance, stat_var)` pair and calendar year:

- `value` basis: the summed value at the year divided by the summed value at the year before,
  Use `dfo_analysis_engine.vocabulary.sums.summed_total` over all applicable groups, reads and pairs.
  Round each total once.
  The result is 0 or greater, and can exceed 1 when the year exceeds the year before. A
  non-positive prior total or a negative current total (net flows can be) has no share. This
  basis applies when each folded row has one currency unit with no denominator, so its values
  add (`dfo_spec_kit.units.parse_unit` reads `Money` or `UnpricedMoney`) without mixing currencies.
- `series` basis: the number of distinct `(provenance, stat_var, unit, roles)` groups in the
  year divided by the number in the year before, for other rows.

The grouping key is each row's `stat_var`, provenance, unit and role cells; `measurementMethod`
  is excluded. An estimate that continues a reported row counts once. Projection rows
  (`member_folds.is_projection`) are excluded because they have no reported value. Only annual
  periods count, so a finer-grained frame has no share. A pair whose rows exceed the mint's
  ceiling (`YearTotals.capped`) also has no share.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import (
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    VALUE_COLUMN,
    UnitRequest,
    array_kernel,
    unit_cells,
    unit_codes,
)
from dfo_spec_kit.units import Money, UnpricedMoney, parse_unit

from dfo_analysis_engine.vocabulary.sums import ExactTotal
from dfo_data_tools.datacommons.sdmx.results import VALUE_COLUMN as RAW_VALUE_COLUMN
from dfo_data_tools.indexes.source_facts.held_back import source_of
from dfo_data_tools.indexes.source_facts.member_folds import is_projection
from dfo_data_tools.materialise.frames.columnar import (
    distinct_combinations,
    grouped_in_row_order,
    observed_values,
    row_positions,
)
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

__all__ = [
    "Basis",
    "FoldTooLargeError",
    "ReportedShareFigure",
    "YearTotals",
    "YearTotalsFold",
    "fold_observations",
    "reported_share",
]

type Basis = Literal["value", "series"]

type Pair = tuple[str | None, str]
"""A row's `provenance` cell and its `stat_var` cell."""

_METHOD_COLUMN: Final = "measurementMethod"
_RAW_PROVENANCE_COLUMN: Final = "provenance"
_RAW_UNIT_COLUMN: Final = "unit"
_RAW_TIME_PERIOD_COLUMN: Final = "TIME_PERIOD"
_STATUS_COLUMN: Final = "status"
_NOT_SERIES: Final = frozenset({TIME_PERIOD_COLUMN, VALUE_COLUMN, _METHOD_COLUMN, _STATUS_COLUMN})
_YEAR: Final = re.compile(r"^\d{4}$")
_MAX_FOLD_ROWS: Final = 1 << 36
"""The most table rows one `YearTotalsFold.add` may fold: `_exact_totals` sums 27-bit halves
in int64, which stays exact below this many rows in a table, so below it in any group."""


class FoldTooLargeError(ValueError):
    """A table past `_MAX_FOLD_ROWS` rows, whose sums may exceed int64 capacity."""

    def __init__(self, rows: int) -> None:
        super().__init__(
            f"a table of {rows} rows is past the {_MAX_FOLD_ROWS} the fold sums exactly"
        )
        self.rows = rows


@dataclass(frozen=True, slots=True)
class ReportedShareFigure:
    """A partial year's reported share (`dfo_apis.datasets.wire.models.manifest.DatasetsReportedShare`)."""

    basis: Basis
    share: float
    against: int


@dataclass
class YearTotals:
    """One `(provenance, stat_var)` pair's yearly count and sum. `series[y]` counts
    distinct groups with data in `y`. `value[y]` sums their values exactly
    (`ExactTotal`), which `reported_share` rounds once. `additive`
    is false once a row states a unit other than a currency, and `units` has the currency
    units the rows state. `capped` is true when the mint let some of the pair's rows go
    uncounted past its row ceiling, so the sums are short and state no share."""

    series: dict[int, int] = field(default_factory=dict)
    value: dict[int, ExactTotal] = field(default_factory=dict)
    additive: bool = True
    units: set[str] = field(default_factory=set)
    capped: bool = False

    def add(self, other: YearTotals) -> None:
        """Merge the yearly counts, sums, units, and cap status from `other`.

        The two sets of observation groups must be disjoint."""
        for year, count in other.series.items():
            self.series[year] = self.series.get(year, 0) + count
        for year, total in other.value.items():
            self.value.setdefault(year, ExactTotal()).merge(total)
        self.additive = self.additive and other.additive
        self.units |= other.units
        self.capped = self.capped or other.capped


def reported_share(totals: Sequence[YearTotals], *, year: int) -> ReportedShareFigure | None:
    """The share of `year` reported against the year before, over `totals` together (module
    docstring). `None` when any of `totals` is `capped`, when no observation group has the year before,
    or on the `value` basis when the year before sums to zero or below, the year sums below
    zero, either total is not finite (past the float range, or NaN), or the quotient is not
    finite. A share above 1 stands."""
    held = YearTotals()
    for one in totals:
        held.add(one)
    against = year - 1
    if held.capped or not held.series.get(against):
        return None
    if held.additive and len(held.units) <= 1:
        before = held.value.get(against, ExactTotal()).total()
        reported = held.value.get(year, ExactTotal()).total()
        if not (math.isfinite(before) and math.isfinite(reported)) or before <= 0 or reported < 0:
            return None
        share = reported / before
        if not math.isfinite(share):
            return None
        return ReportedShareFigure(basis="value", share=share, against=against)
    return ReportedShareFigure(
        basis="series", share=held.series.get(year, 0) / held.series[against], against=against
    )


@dataclass
class YearTotalsFold:
    """Running `YearTotals` per pair over a read's canonical frame tables. an observation group never
    spans two tables. `component_of` maps a composite member's bare variable to its
    component's provenance, the source its rows' projection methods are judged by."""

    component_of: Mapping[str, str] = field(default_factory=dict)
    totals: dict[Pair, YearTotals] = field(default_factory=dict)

    def add(self, table: pa.Table) -> None:
        """Folds one canonical frame table (`frame_build.build_frame_from_member_tables`).
        Each distinct `(provenance, stat_var, measurementMethod)` and `(pair, unit)`
        combination is judged once."""
        if table.num_rows == 0:
            return
        if table.num_rows >= _MAX_FOLD_ROWS:
            raise FoldTooLargeError(table.num_rows)
        table = table.filter(self._counted(table))
        if table.num_rows == 0:
            return
        series_columns = [name for name in table.column_names if name not in _NOT_SERIES]
        codes = _series_codes(table, series_columns)
        row_pairs, pairs = distinct_combinations([_provenances(table), table[STAT_VAR_COLUMN]])
        series_pairs = _series_pairs(codes, row_pairs)
        years = pc.cast(table[TIME_PERIOD_COLUMN], pa.int64())
        rows = pa.table({"series": codes, "year": years})
        # Pairs enter `totals` in first-row order whatever order Arrow's `group_by` gives
        # its groups in; each year's total is an `ExactTotal`, which no order changes.
        rows = grouped_in_row_order(rows, keys=("series", "year"))
        rows = rows.append_column("pair", series_pairs.take(rows["series"]))
        for pair in _ints(pc.unique(rows["pair"])):
            self.totals.setdefault(cast(Pair, pairs[pair]), YearTotals())
        counts = rows.group_by(["pair", "year"], use_threads=False).aggregate(
            (("series", "count"),)
        )
        for pair, year, count in zip(
            _ints(counts["pair"]), _ints(counts["year"]), _ints(counts["series_count"]), strict=True
        ):
            held = self.totals[cast(Pair, pairs[pair])]
            held.series[year] = held.series.get(year, 0) + count
        values = pc.cast(table[VALUE_COLUMN], pa.float64()).combine_chunks()
        for (pair, year), total in _exact_totals(row_pairs, years, values).items():
            held = self.totals[cast(Pair, pairs[pair])]
            held.value.setdefault(year, ExactTotal()).merge(total)
        for pair, (adds, units) in _additive_pairs(table, row_pairs).items():
            held = self.totals[cast(Pair, pairs[pair])]
            held.additive = held.additive and adds
            held.units |= units

    def _counted(self, table: pa.Table) -> pa.BooleanArray:
        """The rows the totals count: an annual period, a value, and no projection method,
        judged once per distinct `(provenance, stat_var, measurementMethod)`."""
        periods = table[TIME_PERIOD_COLUMN].combine_chunks()
        annual = array_kernel("fill_null", pc.match_substring_regex(periods, _YEAR.pattern), False)
        mask = pc.and_(annual, pc.is_valid(table[VALUE_COLUMN].combine_chunks()))
        if _METHOD_COLUMN not in table.column_names:
            return mask
        positions, combinations = distinct_combinations(
            [_provenances(table), table[STAT_VAR_COLUMN], table[_METHOD_COLUMN]]
        )
        projected = pa.array(
            [
                is_projection(
                    self._source(cast("str | None", provenance), cast(str, stat_var)),
                    cast("str | None", method),
                )
                for provenance, stat_var, method in combinations
            ],
            pa.bool_(),
        ).take(positions)
        return pc.and_(mask, pc.invert(projected))

    def _source(self, provenance: str | None, stat_var: str) -> str | None:
        if provenance is None:
            return None
        return source_of(provenance, stat_var, component_of=self.component_of)


def fold_observations(
    rows: pa.Table, *, stat_var: str, roles: Sequence[str]
) -> dict[Pair, YearTotals]:
    """Compute yearly totals and group counts from one member's unconverted `rows`.

    Each `(provenance, stat_var)` pair has separate totals. Within a pair, the unit and
    role cells distinguish the observation groups. `rows` follows
    `dfo_data_tools.datacommons.sdmx.results.observation_schema(roles)`, and rows without an observed value contribute
    nothing. A frame beyond `_MAX_FOLD_ROWS` marks each represented pair `capped`."""
    if rows.num_rows == 0:
        return {}
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        STAT_VAR_COLUMN: pa.array([stat_var] * rows.num_rows, pa.string())
    }
    for role in roles:
        columns[role] = rows[role]
    columns[PROVENANCE_COLUMN] = rows[_RAW_PROVENANCE_COLUMN]
    columns[UNIT_COLUMN] = _unit_refs(rows[_RAW_UNIT_COLUMN])
    columns[_METHOD_COLUMN] = rows[_METHOD_COLUMN]
    columns[TIME_PERIOD_COLUMN] = rows[_RAW_TIME_PERIOD_COLUMN]
    columns[VALUE_COLUMN] = observed_values(rows[RAW_VALUE_COLUMN])
    fold = YearTotalsFold()
    try:
        fold.add(pa.table(columns))
    except FoldTooLargeError:
        # The rows are too many to sum exactly, so each pair they state is `capped`.
        return {
            (cast("str | None", provenance), stat_var): YearTotals(capped=True)
            for provenance in pc.unique(rows[_RAW_PROVENANCE_COLUMN]).to_pylist()
        }
    return fold.totals


def _unit_refs(units: pa.ChunkedArray) -> pa.StructArray:
    """A raw `unit` column as the canonical `unit` struct of ref cells, an empty cell null."""
    refs = units.combine_chunks()
    absent = array_kernel(
        "fill_null", array_kernel("equal", refs, pa.scalar("", pa.string())), True
    )
    refs = pc.if_else(absent, pa.scalar(None, pa.string()), refs)
    return pa.StructArray.from_arrays([refs], names=["ref"], mask=absent)


_MAGNITUDE_BITS: Final = pa.scalar((1 << 63) - 1, pa.int64())
_FRACTION_BITS: Final = 52
_EXPONENT_FIELD: Final = 0x7FF
_HALF_BITS: Final = 26
_EXPONENT_BIAS: Final = 1023


def _exact_totals(
    pairs: pa.Array, years: pa.Array | pa.ChunkedArray, values: pa.Array
) -> dict[tuple[int, int], ExactTotal]:
    """The exact sum of `values` per `(pair, year)`, read from each double's bits with Arrow
    kernels. A finite double is a sign, an integer below `2**53` and a power of two at least
    `2**-1074`. Each integer is split in two halves below `2**27`, so the
    halves' int64 sums per `(pair, year, exponent)` stay exact below `_MAX_FOLD_ROWS` (`2**36`) rows, which `YearTotalsFold.add` enforces, and
    only those sums, a few per group, are read as Python integers."""
    bits = values.view(pa.int64())
    magnitude = array_kernel("bit_wise_and", bits, _MAGNITUDE_BITS)
    field_ = array_kernel("shift_right", magnitude, pa.scalar(_FRACTION_BITS, pa.int64()))
    fraction = array_kernel(
        "bit_wise_and", magnitude, pa.scalar((1 << _FRACTION_BITS) - 1, pa.int64())
    )
    normal = array_kernel("greater", field_, pa.scalar(0, pa.int64()))
    mantissa = array_kernel(
        "if_else",
        normal,
        array_kernel("bit_wise_or", fraction, pa.scalar(1 << _FRACTION_BITS, pa.int64())),
        fraction,
    )
    exponent = array_kernel(
        "subtract",
        array_kernel("max_element_wise", field_, pa.scalar(1, pa.int64())),
        pa.scalar(_FRACTION_BITS + _EXPONENT_BIAS, pa.int64()),
    )
    negative = array_kernel("less", bits, pa.scalar(0, pa.int64()))

    def signed(half: pa.Array) -> pa.Array:
        return array_kernel("if_else", negative, array_kernel("negate", half), half)

    high = signed(array_kernel("shift_right", mantissa, pa.scalar(_HALF_BITS, pa.int64())))
    low = signed(
        array_kernel("bit_wise_and", mantissa, pa.scalar((1 << _HALF_BITS) - 1, pa.int64()))
    )
    finite = array_kernel("not_equal", field_, pa.scalar(_EXPONENT_FIELD, pa.int64()))
    years = pc.cast(years, pa.int64())
    totals: dict[tuple[int, int], ExactTotal] = {}
    parts = (
        pa.table({"pair": pairs, "year": years, "exponent": exponent, "high": high, "low": low})
        .filter(finite)
        .group_by(["pair", "year", "exponent"], use_threads=False)
        .aggregate((("high", "sum"), ("low", "sum")))
    )
    for pair, year, power, high_sum, low_sum in zip(
        _ints(parts["pair"]),
        _ints(parts["year"]),
        _ints(parts["exponent"]),
        _ints(parts["high_sum"]),
        _ints(parts["low_sum"]),
        strict=True,
    ):
        totals.setdefault((pair, year), ExactTotal()).add_scaled(
            (high_sum << _HALF_BITS) + low_sum, power
        )
    if not pc.all(finite).as_py():
        unusual = pa.table({"pair": pairs, "year": years, "value": values}).filter(
            array_kernel("invert", finite)
        )
        for pair, year, value in zip(
            _ints(unusual["pair"]),
            _ints(unusual["year"]),
            cast("list[float]", unusual["value"].to_pylist()),
            strict=True,
        ):
            totals.setdefault((pair, year), ExactTotal()).add(value)
    return totals


def _ints(column: pa.Array | pa.ChunkedArray) -> list[int]:
    return cast("list[int]", column.to_pylist())


def _provenances(table: pa.Table) -> pa.Array | pa.ChunkedArray:
    """`table`'s `provenance` column, all null when it has none."""
    if PROVENANCE_COLUMN not in table.column_names:
        return pa.nulls(table.num_rows, pa.string())
    return table[PROVENANCE_COLUMN]


def _series_codes(table: pa.Table, columns: Sequence[str]) -> pa.Array:
    """One code per row, equal for rows of one observation group (`columns` all equal)."""
    keys: list[pa.Array] = []
    for name in columns:
        column = table[name]
        if name == UNIT_COLUMN:
            keys.append(unit_codes(column).codes)
            continue
        encoded = pc.dictionary_encode(column.combine_chunks(), null_encoding="encode")
        keys.append(cast(pa.DictionaryArray, encoded).indices.cast(pa.int64()))
    if not keys:
        return pa.array([0] * table.num_rows, pa.int64())
    codes = pa.table({str(i): key for i, key in enumerate(keys)})
    distinct = codes.group_by(list(codes.column_names), use_threads=False).aggregate(())
    numbered = distinct.append_column("code", row_positions(distinct.num_rows))
    joined = codes.append_column("row", row_positions(codes.num_rows)).join(
        numbered, keys=list(codes.column_names)
    )
    return joined.sort_by("row")["code"].combine_chunks()


def _series_pairs(codes: pa.Array, row_pairs: pa.Array) -> pa.Array:
    """Each observation group code's pair position (`distinct_combinations` over `provenance` and
    `stat_var`), indexed by observation group code. an observation group's rows share one pair, since both columns
    are among its key."""
    firsts = (
        pa.table({"series": codes, "pair": row_pairs})
        .group_by("series", use_threads=False)
        .aggregate((("pair", "min"),))
        .sort_by("series")
    )
    return firsts["pair_min"].combine_chunks()


def _additive_pairs(table: pa.Table, row_pairs: pa.Array) -> dict[int, tuple[bool, set[str]]]:
    """Whether every row of each pair position in `row_pairs` states a currency unit with no
    denominator, and the currency units its rows state, judged once per distinct
    `(pair, unit)`."""
    if UNIT_COLUMN not in table.column_names:
        return dict.fromkeys(_ints(pc.unique(row_pairs)), (False, set()))
    units = unit_codes(table[UNIT_COLUMN])
    currency = [_currency(cell) for cell in unit_cells(table[UNIT_COLUMN], units)]
    _, combinations = distinct_combinations([row_pairs, units.codes])
    additive: dict[int, tuple[bool, set[str]]] = {}
    for pair, code in combinations:
        adds, held = additive.setdefault(cast(int, pair), (True, set()))
        if (one := currency[cast(int, code)]) is not None:
            held.add(one)
        additive[cast(int, pair)] = (adds and one is not None, held)
    return additive


def _currency(cell: object) -> str | None:
    """The currency a `unit` cell states with no denominator, as a key equal for two cells
    whose values add: a converted unit, or a unit ref `parse_unit` reads as money, so
    `USD` and `USDollar` are one currency. `None` for any other cell."""
    if isinstance(cell, UnitRequest):
        return repr(cell)
    if not isinstance(cell, str):
        return None
    unit = parse_unit(cell.removeprefix("dcid:"))
    return repr(unit) if isinstance(unit, Money | UnpricedMoney) else None
