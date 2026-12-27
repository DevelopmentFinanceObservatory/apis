"""Converts member rows using a resolved `ConversionRecipe` and loaded rate tables.
Callers resolve graph facts and pass them as plain data.

`X` is an exchange rate in units of a currency per US dollar, keyed by
currency, and `D` a US-dollar deflator, keyed by entity. One formula serves
every recipe, in left-to-right binary64 elementwise operations with no fused
multiply-add:

* Current prices use ``V x X[T,t] / X[S,t]``.
* Constant prices use ``V x (D[R,b] / D[R,t]) x X[T,b] / X[S,t]``.

`V` is `OBS_VALUE`. Null values stay null and skip gap handling. `t` is the row year, `b` the
base year, `S` the native currency, and `T` the uniform target or the currency bound to a
spec role. `R` is the entity in the recipe's deflator role, or `fallback_entity` when it has
no row in the deflator table. It appears only in the deflator terms. A fallback applies
only when the entity is absent for every year (`deflator_key`). A missing year for a present
entity is a gap. `row_terms` lists the terms a row reads at each price basis and
`converted_facets` the facets a recipe converts with. The search engine's conversion offers
read both, so they state only years a conversion accepts.

Missing rates raise `RateCoverageGapError` with sorted, capped `key@year` keys. A missing
deflator leaves out the row that reads it: an entity whose deflator the table lacks in a
row's year loses that row, and one whose deflator it lacks in the base year loses every
row, and the record identifies each entity with the years it lost
(`ConversionRecord.deflator_omitted`). A row with no entity on the deflator role names
nothing the record could list, so it refuses with `deflator_missing` (`None@year`). Whether
a request left with no row refuses is the caller's decision across its members
(`member_conversion.refuse_if_every_row_omitted`).
A component of a composite leaves out a row whose own year lacks a rate too
(`convert_member_marked`'s `leave_out_missing_rates`) and records the year
(`ConversionRecord.rate_omitted`), since the composite may not serve that year. A missing
base-year rate refuses every conversion.
Every projected term, the base-year terms included, converts under `FlagProjected` and
records its key. Under `RefuseProjected` a projected base-year term refuses with
`base_year_projected` and any other projected term counts as a gap. Error priority is
`base_year_projected`, then `rate_missing`. An unknown forecast policy raises
`UpstreamResponseError`.

The output preserves columns and the order of the rows it keeps, changing only `OBS_VALUE`
and `unit`. Values are
stored as strings using `repr()`, which round-trips exactly through `observed_values`. Unit
is a per-row `{currency, prices, base_year, deflation_basis}` struct (`deflation_basis` set at
constant prices, `ConversionRecipe.deflator_entity_roles`), which allows role-shaped targets.
`convert_scalar` replays the formula with Python floats in the same order."""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import DeflationBasis, array_kernel, scalar_kernel

from dfo_data_tools.datacommons.sdmx.results import VALUE_COLUMN
from dfo_data_tools.materialise.frames.columnar import leading_years, observed_values
from dfo_data_tools.materialise.rates.rate_tables import RateTable
from dfo_data_tools.materialise.rates.recipe_bodies import ConversionRecipe
from dfo_data_tools.materialise.rates.recipes import (
    MAX_NAMED_ENTITIES,
    RateCoverageGapError,
    SpecRole,
    graph_role_for_spec_role,
    resolve_deflator_role,
)
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationUsageError,
    UpstreamResponseError,
)

_UNIT_COLUMN = "unit"

# Mirrors `dfo_frame_grammar.grammar.UnitRequest`'s field set less `recipe`, which a
# conversion here does not write.
_UNIT_STRUCT_TYPE = pa.struct(
    [
        ("currency", pa.string()),
        ("prices", pa.string()),
        ("base_year", pa.int64()),
        ("deflation_basis", pa.string()),
    ]
)

DEFLATOR_UNKEYED = "deflator_unkeyed"
"""A deflator term with no entity or no year to key it: a row whose deflator-role cell is
null names no entity a record could list, so it refuses as `deflator_missing`."""
GAP_PRIORITY: tuple[str, ...] = (
    "base_year_projected",
    "rate_missing",
    DEFLATOR_UNKEYED,
    "deflator_missing",
)
_REFUSING_GAPS: tuple[str, ...] = GAP_PRIORITY[:3]
"""The gaps that refuse a conversion. A `deflator_missing` gap leaves its rows out."""
_RAISED_CAUSE: Mapping[str, str] = {DEFLATOR_UNKEYED: "deflator_missing"}
"""The `RateCoverageGapError` cause a gap raises under, where it differs from its name."""

type TermTable = Literal["exchange_rate", "deflator"]
"""The table a term is read from."""
type TermKey = Literal["native", "target", "deflator_entity"]
"""What keys a term in its table: the row's native currency, its target currency, or its
entity on the recipe's deflator role (`deflator_key`)."""


@dataclass(frozen=True, slots=True)
class RowTerm:
    """One term of the formula: the value `table` has for the row's `key`, in the base
    year when `at_base_year`, else in the row's year. `name` is the formula's symbol."""

    name: Literal["x_source_t", "x_target_t", "d_r_b", "d_r_t", "x_target_b"]
    table: TermTable
    key: TermKey
    at_base_year: bool


_X_SOURCE_T = RowTerm("x_source_t", "exchange_rate", "native", at_base_year=False)
_ROW_TERMS: Mapping[str, tuple[RowTerm, ...]] = {
    "current": (_X_SOURCE_T, RowTerm("x_target_t", "exchange_rate", "target", at_base_year=False)),
    "constant": (
        _X_SOURCE_T,
        RowTerm("d_r_b", "deflator", "deflator_entity", at_base_year=True),
        RowTerm("d_r_t", "deflator", "deflator_entity", at_base_year=False),
        RowTerm("x_target_b", "exchange_rate", "target", at_base_year=True),
    ),
}


def row_terms(prices: Literal["current", "constant"]) -> tuple[RowTerm, ...]:
    """Every term a row converted at `prices` reads, in the order a conversion looks them
    up. A row converts exactly when every term is found under `converted_facets`. The
    conversion (`_gather_terms`) and the search engine's conversion offers and periods
    (`dfo_apis.search.retrieval.units.conversion.ConversionAvailability`) both read the terms here."""
    return _ROW_TERMS[prices]


def converted_facets(forecast_policy: str) -> frozenset[str]:
    """The table facets a recipe under `forecast_policy` converts with: actual values, and
    projected ones under `FlagProjected`. A term under any other facet is a gap."""
    return frozenset({"actual", "projected"} if forecast_policy == "FlagProjected" else {"actual"})


def deflator_key(entity: str, *, fallback_entity: str | None, held: Container[str]) -> str:
    """The deflator table key a row of `entity` reads: `entity` itself, or `fallback_entity`
    when the table's key set `held` has no row for `entity` in any year. A missing
    year for an entity with a table row is a gap, never a fallback."""
    if fallback_entity is not None and entity not in held:
        return fallback_entity
    return entity


_RECOGNIZED_FORECAST_POLICIES: frozenset[str] = frozenset({"FlagProjected", "RefuseProjected"})

# `CurrencyUnit` refs use `Currency<ISO>`. Frame unit cells use the bare ISO code.
_CURRENCY_DCID_PREFIX = "Currency"


def _iso_currency(currency_dcid: str) -> str:
    return currency_dcid.removeprefix(_CURRENCY_DCID_PREFIX)


@dataclass(frozen=True)
class UniformTarget:
    """`T` is one `CurrencyUnit` dcid for every row of the member."""

    currency: str


@dataclass(frozen=True)
class RoleShapedTarget:
    """Uses the `CurrencyUnit` dcid mapped to each row's entity in `spec_role`.
    `convert_member_marked` raises `MaterialisationUsageError` when the map lacks a bound entity."""

    spec_role: SpecRole
    currency_by_entity: Mapping[str, str]


@dataclass(frozen=True)
class ResolvedUnitRequest:
    """The target unit. `current` prices omit `base_year`. `constant` prices require it."""

    prices: Literal["current", "constant"]
    target: UniformTarget | RoleShapedTarget
    base_year: int | None = None


@dataclass(frozen=True, slots=True)
class RateOmission:
    """The rows of `year` a conversion left out for a missing exchange rate: how many, and the
    `currency@year` keys the rate table lacks, sorted and uncapped."""

    year: int
    rows: int
    keys: tuple[str, ...]


@dataclass(frozen=True)
class ConversionRecord:
    """Recipe/table versions and fallback/projection counts for one member. `table_provenance_id`
    is `recipe.table_provenance`. `table_refresh_date` is the `lastDataRefreshDate` the tables
    were admitted under, the head-reuse change signal. It is `None` when the exchange-rate and
    deflator tables were admitted under different dates, so the next head recheck rebuilds.
    `projected_count` counts rows priced from at least one projected term. Sorted examples are
    capped at `MAX_NAMED_ENTITIES`. Fallback pairs are per entity, and projected keys are
    `currency@year` or `entity@year`. `projected_years` has every year of those rows, in order.
    Markers use keys because frame sorting changes row
    positions. `native_currency` is the `Currency<ISO>` rate key the rows convert from.
    `native_unit_ref` is the member's native facet unit, which can be a twin of that key
    (`USDollar` for `CurrencyUSD`). Manifest provenance identifies this ref. `omitted_entities`
    has every entity, sorted and uncapped, whose rows a conversion into that entity's
    currency left out because no single currency names it (`currency_unmapped_omitted`).
    `deflator_omitted` has every entity, sorted, whose rows a constant-price conversion
    left out because the deflator table lacks its value, each with the years of those rows,
    sorted and uncapped (`deflator_missing_omitted`). `rate_omitted` has every year, in
    order, whose rows a component of a composite left out for a missing exchange rate
    (`RateOmission`), which `composite.compose_components` settles. No other conversion omits
    a row."""

    recipe_id: str
    exchange_rate_table_version: str
    deflator_table_version: str | None
    native_currency: str
    native_unit_ref: str
    table_provenance_id: str
    table_refresh_date: str | None
    fallback_count: int
    fallback_examples: tuple[tuple[str, str], ...]
    projected_count: int
    projected_examples: tuple[str, ...]
    omitted_entities: tuple[str, ...] = ()
    deflator_omitted: tuple[tuple[str, tuple[int, ...]], ...] = ()
    rate_omitted: tuple[RateOmission, ...] = ()
    projected_years: tuple[int, ...] = ()


def _joined_rate_omissions(parts: Iterable[RateOmission]) -> tuple[RateOmission, ...]:
    """One `RateOmission` per year of `parts`, in order, its rows summed and keys joined."""
    by_year: dict[int, list[RateOmission]] = {}
    for part in parts:
        by_year.setdefault(part.year, []).append(part)
    return tuple(
        RateOmission(
            year=year,
            rows=sum(part.rows for part in held),
            keys=tuple(sorted({key for part in held for key in part.keys})),
        )
        for year, held in sorted(by_year.items())
    )


def _omitted_years(
    pairs: Iterable[tuple[str, int]],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    """`(entity, year)` pairs as each entity, sorted, with its distinct years, sorted."""
    by_entity: dict[str, set[int]] = {}
    for entity, year in pairs:
        by_entity.setdefault(entity, set()).add(year)
    return tuple((entity, tuple(sorted(years))) for entity, years in sorted(by_entity.items()))


@dataclass(frozen=True)
class RowMarkers:
    """Which rows of one `convert_member_marked` output read a fallback deflator entity or a
    projected term, by row index. `fallback` has one `(row, (entity, fallback entity))` per
    substituted row, and `projected` one `(row, key)` per projected term a row read."""

    fallback: tuple[tuple[int, tuple[str, str]], ...]
    projected: tuple[tuple[int, str], ...]


def _marked_record(
    record: ConversionRecord,
    *,
    fallback: Sequence[tuple[int, tuple[str, str]]],
    projected: Sequence[tuple[int, str]],
) -> ConversionRecord:
    """`record` with the fallback and projection fields these markers give: counts of rows,
    and distinct examples sorted and capped at `MAX_NAMED_ENTITIES`."""
    return replace(
        record,
        fallback_count=len(fallback),
        fallback_examples=tuple(sorted({pair for _row, pair in fallback})[:MAX_NAMED_ENTITIES]),
        projected_count=len({row for row, _key in projected}),
        projected_examples=tuple(sorted({key for _row, key in projected})[:MAX_NAMED_ENTITIES]),
        projected_years=tuple(sorted({int(key.rpartition("@")[2]) for _row, key in projected})),
    )


def split_record[K](
    record: ConversionRecord, markers: RowMarkers, *, row_keys: Sequence[K]
) -> dict[K, ConversionRecord]:
    """`record` split over the observation group `row_keys` names for each converted row: one record per
    distinct key, in first-seen order, counting and naming that observation group's markers alone. The
    rows a missing rate left out (`rate_omitted`) stay on the member's record, since no
    converted row stands for them. Every other field is the member's, so `merged_record` of
    the parts is `record` but for `rate_omitted`."""
    record = replace(record, rate_omitted=())
    fallback: dict[K, list[tuple[int, tuple[str, str]]]] = {key: [] for key in row_keys}
    projected: dict[K, list[tuple[int, str]]] = {key: [] for key in row_keys}
    for marker in markers.fallback:
        fallback[row_keys[marker[0]]].append(marker)
    for marker in markers.projected:
        projected[row_keys[marker[0]]].append(marker)
    return {
        key: _marked_record(record, fallback=fallback[key], projected=projected[key])
        for key in fallback
    }


def _trace_key(record: ConversionRecord) -> tuple[str, str, str | None]:
    """The (recipe, rate-table version, deflator-table version) a trace entry is keyed on."""
    return (
        record.recipe_id,
        record.exchange_rate_table_version,
        record.deflator_table_version,
    )


def merged_record(records: Sequence[ConversionRecord]) -> ConversionRecord | None:
    """One record for rows converted in several parts under one recipe and tables: the
    parts' counts summed, their distinct examples sorted and capped at
    `MAX_NAMED_ENTITIES`, every part's omitted entities, sorted, every part's
    deflator omissions, each entity's years joined, and every part's rate omissions, each
    year's joined. None for no part.

    Every part must share the recipe and both table versions, the key of one
    `ManifestTrace.conversion` entry. Parts that differ raise `MaterialisationUsageError`,
    because summing them would attribute rows to tables they did not convert under.
    """
    if not records:
        return None
    keys = {_trace_key(record) for record in records}
    if len(keys) > 1:
        raise MaterialisationUsageError(
            "merged_record needs parts converted under one recipe and table-version pair, got "
            f"{sorted(keys, key=repr)!r}"
        )
    return replace(
        records[0],
        fallback_count=sum(record.fallback_count for record in records),
        fallback_examples=tuple(
            sorted({example for record in records for example in record.fallback_examples})[
                :MAX_NAMED_ENTITIES
            ]
        ),
        projected_count=sum(record.projected_count for record in records),
        projected_examples=tuple(
            sorted({example for record in records for example in record.projected_examples})[
                :MAX_NAMED_ENTITIES
            ]
        ),
        projected_years=tuple(
            sorted({year for record in records for year in record.projected_years})
        ),
        omitted_entities=tuple(
            sorted({entity for record in records for entity in record.omitted_entities})
        ),
        deflator_omitted=_omitted_years(
            (entity, year)
            for record in records
            for entity, years in record.deflator_omitted
            for year in years
        ),
        rate_omitted=_joined_rate_omissions(
            omission for record in records for omission in record.rate_omitted
        ),
    )


def convert_scalar(
    v: float,
    *,
    prices: Literal["current", "constant"],
    x_target_t: float | None = None,
    x_source_t: float,
    x_target_b: float | None = None,
    d_r_b: float | None = None,
    d_r_t: float | None = None,
) -> float:
    """Replays the vectorised formula with Python floats in the same left-to-right binary64
    order. Current prices read `x_target_t`. Constant prices read the base-year terms."""
    if prices == "current":
        assert x_target_t is not None
        return v * x_target_t / x_source_t
    assert d_r_b is not None and d_r_t is not None and x_target_b is not None
    return v * (d_r_b / d_r_t) * x_target_b / x_source_t


def _flat(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """`values` as one array."""
    return values if isinstance(values, pa.Array) else values.combine_chunks()


def _distinct_codes(values: pa.Array) -> tuple[pa.Array, list[object]]:
    """Each row's position among `values`' distinct values, a null among them, and the
    distinct values in order of first appearance."""
    encoded = array_kernel("dictionary_encode", values, null_encoding="encode")
    assert isinstance(encoded, pa.DictionaryArray)
    return encoded.indices.cast(pa.int64()), encoded.dictionary.to_pylist()


def rows_where(mask: pa.Array) -> list[int]:
    """The positions, ascending, of the rows `mask` marks true."""
    return cast("list[int]", array_kernel("indices_nonzero", mask).to_pylist())


def _any(mask: pa.Array) -> bool:
    """Whether `mask`, a boolean column with no null, marks any row."""
    return bool(scalar_kernel("any", mask).as_py())


def _resolve_targets(
    rows: pa.Table,
    target: UniformTarget | RoleShapedTarget,
    *,
    declared_roles: tuple[str, ...],
    skip: pa.Array,
) -> pa.Array:
    """Returns one target `CurrencyUnit` dcid per row. Uniform targets repeat one dcid.
    Role-shaped targets resolve each distinct bound entity once, raising
    `MaterialisationUsageError` for the first row whose entity the map lacks. Null-value
    rows are skipped and receive placeholder empty strings. Frame construction filters
    those rows before reading their unit."""
    if isinstance(target, UniformTarget):
        return pa.repeat(pa.scalar(target.currency, pa.string()), rows.num_rows)

    graph_role = graph_role_for_spec_role(spec_role=target.spec_role, declared_roles=declared_roles)
    entities = _flat(rows[graph_role])
    codes, distinct = _distinct_codes(entities)
    currency_by_code = pa.array(
        [
            None if entity is None else target.currency_by_entity.get(cast("str", entity))
            for entity in distinct
        ],
        type=pa.string(),
    )
    currencies = array_kernel("take", currency_by_code, codes)
    unmapped = array_kernel("and_not", array_kernel("is_null", currencies), skip)
    if _any(unmapped):
        entity = entities[rows_where(unmapped)[0]].as_py()
        raise MaterialisationUsageError(
            f"convert_member_marked's role-shaped target carries no currency for "
            f"entity {entity!r} bound in role {graph_role!r}"
        )
    return array_kernel("if_else", skip, pa.scalar("", pa.string()), currencies)


def _apply_fallback(
    r_raw: pa.Array,
    *,
    fallback_entity: str | None,
    deflator_entities: frozenset[str],
    skip: pa.Array,
) -> tuple[pa.Array, list[tuple[int, tuple[str, str]]]]:
    """Each non-skipped row's deflator key (`deflator_key`), resolved once per distinct
    entity: `fallback_entity` only when the row's entity is absent from the entire deflator
    table. Skipped rows and null entities keep their cell. Returns effective entities and
    one `(row, (entity, fallback entity))` per substituted row, in row order."""
    codes, distinct = _distinct_codes(r_raw)
    keys: list[str | None] = []
    pairs: list[tuple[str, str] | None] = []
    for entity in distinct:
        if entity is None:
            keys.append(None)
            pairs.append(None)
            continue
        key = deflator_key(
            cast("str", entity), fallback_entity=fallback_entity, held=deflator_entities
        )
        keys.append(key)
        pairs.append((cast("str", entity), key) if key != entity else None)
    effective = array_kernel(
        "if_else", skip, r_raw, array_kernel("take", pa.array(keys, type=pa.string()), codes)
    )
    substituted_codes = pa.array([pair is not None for pair in pairs], type=pa.bool_())
    substituted_rows = array_kernel("and_not", array_kernel("take", substituted_codes, codes), skip)
    rows = rows_where(substituted_rows)
    row_codes = cast(
        "list[int]", array_kernel("take", codes, pa.array(rows, pa.int64())).to_pylist()
    )
    return effective, [
        (row, cast("tuple[str, str]", pairs[code]))
        for row, code in zip(rows, row_codes, strict=True)
    ]


@dataclass
class Terms:
    """Gap and projection bookkeeping shared by every term lookup of one member.
    `deflator_gap_rows` marks the rows a missing deflator leaves out. With
    `leave_out_missing_rates`, `rate_gaps` marks the rows each `currency@year` key missing in
    a row's own year leaves out, and those keys are no gap."""

    skip: pa.Array
    converted: frozenset[str]
    gaps: dict[str, set[str]]
    projected: list[tuple[int, str]]
    deflator_gap_rows: pa.Array | None = None
    leave_out_missing_rates: bool = False
    rate_gaps: list[tuple[str, pa.Array]] = field(default_factory=list)

    def leave_out(self, rows: pa.Array) -> None:
        """Marks `rows` as left out for a missing deflator."""
        self.deflator_gap_rows = (
            rows
            if self.deflator_gap_rows is None
            else array_kernel("or_", self.deflator_gap_rows, rows)
        )

    def left_out(self) -> pa.Array:
        """The rows a missing deflator leaves out, none when no term marked one."""
        if self.deflator_gap_rows is None:
            return pa.repeat(pa.scalar(False), len(self.skip))
        return self.deflator_gap_rows

    def rate_gap_rows(self) -> pa.Array | None:
        """The rows a missing rate leaves out, None when it leaves out none."""
        rows: pa.Array | None = None
        for _key, marked in self.rate_gaps:
            rows = marked if rows is None else array_kernel("or_", rows, marked)
        return rows


def _pair_codes(keys: pa.Array, years: pa.Array) -> tuple[pa.Array, list[tuple[object, object]]]:
    """Each row's position among the distinct `(key, year)` pairs of `keys` and `years`,
    nulls among them, and those pairs in order of first appearance."""
    key_codes, distinct_keys = _distinct_codes(keys)
    year_codes, distinct_years = _distinct_codes(years)
    width = pa.scalar(max(len(distinct_years), 1), pa.int64())
    pair_codes, merged = _distinct_codes(
        array_kernel("add", array_kernel("multiply", key_codes, width), year_codes)
    )
    step = width.as_py()
    pairs = [
        (distinct_keys[code // step], distinct_years[code % step])
        for code in cast("list[int]", merged)
    ]
    return pair_codes, pairs


def term_values(
    lookup: Mapping[tuple[str, int], tuple[float, str]],
    terms: Terms,
    *,
    keys: pa.Array,
    years: pa.Array,
    at_base_year: bool,
    kind: Literal["exchange_rate", "deflator"],
) -> pa.Array:
    """Looks up one term per row, once per distinct `(key, year)` a non-skipped row reads.
    Skipped null-value rows return null. Missing terms and terms under a facet outside
    `terms.converted` (`converted_facets`) are added to `terms.gaps`. The caller raises
    after checking every term. A row missing the deflator of a named entity in a named year
    joins `terms.deflator_gap_rows`, the rows a conversion leaves out; a deflator term with
    no entity or year refuses (`DEFLATOR_UNKEYED`), since no record could name the row it
    would leave out. Under `terms.leave_out_missing_rates` a row missing a rate in its own
    year joins `terms.rate_gaps` under the missing key. A converted projected term records its
    row and key in `terms.projected`, in row order."""
    missing_cause = "rate_missing" if kind == "exchange_rate" else "deflator_missing"
    refused_cause = "base_year_projected" if at_base_year else missing_cause
    rate_left_out = terms.leave_out_missing_rates and kind == "exchange_rate" and not at_base_year
    codes, pairs = _pair_codes(keys, years)
    read = array_kernel("unique", array_kernel("filter", codes, array_kernel("invert", terms.skip)))
    outcomes: list[_TermOutcome] = [(None, False, None)] * len(pairs)
    for code in cast("list[int]", read.to_pylist()):
        key_entity, year = pairs[code]
        if (
            rate_left_out
            and year is not None
            and _held(lookup, terms, key=(key_entity, year)) is None
        ):
            marked = array_kernel("equal", codes, pa.scalar(code, pa.int64()))
            terms.rate_gaps.append(
                (f"{key_entity}@{year}", array_kernel("and_not", marked, terms.skip))
            )
            continue
        outcomes[code] = _term_outcome(
            lookup,
            terms,
            key_entity=cast("str | None", key_entity),
            year=cast("int | None", year),
            kind=kind,
            missing_cause=missing_cause,
            refused_cause=refused_cause,
        )

    def per_row(values: pa.Array) -> pa.Array:
        return array_kernel("take", values, codes)

    leaves_out = per_row(pa.array([outcome[1] for outcome in outcomes], type=pa.bool_()))
    if _any(leaves_out):
        terms.leave_out(array_kernel("and_not", leaves_out, terms.skip))
    is_projected = per_row(
        pa.array([outcome[2] is not None for outcome in outcomes], type=pa.bool_())
    )
    projected_rows = rows_where(array_kernel("and_not", is_projected, terms.skip))
    if projected_rows:
        row_codes = cast(
            "list[int]",
            array_kernel("take", codes, pa.array(projected_rows, pa.int64())).to_pylist(),
        )
        terms.projected.extend(
            (row, cast("str", outcomes[code][2]))
            for row, code in zip(projected_rows, row_codes, strict=True)
        )
    values = per_row(pa.array([outcome[0] for outcome in outcomes], type=pa.float64()))
    return array_kernel("if_else", terms.skip, pa.scalar(None, pa.float64()), values)


def _held(
    lookup: Mapping[tuple[str, int], tuple[float, str]],
    terms: Terms,
    *,
    key: tuple[object, object],
) -> tuple[float, str] | None:
    """The value and facet `lookup` has for `key` under a facet `terms` converts with."""
    found = lookup.get(cast("tuple[str, int]", key))
    return found if found is not None and found[1] in terms.converted else None


type _TermOutcome = tuple[float | None, bool, str | None]


def _term_outcome(
    lookup: Mapping[tuple[str, int], tuple[float, str]],
    terms: Terms,
    *,
    key_entity: str | None,
    year: int | None,
    kind: Literal["exchange_rate", "deflator"],
    missing_cause: str,
    refused_cause: str,
) -> _TermOutcome:
    """The term `term_values` reads at `key_entity` and `year`, adding its gap to
    `terms.gaps`: its value, whether a row reading it is left out for a missing deflator, and
    its key when the term is projected."""
    key = f"{key_entity}@{year}"
    found = lookup.get((key_entity, year)) if key_entity is not None and year is not None else None
    if found is None:
        if kind == "exchange_rate":
            terms.gaps[missing_cause].add(key)
            return None, False, None
        if key_entity is None or year is None:
            terms.gaps[DEFLATOR_UNKEYED].add(key)
            return None, False, None
        terms.gaps[missing_cause].add(key)
        return None, True, None
    value, facet = found
    if facet not in terms.converted:
        terms.gaps[refused_cause].add(key)
        return None, refused_cause == "deflator_missing", None
    return value, False, key if facet == "projected" else None


def _raise_if_gaps(gaps: Mapping[str, set[str]], *, causes: Sequence[str] = GAP_PRIORITY) -> None:
    """Raise the gap of the first cause in `causes` order that appears in `gaps`."""
    for cause in causes:
        entities = gaps.get(cause)
        if entities:
            raised = _RAISED_CAUSE.get(cause, cause)
            raise RateCoverageGapError(
                f"conversion refuses: {raised} for {len(entities)} entity-year key(s)",
                cause=raised,
                entities=tuple(sorted(entities)),
            )


def _pc_multiply(left: pa.Array, right: pa.Array) -> pa.Array:
    """Narrows PyArrow's broad stub return to `pa.Array` for arithmetic chaining."""
    return cast(pa.Array, pc.multiply(left, right))


def _pc_divide(left: pa.Array, right: pa.Array) -> pa.Array:
    """Narrows PyArrow's result as described by `_pc_multiply`."""
    return cast(pa.Array, pc.divide(left, right))


@dataclass(frozen=True)
class _GatheredTerms:
    """Every term one member's rows read, one `float64` value per row, with the fallback and
    gap bookkeeping. Current prices fill `x_target_t`. Constant prices fill `d_r_b`, `d_r_t`,
    `x_target_b` and `deflation_basis`, whose prices the deflator role's entities are."""

    terms: Terms
    target_currencies: pa.Array
    x_source_t: pa.Array
    x_target_t: pa.Array | None = None
    d_r_b: pa.Array | None = None
    d_r_t: pa.Array | None = None
    x_target_b: pa.Array | None = None
    fallback: list[tuple[int, tuple[str, str]]] = field(default_factory=list)
    deflation_basis: DeflationBasis | None = None


def _gather_terms(
    *,
    prices: Literal["current", "constant"],
    base_year: int | None,
    recipe: ConversionRecipe,
    native_currency: str,
    target_currencies: pa.Array,
    deflator_entities: pa.Array | None,
    years: pa.Array,
    skip: pa.Array,
    exchange_rate_table: RateTable,
    deflator_table: RateTable | None,
    leave_out_missing_rates: bool = False,
) -> _GatheredTerms:
    """Look up every term the formula reads for rows given as their target currency,
    deflator-role entity (constant prices only) and year, adding missing and refused terms
    to the gaps rather than raising. `convert_member_marked` and `require_conversion_coverage`
    share it, so a coverage check and a conversion of the same terms find the same gaps."""
    if recipe.forecast_policy not in _RECOGNIZED_FORECAST_POLICIES:
        raise UpstreamResponseError(
            f"conversionRecipe {recipe.recipe_id!r} declares unrecognized forecastPolicy "
            f"{recipe.forecast_policy!r}"
        )
    n = len(years)
    terms = Terms(
        skip=skip,
        converted=converted_facets(recipe.forecast_policy),
        gaps={cause: set() for cause in GAP_PRIORITY},
        projected=[],
        leave_out_missing_rates=leave_out_missing_rates,
    )
    keys: dict[TermKey, pa.Array] = {
        "native": pa.repeat(pa.scalar(native_currency, pa.string()), n),
        "target": target_currencies,
    }
    lookups = {"exchange_rate": exchange_rate_table.lookup}
    fallback: list[tuple[int, tuple[str, str]]] = []
    if prices == "constant":
        if deflator_table is None or base_year is None or deflator_entities is None:
            raise MaterialisationUsageError(
                "convert_member_marked: prices='constant' requires both deflator_table and "
                "unit_request.base_year"
            )
        keys["deflator_entity"], fallback = _apply_fallback(
            deflator_entities,
            fallback_entity=recipe.fallback_entity,
            deflator_entities=deflator_table.entities,
            skip=skip,
        )
        lookups["deflator"] = deflator_table.lookup
    base_years = pa.repeat(pa.scalar(base_year, pa.int64()), n)
    values = {
        term.name: term_values(
            lookups[term.table],
            terms,
            keys=keys[term.key],
            years=base_years if term.at_base_year else years,
            at_base_year=term.at_base_year,
            kind=term.table,
        )
        for term in row_terms(prices)
    }
    return _GatheredTerms(
        terms=terms,
        target_currencies=target_currencies,
        x_source_t=values["x_source_t"],
        x_target_t=values.get("x_target_t"),
        d_r_b=values.get("d_r_b"),
        d_r_t=values.get("d_r_t"),
        x_target_b=values.get("x_target_b"),
        fallback=fallback,
    )


def require_conversion_coverage(
    *,
    prices: Literal["current", "constant"],
    base_year: int | None,
    recipe: ConversionRecipe,
    native_currency: str,
    target_currencies: Sequence[str],
    deflator_entities: Sequence[str | None] | None,
    years: Sequence[int],
    exchange_rate_table: RateTable,
    deflator_table: RateTable | None = None,
) -> frozenset[int]:
    """Raise the `RateCoverageGapError` `convert_member_marked` raises for rows with these
    terms, without rows, or return the rows it leaves out for a missing deflator: row `i`
    converts from `native_currency` to `target_currencies[i]` in `years[i]`, deflated
    through `deflator_entities[i]` at constant prices. A caller that knows the years and
    entities a read will serve learns before the read whether its conversion succeeds and
    which rows it keeps."""
    gathered = _gather_terms(
        prices=prices,
        base_year=base_year,
        recipe=recipe,
        native_currency=native_currency,
        target_currencies=pa.array(target_currencies, type=pa.string()),
        deflator_entities=(
            None if deflator_entities is None else pa.array(deflator_entities, type=pa.string())
        ),
        years=pa.array(years, type=pa.int64()),
        skip=pa.repeat(pa.scalar(False), len(years)),
        exchange_rate_table=exchange_rate_table,
        deflator_table=deflator_table,
    )
    _raise_if_gaps(gathered.terms.gaps, causes=_REFUSING_GAPS)
    return frozenset(rows_where(gathered.terms.left_out()))


@dataclass(frozen=True)
class _MemberInputs:
    """What converting one member's rows reads besides the rows."""

    unit_request: ResolvedUnitRequest
    recipe: ConversionRecipe
    native_currency: str
    declared_roles: tuple[str, ...]
    exchange_rate_table: RateTable
    deflator_table: RateTable | None
    leave_out_missing_rates: bool


def _gather_rows(
    rows: pa.Table, inputs: _MemberInputs
) -> tuple[_GatheredTerms, pa.Array | None, pa.Array]:
    """Every term `rows` read (`_gather_terms`), with each row's entity on the recipe's
    deflator role at constant prices and each row's year."""
    skip = array_kernel("is_null", observed_values(rows[VALUE_COLUMN]))
    years = leading_years(rows)
    request = inputs.unit_request
    target_currencies = _resolve_targets(
        rows, request.target, declared_roles=inputs.declared_roles, skip=skip
    )
    deflator_entities = None
    r_role = None
    if request.prices == "constant" and inputs.deflator_table is not None:
        r_role = resolve_deflator_role(inputs.recipe, declared_roles=inputs.declared_roles)
        deflator_entities = _flat(rows[r_role])
    gathered = _gather_terms(
        prices=request.prices,
        base_year=request.base_year,
        recipe=inputs.recipe,
        native_currency=inputs.native_currency,
        target_currencies=target_currencies,
        deflator_entities=deflator_entities,
        years=years,
        skip=skip,
        exchange_rate_table=inputs.exchange_rate_table,
        deflator_table=inputs.deflator_table,
        leave_out_missing_rates=inputs.leave_out_missing_rates,
    )
    if r_role is not None:
        basis = inputs.recipe.deflator_entity_roles[r_role]
        gathered = replace(gathered, deflation_basis=basis)
    return gathered, deflator_entities, years


def _rate_omissions(terms: Terms, years: pa.Array) -> tuple[RateOmission, ...]:
    """The rows `terms` leaves out for a missing rate, by the year `years` has for each. A row
    missing two rates counts once in its year."""
    dropped = terms.rate_gap_rows()
    if dropped is None:
        return ()
    counted = (
        pa.table({"year": array_kernel("filter", years, dropped)})
        .group_by("year", use_threads=False)
        .aggregate([("year", "count")])
    )
    keys: dict[int, list[str]] = {}
    for key, marked in terms.rate_gaps:
        for year in array_kernel("unique", array_kernel("filter", years, marked)).to_pylist():
            keys.setdefault(cast("int", year), []).append(key)
    return tuple(
        RateOmission(
            year=entry["year"], rows=entry["year_count"], keys=tuple(sorted(keys[entry["year"]]))
        )
        for entry in cast("list[dict[str, int]]", counted.sort_by("year").to_pylist())
    )


type _DeflatorOmissions = tuple[tuple[str, tuple[int, ...]], ...]


def _gather_kept(
    rows: pa.Table, inputs: _MemberInputs
) -> tuple[pa.Table, _GatheredTerms, _DeflatorOmissions, tuple[RateOmission, ...]]:
    """The rows a conversion keeps, their terms, and the rows it leaves out for a missing
    deflator, by entity and year, and for a missing rate, by year. A row missing both counts
    as missing its rate. Raises the refusing gaps (`_REFUSING_GAPS`) of every row no missing
    rate leaves out first, so a rate gap that refuses does so even in a row a missing deflator
    leaves out. The kept rows' terms are gathered again, so markers index the kept rows."""
    gathered, deflator_entities, years = _gather_rows(rows, inputs)
    unrated = gathered.terms.rate_gap_rows()
    rate_omitted = _rate_omissions(gathered.terms, years)
    if unrated is not None:
        rows = rows.filter(array_kernel("invert", unrated))
        gathered, deflator_entities, years = _gather_rows(rows, inputs)
    _raise_if_gaps(gathered.terms.gaps, causes=_REFUSING_GAPS)
    dropped = gathered.terms.deflator_gap_rows
    if dropped is None or not _any(dropped):
        return rows, gathered, (), rate_omitted
    assert deflator_entities is not None  # a deflator gap reads a deflator entity
    # A left-out row reads a keyed deflator term: an unkeyed one refuses (`DEFLATOR_UNKEYED`).
    omitted_pairs = (
        pa.table(
            {
                "entity": array_kernel("filter", deflator_entities, dropped),
                "year": array_kernel("filter", years, dropped),
            }
        )
        .group_by(["entity", "year"], use_threads=False)
        .aggregate([])
    )
    assert omitted_pairs["entity"].null_count == 0 and omitted_pairs["year"].null_count == 0
    omitted = _omitted_years(
        zip(
            cast("list[str]", omitted_pairs["entity"].to_pylist()),
            cast("list[int]", omitted_pairs["year"].to_pylist()),
            strict=True,
        )
    )
    kept = rows.filter(array_kernel("invert", dropped))
    gathered, _entities, _years = _gather_rows(kept, inputs)
    assert gathered.terms.deflator_gap_rows is None or not _any(gathered.terms.deflator_gap_rows)
    return kept, gathered, omitted, rate_omitted


def convert_member_marked(
    *,
    rows: pa.Table,
    unit_request: ResolvedUnitRequest,
    recipe: ConversionRecipe,
    native_currency: str,
    native_unit_ref: str,
    declared_roles: tuple[str, ...],
    exchange_rate_table: RateTable,
    deflator_table: RateTable | None = None,
    leave_out_missing_rates: bool = False,
) -> tuple[pa.Table, ConversionRecord, RowMarkers]:
    """Converts one member's observation table using supplied rate tables, and returns the
    rows each fallback and projection marker came from (`RowMarkers`), from which the
    record's counts and examples derive (`split_record` for each observation group's share).

    `native_currency` is the `Currency<ISO>` rate key of the member's native facet unit, and
    `native_unit_ref` is that facet unit's dcid, recorded for provenance.
    Raises `MaterialisationUsageError` when constant prices lack a deflator table or base
    year, or a role-shaped target omits a bound entity. An unknown forecast policy raises
    `UpstreamResponseError`. Missing or refused rates, and a projected base-year term under
    `RefuseProjected`, raise `RateCoverageGapError`. A row missing a deflator is left out
    and named in the record's `deflator_omitted`. With `leave_out_missing_rates` a row
    missing a rate in its own year is left out and counted in the record's `rate_omitted`,
    for a caller that refuses where it serves that year. Markers index the rows kept."""
    inputs = _MemberInputs(
        unit_request=unit_request,
        recipe=recipe,
        native_currency=native_currency,
        declared_roles=declared_roles,
        exchange_rate_table=exchange_rate_table,
        deflator_table=deflator_table,
        leave_out_missing_rates=leave_out_missing_rates,
    )
    rows, gathered, omitted, rate_omitted = _gather_kept(rows, inputs)
    v = observed_values(rows[VALUE_COLUMN])
    terms = gathered.terms
    if unit_request.prices == "current":
        assert gathered.x_target_t is not None
        result = _pc_divide(_pc_multiply(v, gathered.x_target_t), gathered.x_source_t)
        deflator_table_version = None
        table_refresh_date: str | None = exchange_rate_table.refresh_date
    else:
        assert deflator_table is not None
        assert gathered.d_r_b is not None and gathered.d_r_t is not None
        assert gathered.x_target_b is not None
        term1 = _pc_divide(gathered.d_r_b, gathered.d_r_t)
        step = _pc_multiply(_pc_multiply(v, term1), gathered.x_target_b)
        result = _pc_divide(step, gathered.x_source_t)
        deflator_table_version = deflator_table.version
        table_refresh_date = (
            exchange_rate_table.refresh_date
            if deflator_table.refresh_date == exchange_rate_table.refresh_date
            else None
        )

    converted = _apply_conversion(
        rows,
        result=result,
        prices=unit_request.prices,
        base_year=unit_request.base_year,
        basis=gathered.deflation_basis,
        target_currencies=_iso_currencies(gathered.target_currencies),
    )
    record = ConversionRecord(
        recipe_id=recipe.recipe_id,
        exchange_rate_table_version=exchange_rate_table.version,
        deflator_table_version=deflator_table_version,
        native_currency=native_currency,
        native_unit_ref=native_unit_ref,
        table_provenance_id=recipe.table_provenance,
        table_refresh_date=table_refresh_date,
        fallback_count=0,
        fallback_examples=(),
        projected_count=0,
        projected_examples=(),
        deflator_omitted=omitted,
        rate_omitted=rate_omitted,
    )
    markers = RowMarkers(fallback=tuple(gathered.fallback), projected=tuple(terms.projected))
    return (
        converted,
        _marked_record(record, fallback=markers.fallback, projected=markers.projected),
        markers,
    )


def _iso_currencies(currencies: pa.Array) -> pa.Array:
    """`_iso_currency` of each row's `CurrencyUnit` dcid, once per distinct dcid."""
    codes, distinct = _distinct_codes(currencies)
    iso = [
        None if currency is None else _iso_currency(cast("str", currency)) for currency in distinct
    ]
    return array_kernel("take", pa.array(iso, type=pa.string()), codes)


def _apply_conversion(
    rows: pa.Table,
    *,
    result: pa.Array,
    prices: str,
    base_year: int | None,
    basis: str | None,
    target_currencies: pa.Array,
) -> pa.Table:
    """Replaces `OBS_VALUE` with the result's `repr()` (`""` for null) and `unit` with a
    per-row `{currency, prices, base_year, deflation_basis}` struct, null when the value is
    null. `basis` is whose prices deflated a constant-price row
    (`ConversionRecipe.deflator_entity_roles`), `None` at current prices. Other columns and
    row order stay unchanged."""
    converted_rows = array_kernel("is_valid", result)
    # Nulls read as 0.0 here and are blanked below; `float.__repr__` prints each value as
    # `repr` does, which `observed_values` parses back exactly.
    filled = array_kernel("fill_null", result, pa.scalar(0.0, pa.float64()))
    texts = pa.array(
        list(map(float.__repr__, cast("list[float]", filled.to_pylist()))), type=pa.string()
    )
    value_strings = array_kernel("if_else", converted_rows, texts, pa.scalar("", pa.string()))

    def child(values: pa.Array | pa.Scalar) -> pa.Array:
        if isinstance(values, pa.Scalar):
            values = pa.repeat(values, len(result))  # ty: ignore[no-matching-overload]  # pyarrow-stubs
        return array_kernel("if_else", converted_rows, values, pa.scalar(None, values.type))

    unit_array = pa.StructArray.from_arrays(
        [
            child(target_currencies),
            child(pa.scalar(prices, pa.string())),
            child(pa.scalar(base_year, pa.int64())),
            child(pa.scalar(basis, pa.string())),
        ],
        fields=list(_UNIT_STRUCT_TYPE),
        mask=array_kernel("invert", converted_rows),
    )

    converted = rows.set_column(
        rows.schema.get_field_index(VALUE_COLUMN), VALUE_COLUMN, value_strings
    )
    return converted.set_column(
        converted.schema.get_field_index(_UNIT_COLUMN), _UNIT_COLUMN, unit_array
    )
