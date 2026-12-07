"""In-memory lookups over the coverage rows of a graph release's coverage part
(`dfo_data_tools.release.serving.views.coverage_index`).

Rows are sorted by `(variable, facet_id)`, so each variable's rows form one
contiguous block. Lookups find each requested variable's block by binary
search, filter bound roles with Arrow over those rows alone, then apply year
windows through uint64 masks. `PairRows` uses the same binary search to read
only the requested group. `dfo_data_tools.release.serving.coverage_loader.checked_index` guarantees
`n_obs` equals each row's mask popcount, so it counts years with data. For an annual
observation group that is its observation count (`dfo_data_tools.indexes.series_coverage.schema`). `role_names` maps package
role labels to graph properties.
A variable that declares one role includes `ABSENT_ENTITY` in the column of
the role it lacks, which no lookup returns as a dcid.
"""

from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, cached_property
from types import MappingProxyType
from typing import Literal, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar.rolling import ANCHOR_SHARE

from dfo_data_tools.datacommons.sdmx.query import DEFAULT_PLANNING_LANES, plan_request_chunks
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_source_scope
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage._bits import (
    bit_length64,
    lowest_set_bit_index64,
    popcount64,
)
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    COVERAGE_ROLE_AXES,
    BoundRoles,
    Estimate,
    FacetCoverage,
    FacetSpan,
    Headline,
    MissingYear,
    Role,
    SeriesSelection,
    ServedExtent,
    VariableCoverage,
    YearCount,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
    MASK_WORD_BITS,
    N_OBS_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
    RoleNames,
    YearHorizon,
)
from dfo_data_tools.indexes.series_coverage.summary import CoverageSummary
from dfo_data_tools.indexes.source_facts.held_back import (
    HELD_KINDS,
    cut_catalogue,
    held_back,
    judge,
    last_period_before,
)
from dfo_data_tools.indexes.source_facts.member_folds import is_projection
from dfo_data_tools.platform.runtime.lru_memo import LruMemo
from dfo_data_tools.platform.vocabulary.declared_roles import axis_for_role
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_log = logging.getLogger(__name__)

_NO_BINDING: BoundRoles = MappingProxyType({})
_NO_FACET_METADATA: Mapping[str, FacetMetadata] = MappingProxyType({})
# CurrencyUnit dcids are `Currency` plus an upper-case ISO 4217 code (`CurrencyUSD`).
_CURRENCY_UNIT = re.compile(r"Currency([A-Z]{3})")
# The calendar years `Headline.recent_years` counts and `elected_year` elects among, the
# latest year with data included.
_HEADLINE_YEARS = 3
# How many admitted facet sets (`ScopeAdmission.admitted_facets`) an index keeps, one per
# distinct set of provenances a catalogue admits: the unscoped catalogue's and one per source
# scope requests name. Each has at most the index's facet ids.
_ADMITTED_FACET_SETS = 64


def elected_year(series_by_year: Mapping[int, int]) -> int | None:
    """The year a `latest` read of one variable serves, based on the number of observation groups
    present in each year. Of the three calendar years ending at the newest year with data, it elects
    the newest year with at least `ANCHOR_SHARE` as many groups as the fullest year. Years omitted
    from `series_by_year` have no groups. None when no observation groups have data. A
    caller leaves out the years it does not elect among, as `CoverageIndex.elected_family_year`
    leaves out those after the index's build year.

    The counts are of observation groups before any `latest` reduction. After reduction to one year,
    the remaining groups elect again: with 44, 85 and 91 groups, the rule elects the middle year;
    the 85 groups in that year elect the newest when counted alone."""
    newest = max((year for year, series in series_by_year.items() if series > 0), default=None)
    if newest is None:
        return None
    recent = {
        year: series_by_year.get(year, 0) for year in range(newest, newest - _HEADLINE_YEARS, -1)
    }
    floor = ANCHOR_SHARE * max(recent.values())
    return next(year for year, series in recent.items() if series >= floor)


@cache
def _warn_unjudged(facet_id: str) -> None:
    """Logs, once per process, that the coverage index serves `facet_id`'s years whole: it
    lacks the facet metadata that would let it exclude years."""
    _log.warning(
        "held-back cut: coverage holds no metadata for facet %s; its years are served whole",
        facet_id,
    )


def served_through(
    *, source: str | None, method: str | None, newest: int, include: frozenset[str] = frozenset()
) -> int | None:
    """The newest year a read opting in to `include` serves of an annual facet of `source`
    under `method` whose newest year is `newest` (`served_until` at year grain): the year
    before its source's partial period when that period reaches `newest`, and None for a
    projection pair. The coverage index has annual facets alone
    (`dfo_data_tools.release.format.MASK_PERIODS`), so it cuts its years by this.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    through = served_until(source=source, method=method, newest=str(newest), include=include)
    return None if through is None else int(through)


def served_until(
    *, source: str | None, method: str | None, newest: str, include: frozenset[str] = frozenset()
) -> str | None:
    """The newest period a read opting in to `include` serves of a facet of `source` under
    `method` whose newest period is `newest`, at `newest`'s grain, by the judge a mint
    cuts its rows with (`dfo_data_tools.indexes.source_facts.held_back.judge`): `newest` when the read excludes no periods, the period before the one with its source's partial
    mark when that mark reaches `newest` (`held_back.last_period_before`: a `2025-06` mark serves a monthly facet
    through `2025-05` and an annual one through `2024`), and None for a projection pair,
    whose every period is projected. The partial mark is the bound origin catalogue's, read
    at query time, so a read opting in to `"partial"` includes the periods a default read excludes. A mark or a period the rule cannot read leaves `newest` served, as a mint serves a
    row it cannot judge.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    if include >= HELD_KINDS:
        return newest
    if "partial" in include:
        return None if is_projection(source, method) else newest
    judgement = judge(source=source, method=method, period=newest, catalogue=cut_catalogue())
    if judgement is None or not held_back(judgement, include=include):
        return newest
    if judgement.status == "projected":
        return None
    through = last_period_before(judgement, period=newest)
    return newest if through is None else through


@dataclass(frozen=True, slots=True)
class _HeldFacets:
    """Facet metadata for the period cut in `HeldBackCut.facet_cut`.

    For each facet code, `provenance` indexes its dataset in `provenances`, or
    is -1 if absent. `projected` marks projection pairs of `(provenance, measurementMethod)`.
    `unjudged` marks facets with no metadata in the index.
    """

    provenances: tuple[str, ...]
    provenance: np.ndarray
    projected: np.ndarray
    unjudged: np.ndarray


@dataclass(frozen=True, slots=True)
class ProvenanceShape:
    """The observation periods and flow axes of one provenance's coverage observation group.

    `observation_periods` has each facet's ISO 8601 period, with `None`
    for a facet that has none. `role_axes` has one set per variable: the
    flow axes of its declared roles (one axis for a one-role variable), with
    `None` for a role that `dfo_data_tools.platform.vocabulary.declared_roles.axis_for_role` places on no
    axis.
    """

    observation_periods: frozenset[str | None]
    role_axes: frozenset[frozenset[RoleAxis | None]]


def _year_counts_from_masks(
    masks_by_word: Sequence[Sequence[int]], *, horizon: YearHorizon
) -> dict[int, int]:
    """Counts rows per represented year across each mask word.

    Zero-count years are omitted. No rows yield an empty mapping.
    """
    counts: dict[int, int] = {}
    offsets = np.arange(MASK_WORD_BITS, dtype=np.uint64)
    for word, masks in enumerate(masks_by_word):
        if not masks:
            continue
        arr = np.array(masks, dtype=np.uint64)
        per_bit = ((arr[:, None] >> offsets[None, :]) & np.uint64(1)).astype(bool).sum(axis=0)
        word_start = horizon.epoch_year + MASK_WORD_BITS * word
        counts.update(
            {word_start + offset: int(count) for offset, count in enumerate(per_bit) if count}
        )
    return counts


def _mask_matrix(table: pa.Table, horizon: YearHorizon) -> np.ndarray:
    """`table`'s year-mask words as an `(rows, mask_words)` uint64 array."""
    if table.num_rows == 0:
        return np.zeros((0, horizon.mask_words), dtype=np.uint64)
    return np.column_stack(
        [
            table[name].to_numpy(zero_copy_only=False).astype(np.uint64)
            for name in horizon.mask_columns
        ]
    )


@dataclass(frozen=True, slots=True)
class _PairYears:
    """The years each `(variable, facet_id)` pair of an index has, in the index's row order:
    `masks` its `(pairs, mask_words)` uint64 year masks, `variable_codes` (non-decreasing) and
    `facet_codes` its codes in the index's key dictionaries (`CoverageIndex.years_held`)."""

    masks: np.ndarray
    variable_codes: np.ndarray
    facet_codes: np.ndarray


def _pair_year_masks(table: pa.Table, horizon: YearHorizon) -> _PairYears:
    """The years each `(variable, facet_id)` pair of one-chunk `table` has (`_PairYears`),
    OR-ed over the pair's rows. `table`'s rows sort by `(variable, facet_id)` codes
    (`_group_rows`), so each pair's rows form one run, and one `bitwise_or.reduceat` per mask
    word reads every row once."""
    if table.num_rows == 0:
        empty = np.zeros(0, dtype=np.int64)
        return _PairYears(np.zeros((0, horizon.mask_words), dtype=np.uint64), empty, empty)
    variables = _codes(table[VARIABLE_COLUMN])
    facets = _codes(table[FACET_COLUMN])
    starts = np.flatnonzero(
        np.r_[True, (variables[1:] != variables[:-1]) | (facets[1:] != facets[:-1])]
    )
    masks = np.column_stack(
        [
            np.bitwise_or.reduceat(
                table[name].to_numpy(zero_copy_only=False).astype(np.uint64, copy=False), starts
            )
            for name in horizon.mask_columns
        ]
    )
    return _PairYears(masks, variables[starts], facets[starts])


def _years_of(words: Sequence[int], horizon: YearHorizon) -> frozenset[int]:
    """The years whose bits `words`, one year mask on `horizon`, sets."""
    years: list[int] = []
    for word, value in enumerate(words):
        start = horizon.epoch_year + MASK_WORD_BITS * word
        while value:
            low = value & -value
            years.append(start + low.bit_length() - 1)
            value ^= low
    return frozenset(years)


def _series_holding(masks: np.ndarray, year: int, horizon: YearHorizon) -> int:
    """How many rows of `(rows, mask_words)` year masks have `year`. Zero for a year outside
    `horizon`. Reads one word column, so no row copy is made."""
    if not horizon.epoch_year <= year <= horizon.max_year:
        return 0
    word, bit = divmod(year - horizon.epoch_year, MASK_WORD_BITS)
    return int(np.count_nonzero(masks[:, word] & (np.uint64(1) << np.uint64(bit))))


def _holds_any(masks: np.ndarray) -> np.ndarray:
    """Whether each row of `(rows, mask_words)` year masks has a year, one word column at
    a time, which reads faster than a reduction across each row."""
    held = masks[:, 0] != 0
    for word in range(1, masks.shape[1]):
        held |= masks[:, word] != 0
    return held


def _window_words(
    horizon: YearHorizon, *, first_year: int | None, last_year: int | None
) -> np.ndarray:
    """`horizon.window_masks` as a uint64 array, one element per word."""
    return np.array(
        horizon.window_masks(first_year=first_year, last_year=last_year), dtype=np.uint64
    )


_ROLE_COLUMNS: dict[Role, str] = {"donor": DONOR_COLUMN, "recipient": RECIPIENT_COLUMN}

type SeriesKey = Literal["variable", "facet_id", "donor", "recipient"]
"""A column of a series' key (`_SERIES_KEY_COLUMNS`)."""

# Output dataclasses live in `coverage_types.py`, so type-only consumers
# avoid importing this module's numpy-dependent bit arithmetic.


# An observation group's key (`dfo_data_tools.indexes.series_coverage.schema`'s module docstring): the
# dictionary-encoded columns `CoverageIndex` stores, and the grain at which
# every row is unique.
_SERIES_KEY_COLUMNS: tuple[str, ...] = (
    VARIABLE_COLUMN,
    FACET_COLUMN,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
)


_SERIES_KEY_ORDER = (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)


def _row_series(rows: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """The distinct observation groups in `rows`, represented by one-chunk dictionary columns as
    `(series, 3)` codes of each `(variable, recipient, donor)` key in sorted order, plus each row's
    position among those groups."""
    codes = np.stack([_codes(rows[column]) for column in _SERIES_KEY_ORDER], axis=1)
    series, inverse = np.unique(codes, axis=0, return_inverse=True)
    return series, inverse.reshape(-1)


def _codes(column: pa.ChunkedArray) -> np.ndarray:
    """A one-chunk dictionary column's codes, as a numpy view over the
    chunk's index buffer (no copy)."""
    return cast("pa.DictionaryArray", column.chunk(0)).indices.to_numpy()


def _decode(dictionary: pa.Array, codes: np.ndarray) -> list[str]:
    """Returns the strings selected by `codes`, converting only `codes.size` values."""
    return cast("list[str]", dictionary.take(codes).to_pylist())


def _sort_dictionary(column: pa.ChunkedArray) -> pa.DictionaryArray:
    """Returns one array with a sorted dictionary of distinct values, so codes
    follow string order and each value has one code. A dictionary with repeated values maps every original code to the same code for that value."""
    encoded = cast("pa.DictionaryArray", column.combine_chunks())
    distinct = pc.unique(encoded.dictionary)
    ordered = distinct.take(pc.array_sort_indices(distinct))
    rank = pc.index_in(encoded.dictionary, value_set=ordered).to_numpy()
    return pa.DictionaryArray.from_arrays(pa.array(rank[encoded.indices.to_numpy()]), ordered)


def _dictionary_encode_keys(table: pa.Table) -> pa.Table:
    """Dictionary-encodes key columns over sorted dictionaries of distinct
    values, unifying dictionaries first."""
    for name in _SERIES_KEY_COLUMNS:
        column = table[name]
        if not pa.types.is_dictionary(column.type):
            column = pc.dictionary_encode(column)
        index = table.schema.get_field_index(name)
        field = pa.field(name, column.type, nullable=table.schema.field(index).nullable)
        table = table.set_column(index, field, column)
    table = table.unify_dictionaries()
    for name in _SERIES_KEY_COLUMNS:
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.schema.field(index), _sort_dictionary(table[name]))
    return table


def _group_rows(table: pa.Table) -> pa.Table:
    """Combines chunks and stably sorts by `(variable, facet_id)` when
    needed, keeping each variable and pair group contiguous for binary search.
    """
    if table.num_rows == 0:
        return table.combine_chunks()
    facet_count = len(cast("pa.DictionaryArray", table[FACET_COLUMN].chunk(0)).dictionary)
    keys = _codes(table[VARIABLE_COLUMN]).astype(np.int64) * facet_count + _codes(
        table[FACET_COLUMN]
    )
    if bool(np.all(keys[:-1] <= keys[1:])):
        return table.combine_chunks()
    return table.take(np.argsort(keys, kind="stable"))


def _run(codes: np.ndarray, code: int) -> tuple[int, int]:
    """Find the `[start, stop)` positions for `code` in sorted `codes` by binary search.

    Cast the needle to `codes`' dtype. A Python `int` needle makes `np.searchsorted`
    copy an int32 array to int64 on every call.
    """
    needle = codes.dtype.type(code)
    return (
        int(np.searchsorted(codes, needle, side="left")),
        int(np.searchsorted(codes, needle, side="right")),
    )


def _runs(codes: np.ndarray, wanted: Collection[int]) -> np.ndarray:
    """The positions every code of `wanted` occupies in `codes`, a non-decreasing code
    array, in code order: `_run` of each code, found by one binary search for all of them."""
    needles = np.fromiter(sorted(wanted), dtype=codes.dtype, count=len(wanted))
    starts = np.searchsorted(codes, needles, side="left")
    lengths = np.searchsorted(codes, needles, side="right") - starts
    # Position `k` of the result lies in run `i` and is `starts[i]` plus its offset into
    # the run, `k` less the lengths of the runs before it.
    before = np.cumsum(lengths) - lengths
    return np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - before, lengths)


def _code_lookup(column: pa.ChunkedArray) -> dict[str, int]:
    """Each value of a one-chunk dictionary column's dictionary -> its
    code. O(distinct values)."""
    dictionary = cast("pa.DictionaryArray", column.chunk(0)).dictionary
    return {name: code for code, name in enumerate(cast("list[str]", dictionary.to_pylist()))}


def _key_values(column: pa.ChunkedArray) -> list[str]:
    """Converts each dictionary value the rows use once per chunk, then
    indexes by row code.

    Over a 21,954-value dictionary, 1.6M rows take 0.02 s per key column
    versus 0.9 s for `to_pylist`, which creates a Python string per row, and
    10 rows take 0.03 ms.
    """
    values: list[str] = []
    for chunk in column.chunks:
        if not pa.types.is_dictionary(chunk.type):
            values.extend(cast("list[str]", chunk.to_pylist()))
            continue
        encoded = cast("pa.DictionaryArray", chunk)
        indices = encoded.indices.to_numpy(zero_copy_only=False)
        present = np.zeros(len(encoded.dictionary), dtype=bool)
        present[indices] = True
        used = np.flatnonzero(present)
        lookup = np.empty(len(encoded.dictionary), dtype=object)
        lookup[used] = _decode(encoded.dictionary, used)
        values.extend(lookup[indices].tolist())
    return values


def _key_is_in(column: pa.ChunkedArray, values: Iterable[str] | pa.Array) -> pa.ChunkedArray:
    """Returns a row mask for `values`, testing dictionary entries once per code.

    On 1.78M rows, this takes 3 ms without allocation. `pc.is_in` on the
    dictionary column takes 20 ms and 135 MB because it decodes every row.
    """
    value_set = values if isinstance(values, pa.Array) else pa.array(list(values), pa.string())
    chunks = []
    for chunk in column.chunks:
        if pa.types.is_dictionary(chunk.type):
            encoded = cast("pa.DictionaryArray", chunk)
            chunks.append(
                pc.take(pc.is_in(encoded.dictionary, value_set=value_set), encoded.indices)
            )
        else:
            chunks.append(pc.is_in(chunk, value_set=value_set))
    return pa.chunked_array(chunks, type=pa.bool_())


def _int_values(column: pa.ChunkedArray) -> list[int]:
    """`column`'s non-null integer values as `int`, one per row."""
    return cast("list[int]", column.to_numpy().tolist())


def _apply_window(
    table: pa.Table, *, horizon: YearHorizon, first_year: int | None, last_year: int | None
) -> pa.Table:
    """Recomputes masks and year counts within the window, dropping rows with
    no matching observations. Two open bounds return `table` unchanged.

    Bounds clamp to the horizon. A window with no overlap returns zero rows.
    """
    if first_year is None and last_year is None:
        return table
    if table.num_rows == 0:
        return table
    wmasks = _window_words(horizon, first_year=first_year, last_year=last_year)
    if not wmasks.any():
        return table.filter(pa.array([False] * table.num_rows))
    windowed = _mask_matrix(table, horizon) & wmasks
    nonzero = windowed != 0
    survives = nonzero.any(axis=1)
    windowed = windowed[survives]
    table = table.filter(pa.array(survives))
    if windowed.shape[0] == 0:
        return table
    return _with_masks(table, windowed, horizon)


def _with_masks(table: pa.Table, masks: np.ndarray, horizon: YearHorizon) -> pa.Table:
    """`table` with each row's year mask from `masks`, plus its observation count and first and last years read from those masks. Each row must have at least one set bit."""
    n_obs = popcount64(masks).sum(axis=1)
    first_years, last_years = _year_bounds(masks, horizon)
    replacements = {
        N_OBS_COLUMN: pa.array(n_obs, type=pa.uint32()),
        FIRST_YEAR_COLUMN: pa.array(first_years, type=pa.uint16()),
        LAST_YEAR_COLUMN: pa.array(last_years, type=pa.uint16()),
        **{
            name: pa.array(masks[:, word], type=pa.uint64())
            for word, name in enumerate(horizon.mask_columns)
        },
    }
    for name, column in replacements.items():
        table = table.set_column(table.schema.get_field_index(name), name, column)
    return table


def _year_bounds(masks: np.ndarray, horizon: YearHorizon) -> tuple[np.ndarray, np.ndarray]:
    """Each row's first and last year with data, from its year-mask bits. Each row must have at least one set bit."""
    nonzero = masks != 0
    rows = np.arange(masks.shape[0])
    first_word = nonzero.argmax(axis=1)
    last_word = masks.shape[1] - 1 - nonzero[:, ::-1].argmax(axis=1)
    first_offsets = lowest_set_bit_index64(masks[rows, first_word]).astype(np.int64)
    last_offsets = bit_length64(masks[rows, last_word]).astype(np.int64) - 1
    return (
        horizon.epoch_year + MASK_WORD_BITS * first_word + first_offsets,
        horizon.epoch_year + MASK_WORD_BITS * last_word + last_offsets,
    )


def _latest_year_only(masks: np.ndarray) -> np.ndarray:
    """Each row's mask with only its latest year's bit set. Each input row must have a set bit."""
    rows = np.arange(masks.shape[0])
    last_word = masks.shape[1] - 1 - (masks != 0)[:, ::-1].argmax(axis=1)
    top = bit_length64(masks[rows, last_word]).astype(np.uint64) - np.uint64(1)
    latest = np.zeros_like(masks)
    latest[rows, last_word] = np.uint64(1) << top
    return latest


@dataclass(frozen=True, slots=True)
class _ProvenanceViews:
    currencies: Mapping[str, frozenset[str]]
    shapes: Mapping[str, ProvenanceShape]


def _provenance_views(
    table: pa.Table,
    role_names: Mapping[str, RoleNames],
    facet_metadata: Mapping[str, FacetMetadata],
) -> _ProvenanceViews:
    """Each provenance's currency codes and shape, from one pass over the
    table's distinct `(variable, facet_id)` pairs.

    A pair counts when its facet has a provenance and its variable has role
    names. Both views read that one population, so every provenance with a
    currency entry also has a shape.
    """
    pairs = (
        table.select([VARIABLE_COLUMN, FACET_COLUMN])
        .group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
        .aggregate([])
    )
    codes: dict[str, set[str]] = {}
    periods: dict[str, set[str | None]] = {}
    axes: dict[str, set[frozenset[RoleAxis | None]]] = {}
    for variable, facet_id in zip(
        _key_values(pairs[VARIABLE_COLUMN]), _key_values(pairs[FACET_COLUMN]), strict=True
    ):
        metadata = facet_metadata.get(facet_id)
        names = role_names.get(variable)
        if metadata is None or metadata.provenance_id is None or names is None:
            continue
        provenance = metadata.provenance_id
        periods.setdefault(provenance, set()).add(metadata.observation_period)
        axes.setdefault(provenance, set()).add(
            frozenset(axis_for_role(role) for role in names.declared)
        )
        if (
            metadata.unit is not None
            and (match := _CURRENCY_UNIT.fullmatch(metadata.unit)) is not None
        ):
            codes.setdefault(provenance, set()).add(match.group(1))
    return _ProvenanceViews(
        currencies=MappingProxyType(
            {provenance: frozenset(found) for provenance, found in codes.items()}
        ),
        shapes=MappingProxyType(
            {
                provenance: ProvenanceShape(
                    observation_periods=frozenset(found), role_axes=frozenset(axes[provenance])
                )
                for provenance, found in periods.items()
            }
        ),
    )


_SERIES_COLUMNS = (VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN)
# The column of `CoverageIndex.series_provenances` naming the provenance filing an observation group.
_PROVENANCE_COLUMN = "provenance"


@dataclass(frozen=True, slots=True)
class KeptFacets:
    """The facets one variable's kept rows sit in (`SeriesYears.variables`).

    `groups` counts their collapse groups, the distinct `(provenance, method, unit)` of
    their metadata, the grain at which materialise collapses facets
    (`dfo_data_tools.materialise.frames.facet_collapse`) and a per-observation group read elects one group per member.
    """

    facet_ids: frozenset[str]
    groups: int


@dataclass(frozen=True, slots=True)
class SeriesYears:
    """The observation group a read serves and the years each serves (`CoverageIndex.series_years`).

    One entry per `(variable, recipient, donor)` observation group, in one order: `masks` has its
    `(series, mask_words)` uint64 year masks on the index's horizon, and `key_rows` its
    key columns, which `keys` decodes. `variables` maps each variable to the facets its
    kept rows sit in, before `latest` reduces them.
    """

    masks: np.ndarray
    key_rows: pa.Table
    variables: Mapping[str, KeptFacets]

    @property
    def series(self) -> int:
        """How many observation groups the read serves."""
        return int(self.masks.shape[0])

    @property
    def rows(self) -> int:
        """The points the read serves: each observation group's distinct years, summed."""
        return int(popcount64(self.masks).sum())

    def keys(self) -> list[tuple[str, str, str]]:
        """Each observation group's `(variable, recipient, donor)`, in order."""
        columns = (_key_values(self.key_rows[column]) for column in _SERIES_COLUMNS)
        return list(zip(*columns, strict=True))

    def year_bits(self) -> list[int]:
        """Each observation group's year mask as one integer, word `w` at bit `64 * w`, in order."""
        bits = [0] * self.series
        for word in range(self.masks.shape[1]):
            shift = MASK_WORD_BITS * word
            for i, value in enumerate(self.masks[:, word].tolist()):
                bits[i] |= value << shift
        return bits


@dataclass(frozen=True, slots=True)
class FamilyLatest:
    """The year a `latest` read serves, and the number of observation groups it serves
    (`CoverageIndex.family_latest`)."""

    year: int
    series: int


@dataclass(frozen=True, slots=True)
class _SeriesRead:
    """The one-chunk `rows` an observation group read keeps (`CoverageIndex._series_read`), and per
    `(variable, recipient, donor)` observation group, in key order, its `(series, mask_words)` year
    `masks` and the position in `rows` of its first row (`firsts`)."""

    rows: pa.Table
    masks: np.ndarray
    firsts: np.ndarray


type SeriesKeyTuple = tuple[str, str, str]
"""One series' `(variable, recipient, donor)` key, `ABSENT_ENTITY` for a role it does not
bind (`SeriesYears.keys`)."""


def series_keys(keys: Iterable[SeriesKeyTuple]) -> pa.Table:
    """A table of observation group `keys`, one `(variable, recipient, donor)` row each, in the key
    columns `LatestRead` takes."""
    columns: tuple[list[str], list[str], list[str]] = ([], [], [])
    for key in keys:
        for values, value in zip(columns, key, strict=True):
            values.append(value)
    return pa.table(
        {
            name: pa.array(values, type=pa.string())
            for name, values in zip(_SERIES_COLUMNS, columns, strict=True)
        }
    )


@dataclass(frozen=True, slots=True)
class LatestRead:
    """The observation groups observed by a `latest` read.

    Each row has `VARIABLE_COLUMN`, `RECIPIENT_COLUMN` and `DONOR_COLUMN`
    (`series_keys`). `ABSENT_ENTITY` marks an unbound role.

    `served` lists groups present in the cross-section after all filters.
    `read` lists groups fetched successfully. A group in `read` and absent
    from `served` is known absent in the served year. Keep the index's dates
    for groups that were skipped or whose dispatch failed. A mint reads all
    selected groups and passes `read=None`.
    """

    served: pa.Table
    read: pa.Table | None = None

    def holding(self, keys: pa.Table, indexed: np.ndarray) -> np.ndarray:
        """Whether each observation group of `keys`, a table of the same key columns, has the year
        read: served when the read read it, else as `indexed`, whether the index dates it in
        the year, says. Matched in Arrow and numpy, decoding no key."""
        holding = _keys_in(keys, self.served)
        if self.read is None:
            return holding
        return np.where(_keys_in(keys, self.read), holding, indexed)


def _keys_in(keys: pa.Table, among: pa.Table) -> np.ndarray:
    """Whether each row of `keys` is a row of `among`, both tables of the observation group key columns,
    each plain or dictionary-encoded. Each column's values are coded against `among`'s
    distinct values and the codes packed into one integer per row."""
    found = np.zeros(keys.num_rows, dtype=bool)
    if not keys.num_rows or not among.num_rows:
        return found
    key_codes: list[np.ndarray] = []
    among_codes: list[np.ndarray] = []
    widths: list[int] = []
    valid = np.ones(keys.num_rows, dtype=bool)
    for column in _SERIES_COLUMNS:
        values = _column_values(among[column])
        codes = _codes_in(keys[column], values)
        valid &= codes >= 0
        key_codes.append(np.maximum(codes, 0))
        among_codes.append(np.maximum(_codes_in(among[column], values), 0))
        widths.append(len(values))
    if _fits(widths):
        packed = _pack(key_codes, widths)
        found = np.isin(packed, _pack(among_codes, widths))
    else:
        stacked = np.ascontiguousarray(np.stack(key_codes, axis=1))
        rows = np.ascontiguousarray(np.stack(among_codes, axis=1))
        row_type = np.dtype((np.void, stacked.dtype.itemsize * stacked.shape[1]))
        found = np.isin(stacked.view(row_type).ravel(), rows.view(row_type).ravel())
    return found & valid


def _column_values(column: pa.ChunkedArray) -> pa.Array:
    """The distinct values of a key column, plain or dictionary-encoded, as strings: each
    dictionary chunk's dictionary, a superset of the values it uses."""
    chunks = [
        cast("pa.DictionaryArray", chunk).dictionary
        if pa.types.is_dictionary(chunk.type)
        else chunk
        for chunk in column.chunks
    ]
    if not chunks:
        return pa.array([], type=pa.string())
    return cast(
        "pa.Array", pc.unique(pa.chunked_array([chunk.cast(pa.string()) for chunk in chunks]))
    )


def _codes_in(column: pa.ChunkedArray, values: pa.Array) -> np.ndarray:
    """Each row's position in `values`, -1 where `values` lacks it or the row is null. A
    dictionary chunk is coded once per dictionary entry."""
    coded: list[np.ndarray] = []
    for chunk in column.chunks:
        if pa.types.is_dictionary(chunk.type) and chunk.null_count == 0:
            encoded = cast("pa.DictionaryArray", chunk)
            lookup = _positions(encoded.dictionary.cast(pa.string()), values)
            coded.append(lookup[encoded.indices.to_numpy(zero_copy_only=False)])
        else:
            coded.append(_positions(chunk.cast(pa.string()), values))
    if not coded:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(coded)


def _positions(array: pa.Array, values: pa.Array) -> np.ndarray:
    """Each entry's position in `values` as int64, -1 for an entry absent or null."""
    return (
        pc.index_in(array, value_set=values)
        .fill_null(-1)
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )


def _series_key_table(rows: pa.Table, series: np.ndarray) -> pa.Table:
    """The `(variable, recipient, donor)` keys of `series`, codes into `rows`' one-chunk
    dictionary columns (`_row_series`), as a table of dictionary columns over `rows`'
    dictionaries, decoding no key."""
    return pa.table(
        {
            column: pa.DictionaryArray.from_arrays(
                series[:, position].astype(np.int32),
                cast("pa.DictionaryArray", rows[column].chunk(0)).dictionary,
            )
            for position, column in enumerate(_SERIES_KEY_ORDER)
        }
    )


def missing_year(
    keys: pa.Table,
    masks: np.ndarray,
    *,
    latest_read: LatestRead | None,
    year: int,
    horizon: YearHorizon,
) -> MissingYear | None:
    """Find selected observation groups omitted from the `latest` cross-section for `year`.

    `keys` has one row per selected group. `masks` has each group's
    `(series, mask_words)` year mask after the period cut. `latest_read`
    records the read outcome. Use the read's result for observed groups
    and the index for unread groups or when `latest_read` is None.

    Date each missing group at its newest indexed year before `year`.
    Groups with values only after `year` are omitted. `recent_years` counts
    them in the years they occur. Served groups absent from the index also
    have no usable date. Return None if no group is missing with an older date.

    Search and Datasets use this calculation via `CoverageIndex.missing_at`
    and `CoverageIndex.headline`. A mint reads all selected groups. Search's
    per-pair preview includes successful dispatches and its bulk preview
    includes the pairs it dispatched.
    """
    if not keys.num_rows:
        return None
    indexed = _year_only_words(masks, year, horizon).any(axis=1)
    holding = indexed if latest_read is None else latest_read.holding(keys, indexed)
    before = masks[~holding] & _window_words(horizon, first_year=None, last_year=year - 1)
    lacking = before[before.any(axis=1)]
    if not len(lacking):
        return None
    latest = _year_bounds(lacking, horizon)[1]
    return MissingYear(
        series=len(lacking), start_year=int(latest.min()), end_year=int(latest.max())
    )


def _year_only_words(masks: np.ndarray, year: int, horizon: YearHorizon) -> np.ndarray:
    """Each row of `(rows, mask_words)` year masks keeping only `year`'s bit: zero for a row
    with no observation in `year`, and for a year outside `horizon`."""
    only = np.zeros_like(masks)
    if horizon.epoch_year <= year <= horizon.max_year:
        word, bit = divmod(year - horizon.epoch_year, MASK_WORD_BITS)
        only[:, word] = masks[:, word] & (np.uint64(1) << np.uint64(bit))
    return only


type KeptYears = Callable[[str, str], Collection[int] | None]
"""The years a series keeps, given its recipient and donor dcids (`ABSENT_ENTITY` for a role
it does not bind), None for every year it serves (`CoverageIndex.series_years`)."""


def _at_variable_latest(masks: np.ndarray, variable_codes: np.ndarray) -> np.ndarray:
    """Whether each observation group's latest-year-only mask (`_latest_year_only`) has its
    variable's latest year across `masks`. `variable_codes` gives each observation group's variable,
    the observation group grouped by it."""
    words = masks.shape[1]
    last_word = words - 1 - (masks != 0)[:, ::-1].argmax(axis=1)
    rows = np.arange(masks.shape[0])
    bit = last_word.astype(np.int64) * MASK_WORD_BITS + bit_length64(masks[rows, last_word]).astype(
        np.int64
    )
    starts = np.flatnonzero(np.r_[True, variable_codes[1:] != variable_codes[:-1]])
    latest = np.maximum.reduceat(bit, starts)
    return bit == np.repeat(latest, np.diff(np.r_[starts, masks.shape[0]]))


def _fits(widths: Sequence[int]) -> bool:
    """Whether codes below `widths` pack into one non-negative int64 (`_pack`)."""
    product = 1
    for width in widths:
        product *= max(width, 1)
    return product < 2**62


def _pack(columns: Sequence[np.ndarray], widths: Sequence[int]) -> np.ndarray:
    """One int64 per row of `columns`, codes each below its width, ordered as the rows sort
    lexicographically (`_fits`)."""
    keys = np.zeros(columns[0].shape[0], dtype=np.int64)
    for column, width in zip(columns, widths, strict=True):
        keys *= np.int64(max(width, 1))
        keys += column
    return keys


def _dense_keys(
    columns: Sequence[np.ndarray], widths: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """One dense code per row of `columns`, codes each below its width, equal exactly where
    the rows are and ordered as the rows sort, and the distinct rows by code as a
    `(codes, len(columns))` matrix. One int64 sort where the codes pack (`_fits`), else a
    row-matrix sort."""
    if not _fits(widths):
        rows, inverse = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)
        return inverse.reshape(-1), rows
    distinct, inverse = np.unique(_pack(columns, widths), return_inverse=True)
    rows = np.empty((distinct.shape[0], len(columns)), dtype=np.int64)
    rest = distinct
    for position in range(len(columns) - 1, -1, -1):
        width = max(widths[position], 1)
        rows[:, position] = rest % width
        rest = rest // width
    return inverse.reshape(-1), rows


def _distinct(values: np.ndarray) -> np.ndarray:
    """The distinct values of `values`, a sorted array."""
    return values[np.r_[True, values[1:] != values[:-1]]] if values.size else values


def _runs_of(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct values of `values`, a sorted array, and how many times each occurs.
    `np.unique` hashes before it sorts, several times slower on a million int64s."""
    if not values.size:
        return values, values.astype(np.int64)
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    return values[starts], np.diff(np.r_[starts, values.size])


@dataclass(frozen=True, slots=True)
class _FilerCounts:
    """`_filer_counts`' result: per distinct `(key, filer)`, sorted, the key (`keys`), the
    filer (`filers`), the distinct variables the filer files at the key (`series`) and those
    any filer files there (`key_series`); per query matching a coverage observation group, the query's
    position (`observed`) and the observation group's filer (`observed_filers`), one per distinct filer."""

    keys: np.ndarray
    filers: np.ndarray
    series: np.ndarray
    key_series: np.ndarray
    observed: np.ndarray
    observed_filers: np.ndarray


def _filer_counts(
    keys: np.ndarray,
    variables: np.ndarray,
    filers: np.ndarray,
    *,
    widths: tuple[int, int, int],
    query_keys: np.ndarray,
    query_variables: np.ndarray,
) -> _FilerCounts:
    """Counts filers over one row per coverage row of dense key, variable and filer codes,
    each below its width in `widths`, and matches each query, a key and variable (a negative
    key matching none), to the filers of its observation group (`_FilerCounts`).

    The rows pack into one int64 each and sort once. The per-filer counts sort once more, and
    each query is a binary search into the sorted rows. The working set is a few int64 arrays
    of the rows, and the matches have at most one row per query and filer."""
    width_key, width_variable, width_filer = (max(width, 1) for width in widths)
    assert width_key * width_variable * width_filer < 2**62, (
        f"{width_key} keys, {width_variable} variables and {width_filer} filers overflow an "
        "int64 series code"
    )
    series = _distinct(np.sort((keys * width_variable + variables) * width_filer + filers))
    pairs = series // width_filer
    filer = series % width_filer
    del series
    key_ids, key_counts = _runs_of(_distinct(pairs) // width_variable)
    per_filer, counts = _runs_of(np.sort((pairs // width_variable) * width_filer + filer))
    per_key = per_filer // width_filer
    wanted = query_keys * width_variable + query_variables
    starts = np.searchsorted(pairs, wanted, side="left")
    lengths = np.searchsorted(pairs, wanted, side="right") - starts
    owner = np.repeat(np.arange(wanted.shape[0], dtype=np.int64), lengths)
    before = np.cumsum(lengths) - lengths
    matched = np.arange(int(lengths.sum()), dtype=np.int64) + np.repeat(starts - before, lengths)
    return _FilerCounts(
        keys=per_key,
        filers=per_filer % width_filer,
        series=counts,
        key_series=key_counts[np.searchsorted(key_ids, per_key)],
        observed=owner,
        observed_filers=filer[matched],
    )


def _found_codes(values: pa.ChunkedArray, column: pa.ChunkedArray) -> np.ndarray:
    """The code for each value in the one-chunk dictionary column `column`. A null or absent value
    maps to -1."""
    dictionary = cast("pa.DictionaryArray", column.chunk(0)).dictionary
    found = pc.index_in(values.combine_chunks(), value_set=dictionary)
    return (
        cast("pa.Int32Array", pc.fill_null(found, pa.scalar(-1, pa.int32())))
        .to_numpy(zero_copy_only=False)
        .astype(np.int64)
    )


_SERIES_FILER_COUNTS = pa.schema(
    [
        ("group", pa.int64()),
        (DONOR_COLUMN, pa.string()),
        (RECIPIENT_COLUMN, pa.string()),
        (_PROVENANCE_COLUMN, pa.string()),
        ("series", pa.int64()),
        ("key_series", pa.int64()),
    ]
)
_OBSERVED_SERIES = pa.schema(
    [(VARIABLE_COLUMN, pa.string()), (DONOR_COLUMN, pa.string()), (RECIPIENT_COLUMN, pa.string())]
)
_OBSERVED_FILERS = pa.schema([("observed", pa.int64()), (_PROVENANCE_COLUMN, pa.string())])


@dataclass(frozen=True, slots=True)
class SeriesFilers:
    """`CoverageIndex.series_filers`' result: the filer counts per group and key (`counts`)
    and the filers of each observed observation group (`observed`)."""

    counts: pa.Table
    observed: pa.Table


@dataclass(frozen=True, slots=True, eq=False)
class CoverageRows:
    """The row store of a `CoverageIndex`: the coverage table dictionary-encoded and sorted by
    `(variable, facet_id)` codes (`table`), the code lookups and code columns read off it,
    and each `(variable, facet_id)` pair's OR-ed year masks (`pair_years`)."""

    table: pa.Table
    horizon: YearHorizon
    variable_codes: dict[str, int]
    variable_code_column: np.ndarray
    role_code_columns: dict[Role, np.ndarray]
    facet_codes: dict[str, int]
    facet_ids: pa.Array
    pair_years: _PairYears

    @classmethod
    def from_table(cls, table: pa.Table, horizon: YearHorizon) -> CoverageRows:
        """Dictionary-encodes `table`'s key columns, sorts its rows by `(variable, facet_id)`
        and ORs each pair's year masks into one (`_pair_year_masks`).

        Raises `ValueError` if mask columns differ from `horizon` or a
        `(variable, facet_id, donor, recipient)` key repeats.
        """
        mask_columns = tuple(name for name in table.column_names if name.startswith("year_mask"))
        if mask_columns != horizon.mask_columns:
            raise ValueError(
                f"coverage table carries year-mask columns {list(mask_columns)}, but its "
                f"horizon ({horizon.mask_words} word(s) from {horizon.epoch_year}) names "
                f"{list(horizon.mask_columns)}"
            )
        table = _group_rows(_dictionary_encode_keys(table))
        variable_codes = _code_lookup(table[VARIABLE_COLUMN])
        # Non-decreasing after `_group_rows`, so `_run` finds a variable's rows.
        variable_code_column = _codes(table[VARIABLE_COLUMN])
        # Each row's code on each role column, which `positions` reads.
        role_code_columns = {role: _codes(table[column]) for role, column in _ROLE_COLUMNS.items()}
        facet_codes = _code_lookup(table[FACET_COLUMN])
        facet_ids = cast("pa.DictionaryArray", table[FACET_COLUMN].chunk(0)).dictionary
        pair_years = _pair_year_masks(table, horizon)
        distinct = table.group_by(list(_SERIES_KEY_COLUMNS)).aggregate([]).num_rows
        if distinct != table.num_rows:
            raise ValueError(
                f"coverage table has {table.num_rows - distinct} row(s) repeating a "
                f"(variable, facet_id, donor, recipient) key already present; the building "
                "job writes one row per series"
            )
        return cls(
            table=table,
            horizon=horizon,
            variable_codes=variable_codes,
            variable_code_column=variable_code_column,
            role_code_columns=role_code_columns,
            facet_codes=facet_codes,
            facet_ids=facet_ids,
            pair_years=pair_years,
        )

    def positions(self, variables: Collection[str], bound: BoundRoles) -> np.ndarray:
        """The positions of the rows of `variables` surviving `bound`, in table order.

        Takes each known variable's row positions in code order and keeps those whose
        code on each bound role is one of the role's dcids, read off the role column's
        codes, so only the surviving rows are copied. Unknown variables contribute no
        rows."""
        codes = {self.variable_codes[v] for v in variables if v in self.variable_codes}
        positions = _runs(self.variable_code_column, codes)
        for role, column in _ROLE_COLUMNS.items():
            if role in bound and len(positions):
                encoded = cast("pa.DictionaryArray", self.table[column].chunk(0))
                wanted = pc.is_in(
                    encoded.dictionary, value_set=pa.array(list(bound[role]), pa.string())
                ).to_numpy(zero_copy_only=False)
                hits = wanted[self.role_code_columns[role][positions]]
                positions = positions[np.flatnonzero(hits)]
        return positions


class ScopeAdmission:
    """The facets of a `CoverageIndex` that the bound catalogue admits: the index's facet ids
    by provenance, and the ids of each distinct admitted set (`_ADMITTED_FACET_SETS`)."""

    __slots__ = ("_admitted_facet_sets", "_facets_by_provenance")

    def __init__(self, facet_metadata: Mapping[str, FacetMetadata]) -> None:
        facets_by_provenance: dict[str | None, list[str]] = {}
        for facet_id, metadata in facet_metadata.items():
            facets_by_provenance.setdefault(metadata.provenance_id, []).append(facet_id)
        self._facets_by_provenance = facets_by_provenance
        self._admitted_facet_sets: LruMemo[tuple[bool, frozenset[str]], pa.Array] = LruMemo(
            _ADMITTED_FACET_SETS
        )

    def admitted_facets(self, admits: Callable[[str], bool], *, unattributed: bool) -> pa.Array:
        """The ids of the facets whose provenance `admits` admits, and, with `unattributed`,
        of those with no provenance. The catalogue judges each of the index's provenances
        once a call, and the ids of each distinct admitted set are kept
        (`_ADMITTED_FACET_SETS`)."""
        admitted = frozenset(
            provenance
            for provenance in self._facets_by_provenance
            if provenance is not None and admits(provenance)
        )
        key = (unattributed, admitted)
        found = self._admitted_facet_sets.get(key)
        if found is None:
            kept = (*admitted, None) if unattributed else admitted
            found = pa.array(
                [
                    facet_id
                    for provenance in kept
                    for facet_id in self._facets_by_provenance.get(provenance, ())
                ],
                type=pa.string(),
            )
            self._admitted_facet_sets.put(key, found)
        return found

    def admit_scoped(self, rows: pa.Table) -> pa.Table:
        """Keeps only facets the request's source-scoped catalogue admits per observation group.

        Coverage rows are role-bearing.  A source is admitted at the grain at
        which it is served: a complete `(variable, recipient, donor)` observation group.
        Applying that rule after role bindings preserves a named request's
        bound pairs.  Every provenance the scoped catalogue admits is kept,
        whichever origin it comes from, and the facet election chooses between
        DFO and base (`dfo_data_tools.materialise.facets.facets.dfo_precedence`).

        an observation group's admission judges each of its provenances alone
        (`Catalogue.admits_in_scope`), so a row survives exactly when its facet has a
        provenance the catalogue admits in scope, and the rows are filtered by facet in one
        pass (`admitted_facets`).
        """
        if rows.num_rows == 0 or current_source_scope() is None:
            return rows
        admitted = self.admitted_facets(current_catalogue().admits_in_scope, unattributed=False)
        return rows.filter(_key_is_in(rows[FACET_COLUMN], admitted))


class HeldBackCut:
    """The held-back period cut of a `CoverageIndex`'s rows: the years a read's `include`
    setting removes for each row's facet, judged from the index's facet ids (`_facet_ids`)
    and metadata under the bound release's code index."""

    __slots__ = ("_facet_ids", "_facet_metadata", "_held_facets_by_index", "_horizon")

    def __init__(
        self,
        *,
        facet_ids: pa.Array,
        facet_metadata: Mapping[str, FacetMetadata],
        horizon: YearHorizon,
    ) -> None:
        self._facet_ids = facet_ids
        self._facet_metadata = facet_metadata
        self._horizon = horizon
        # `held_facets` per code index in a weak index-keyed cache, so an entry goes when its
        # index or this view is collected. A release swap can hand this index to a release
        # with another code index (`dfo_data_tools.release.serving.service.ViewReuse`), so the mapping is the
        # bound index's.
        self._held_facets_by_index: weakref.WeakKeyDictionary[CodeIndex, _HeldFacets] = (
            weakref.WeakKeyDictionary()
        )

    def cut(
        self, rows: pa.Table, masks: np.ndarray, include: frozenset[str]
    ) -> tuple[pa.Table, np.ndarray]:
        """One-chunk `rows` and `masks`, their `(rows, mask_words)` year masks, excluding years the read's `include` setting removes for each row's facet (`facet_cut`)
        and rows left with no year. `masks` is cut in place."""
        if include >= HELD_KINDS or masks.shape[0] == 0:
            return rows, masks
        cut = self.facet_cut(
            self._index_facet_codes(cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))),
            masks,
            include,
        )
        kept = _holds_any(cut)
        if kept.all():
            return rows, cut
        return rows.filter(pa.array(kept)).combine_chunks(), cut[kept]

    def cut_rows(self, rows: pa.Table, include: frozenset[str]) -> pa.Table:
        """`rows` after `cut` excludes years removed by the read's `include` setting, with
        each row's observation count and first and last years read from the years left, and
        less the rows left with no year."""
        if include >= HELD_KINDS:
            return rows
        rows = rows.combine_chunks()
        rows, masks = self.cut(rows, _mask_matrix(rows, self._horizon), include)
        return _with_masks(rows, masks, self._horizon) if rows.num_rows else rows

    def _index_facet_codes(self, facets: pa.DictionaryArray) -> np.ndarray:
        """Each row's facet code in the index's facet dictionary (`_facet_ids`). Rows taken
        from the index keep its dictionary, so their codes are those already."""
        codes = facets.indices.to_numpy(zero_copy_only=False)
        dictionary = facets.dictionary
        if len(dictionary) == len(self._facet_ids) and all(
            mine.address == theirs.address
            for mine, theirs in zip(dictionary.buffers(), self._facet_ids.buffers(), strict=True)
            if mine is not None and theirs is not None
        ):
            return codes
        remap = pc.index_in(dictionary, value_set=self._facet_ids).to_numpy(zero_copy_only=False)
        return remap[codes]

    def held_facets(self) -> _HeldFacets:
        """What the exclusion cut reads of each facet of `_facet_ids` under the bound
        release's code index (`dfo_data_tools.indexes.code_index.model.shared.get_index`), built once per code index.
        Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` when no release is bound."""
        index = get_index()
        found = self._held_facets_by_index.get(index)
        if found is None:
            found = self._held_facets_under(index)
            self._held_facets_by_index[index] = found
        return found

    def _held_facets_under(self, index: CodeIndex) -> _HeldFacets:
        """What the exclusion cut reads of each facet of `_facet_ids`, from its metadata
        (`_HeldFacets`). A facet's provenance is its dataset's id in `index`
        (`CodeIndex.dataset_of`), as a mint's rows include it, so every member of a declared
        dataset is cut at the dataset's earliest member mark."""
        provenances: dict[str, int] = {}
        provenance = np.full(len(self._facet_ids), -1, dtype=np.int64)
        projected = np.zeros(len(self._facet_ids), dtype=bool)
        unjudged = np.ones(len(self._facet_ids), dtype=bool)
        for code, facet_id in enumerate(cast("list[str]", self._facet_ids.to_pylist())):
            metadata = self._facet_metadata.get(facet_id)
            if metadata is None:
                continue
            unjudged[code] = False
            projected[code] = is_projection(metadata.provenance_id, metadata.measurement_method)
            if metadata.provenance_id is not None:
                dataset = index.dataset_of(metadata.provenance_id)
                provenance[code] = provenances.setdefault(dataset, len(provenances))
        return _HeldFacets(
            provenances=tuple(provenances),
            provenance=provenance,
            projected=projected,
            unjudged=unjudged,
        )

    def facet_cut(
        self, codes: np.ndarray, masks: np.ndarray, include: frozenset[str]
    ) -> np.ndarray:
        """Clear excluded periods in `masks` in place with one AND per row.

        A row's facet is `_facet_ids` at `codes[row]`. For a projection facet, keep
        all years if `include` contains `"projected"`, otherwise none
        (`member_folds.is_projection`). For other facets, keep every year before
        its provenance's partial period (`served_through`), unless `include`
        contains `"partial"`. Check each provenance once at the horizon's last year.
        This gives the same cut as checking the facet's latest year. A mark beyond
        that year has no effect, and a mark at or before it excludes from the mark on.
        Keep facets with no metadata. Skip the catalogue if no judged facet has a year.

        Raises:
            CatalogueNotBound: `include` omits `"partial"`, at least one judged facet
                has a year, and no origin catalogue is bound (`held_back.cut_catalogue`).
        """
        facets = self.held_facets()
        # A read has thousands of rows of a few facets, so each limit is judged once per
        # facet the read has (`present`), and each row reads its facet's by its slot.
        seen = np.zeros(len(facets.unjudged), dtype=bool)
        seen[codes] = True
        present = np.flatnonzero(seen)
        unjudged = facets.unjudged[present]
        for code in present[unjudged].tolist():
            _warn_unjudged(cast(str, self._facet_ids[code].as_py()))
        if unjudged.all() or not (_holds_any(masks) & ~facets.unjudged[codes]).any():
            return masks
        # One limit row per provenance, and a last one, all years, that code -1 (no
        # provenance) reads.
        limits = np.full(
            (len(facets.provenances) + 1, self._horizon.mask_words),
            np.iinfo(np.uint64).max,
            dtype=np.uint64,
        )
        projected = facets.projected[present]
        # A projection facet is judged a projection whatever its period, so its provenance's
        # partial period never cuts it.
        present_provenances = np.where(projected, -1, facets.provenance[present])
        if "partial" not in include:
            cut_catalogue()
            newest = self._horizon.max_year
            for code in np.unique(present_provenances[present_provenances >= 0]).tolist():
                through = served_through(
                    source=facets.provenances[code],
                    method=None,
                    newest=newest,
                    include=include | {"projected"},
                )
                if through is not None and through < newest:
                    limits[code] = _window_words(self._horizon, first_year=None, last_year=through)
        present_limits = limits[present_provenances]
        if "projected" not in include:
            present_limits[projected] = 0
        if (present_limits == np.iinfo(np.uint64).max).all():
            return masks
        slot = np.zeros(len(seen), dtype=np.intp)
        slot[present] = np.arange(len(present))
        rows = slot[codes]
        for word in range(masks.shape[1]):
            masks[:, word] &= present_limits[:, word][rows]
        return masks


class FilerReads:
    """The filer reads of a `CoverageIndex`: which member provenances file its rows, read
    over the row store (`CoverageRows`) and the facet metadata, with the per-facet
    provenance arrays built once per index."""

    def __init__(self, rows: CoverageRows, facet_metadata: Mapping[str, FacetMetadata]) -> None:
        self._rows = rows
        self._facet_metadata = facet_metadata

    def provenance_years(self, provenance: str) -> frozenset[int]:
        """See `CoverageIndex.provenance_years`."""
        return self._provenance_years.get(provenance, frozenset())

    @cached_property
    def _provenance_years(self) -> Mapping[str, frozenset[int]]:
        """Each facet provenance's years, the OR of the year masks of every
        `(variable, facet_id)` pair (`_pair_year_masks`) whose facet metadata names it, built
        once per index. A facet's provenance is its `FacetMetadata.provenance_id`, a
        declared dataset's member provenance and not the dataset, and a facet with no metadata
        or no provenance adds to none."""
        pairs = self._rows.pair_years
        facet_provenances: dict[str, int] = {}
        facet_provenance = np.full(len(self._rows.facet_ids), -1, dtype=np.int64)
        for code, facet_id in enumerate(cast("list[str]", self._rows.facet_ids.to_pylist())):
            metadata = self._facet_metadata.get(facet_id)
            if metadata is not None and metadata.provenance_id is not None:
                facet_provenance[code] = facet_provenances.setdefault(
                    metadata.provenance_id, len(facet_provenances)
                )
        row_provenance = facet_provenance[pairs.facet_codes]
        named = row_provenance >= 0
        order = np.argsort(row_provenance[named], kind="stable")
        provenance_codes = row_provenance[named][order]
        if provenance_codes.size == 0:
            return MappingProxyType({})
        masks = pairs.masks[named][order]
        starts = np.flatnonzero(np.r_[True, provenance_codes[1:] != provenance_codes[:-1]])
        held = np.bitwise_or.reduceat(masks, starts, axis=0)
        names = list(facet_provenances)
        return MappingProxyType(
            {
                names[int(provenance_codes[start])]: _years_of(words.tolist(), self._rows.horizon)
                for start, words in zip(starts.tolist(), held, strict=True)
            }
        )

    def series_provenances(self, *, variables: Collection[str], bound: BoundRoles) -> pa.Table:
        """See `CoverageIndex.series_provenances`."""
        rows = self._rows.table.take(self._rows.positions(variables, bound)).combine_chunks()
        facet_codes = _codes(rows[FACET_COLUMN]) if rows.num_rows else np.zeros(0, np.int64)
        return (
            pa.table(
                {
                    VARIABLE_COLUMN: pc.cast(rows[VARIABLE_COLUMN], pa.string()),
                    DONOR_COLUMN: pc.cast(rows[DONOR_COLUMN], pa.string()),
                    RECIPIENT_COLUMN: pc.cast(rows[RECIPIENT_COLUMN], pa.string()),
                    _PROVENANCE_COLUMN: self._facet_provenance_ids.take(facet_codes),
                }
            )
            .group_by(
                [VARIABLE_COLUMN, DONOR_COLUMN, RECIPIENT_COLUMN, _PROVENANCE_COLUMN],
                use_threads=False,
            )
            .aggregate([])
        )

    def series_filers(
        self,
        *,
        variables: Mapping[str, int],
        provenances: Collection[str],
        bound: BoundRoles,
        open_roles: Collection[Role],
        observed: pa.Table | None,
    ) -> SeriesFilers:
        """See `CoverageIndex.series_filers`."""
        filers = sorted(provenances)
        unattributed = len(filers)
        names = pa.array([*filers, None], pa.string())
        queries = observed if observed is not None else _OBSERVED_SERIES.empty_table()
        positions = self._rows.positions(variables, bound)
        filer = self._facet_filers(tuple(filers))[_codes(self._rows.table[FACET_COLUMN])[positions]]
        positions, filer = positions[filer >= 0], filer[filer >= 0]
        if positions.size == 0:
            return SeriesFilers(
                counts=_SERIES_FILER_COUNTS.empty_table(), observed=_OBSERVED_FILERS.empty_table()
            )
        # One slot past the codes reads -1, the group of a query variable the index lacks.
        group_of = np.full(len(self._rows.variable_codes) + 1, -1, dtype=np.int64)
        for variable, group in variables.items():
            if (code := self._rows.variable_codes.get(variable)) is not None:
                group_of[code] = group
        variable_codes = self._rows.variable_code_column[positions].astype(np.int64)
        query_variables = _found_codes(queries[VARIABLE_COLUMN], self._rows.table[VARIABLE_COLUMN])
        columns = [group_of[variable_codes]]
        query_columns = [group_of[query_variables]]
        dictionaries: list[pa.Array] = []
        for role, column in _ROLE_COLUMNS.items():
            dictionaries.append(
                cast("pa.DictionaryArray", self._rows.table[column].chunk(0)).dictionary
            )
            if role in open_roles:
                columns.append(np.zeros(positions.size, dtype=np.int64))
                query_columns.append(np.zeros(queries.num_rows, dtype=np.int64))
            else:
                columns.append(_codes(self._rows.table[column])[positions].astype(np.int64))
                query_columns.append(_found_codes(queries[column], self._rows.table[column]))
        valid = np.logical_and.reduce([code >= 0 for code in query_columns]) & (
            query_variables >= 0
        )
        rows = positions.size
        del positions
        # Each column is dropped once its keyed copy has it, since a million coverage rows
        # cost 8 MB a column.
        keyed: list[np.ndarray] = []
        while columns:
            keyed.append(np.concatenate([columns.pop(0), query_columns.pop(0)[valid]]))
        dense, key_rows = _dense_keys(
            keyed, (max(variables.values(), default=0) + 1, *(len(d) for d in dictionaries))
        )
        del keyed
        query_keys = np.full(queries.num_rows, -1, dtype=np.int64)
        query_keys[valid] = dense[rows:]
        found = _filer_counts(
            dense[:rows],
            variable_codes,
            filer,
            widths=(key_rows.shape[0], len(self._rows.variable_codes), unattributed + 1),
            query_keys=query_keys,
            query_variables=np.where(valid, query_variables, 0),
        )
        roles: dict[str, pa.Array] = {}
        for position, (role, column) in enumerate(_ROLE_COLUMNS.items(), start=1):
            roles[column] = (
                pa.nulls(found.keys.size, pa.string())
                if role in open_roles
                else pc.cast(
                    dictionaries[position - 1].take(key_rows[found.keys, position]), pa.string()
                )
            )
        return SeriesFilers(
            counts=pa.table(
                {
                    "group": pa.array(key_rows[found.keys, 0], pa.int64()),
                    DONOR_COLUMN: roles[DONOR_COLUMN],
                    RECIPIENT_COLUMN: roles[RECIPIENT_COLUMN],
                    _PROVENANCE_COLUMN: names.take(found.filers),
                    "series": pa.array(found.series, pa.int64()),
                    "key_series": pa.array(found.key_series, pa.int64()),
                },
                schema=_SERIES_FILER_COUNTS,
            ),
            observed=pa.table(
                {
                    "observed": pa.array(found.observed, pa.int64()),
                    _PROVENANCE_COLUMN: names.take(found.observed_filers),
                },
                schema=_OBSERVED_FILERS,
            ),
        )

    def filers(self, *, variables: Collection[str], bound: BoundRoles) -> frozenset[str | None]:
        """See `CoverageIndex.filers`."""
        positions = self._rows.positions(variables, bound)
        filed = np.zeros(len(self._rows.facet_ids), dtype=np.bool_)
        filed[_codes(self._rows.table[FACET_COLUMN])[positions]] = True
        named = self._named_provenances
        codes = np.unique(self._facet_filers(named)[filed]).tolist()
        return frozenset(named[code] if code < len(named) else None for code in codes)

    @cached_property
    def _named_provenances(self) -> tuple[str, ...]:
        """The distinct provenances the facets name (`_facet_provenance_ids`), sorted."""
        return tuple(
            sorted(cast("list[str]", pc.unique(self._facet_provenance_ids.drop_null()).to_pylist()))
        )

    def _facet_filers(self, filers: tuple[str, ...]) -> np.ndarray:
        """Each facet's filer code by facet code: its provenance's position in `filers`,
        `len(filers)` for a facet naming no provenance, -1 for one naming another."""
        found = pc.index_in(self._facet_provenance_ids, value_set=pa.array(filers, pa.string()))
        unnamed = pc.is_null(self._facet_provenance_ids).to_numpy(zero_copy_only=False)
        codes = cast("pa.Int32Array", pc.fill_null(found, pa.scalar(-1, pa.int32()))).to_numpy(
            zero_copy_only=False
        )
        return np.where(unnamed, len(filers), codes).astype(np.int64)

    @cached_property
    def _facet_provenance_ids(self) -> pa.Array:
        """Each facet's `FacetMetadata.provenance_id` by facet code, null for a facet with no
        metadata."""
        return pa.array(
            [
                metadata.provenance_id if (metadata := self._facet_metadata.get(facet)) else None
                for facet in cast("list[str]", self._rows.facet_ids.to_pylist())
            ],
            pa.string(),
        )


def served_row_mask(
    rows: pa.Table,
    served: Iterable[tuple[str, str, str | None, str | None]],
    *,
    variable_codes: Mapping[str, int],
    facet_codes: Mapping[str, int],
) -> np.ndarray:
    """Whether each of `rows` matches a `served` pattern. A pattern naming no role tests
    one combined (variable, facet) code per row; a pattern naming a recipient, or a
    recipient and a provider, also tests those rows' dcids."""
    width = len(facet_codes) + 1
    any_pair: list[int] = []
    by_pair: set[tuple[int, str | None, str | None]] = set()
    for variable, facet_id, recipient, donor in served:
        variable_code = variable_codes.get(variable)
        facet_code = facet_codes.get(facet_id)
        if variable_code is None or facet_code is None:
            continue
        key = variable_code * width + facet_code
        if recipient is None and donor is None:
            any_pair.append(key)
        else:
            by_pair.add((key, recipient, donor))
    rows = rows.combine_chunks()
    keys = _codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width + _codes(
        rows[FACET_COLUMN]
    ).astype(np.int64)
    mask = np.isin(keys, np.array(any_pair, dtype=np.int64))
    if by_pair:
        recipients = _key_values(rows[RECIPIENT_COLUMN])
        donors = _key_values(rows[DONOR_COLUMN])
        for row, key in enumerate(keys.tolist()):
            if mask[row]:
                continue
            mask[row] = any(
                (key, recipient, donor) in by_pair
                for recipient in (recipients[row], None)
                for donor in (donors[row], None)
            )
    return mask


def excluded_row_mask(
    rows: pa.Table, excluded: Iterable[tuple[str, Role, str]], *, variable_codes: Mapping[str, int]
) -> np.ndarray:
    """Whether each of `rows` binds, for its variable, an `excluded` dcid on that role.
    Each role's dictionary is tested once per variable naming it, into a table of
    `(variable, dictionary entry)` hits that every row then reads in one lookup."""
    by_role: dict[Role, dict[int, set[str]]] = {}
    for variable, role, dcid in excluded:
        if (code := variable_codes.get(variable)) is not None:
            by_role.setdefault(role, {}).setdefault(code, set()).add(dcid)
    mask = np.zeros(rows.num_rows, dtype=bool)
    if not by_role or rows.num_rows == 0:
        return mask
    rows = rows.combine_chunks()
    variables = _codes(rows[VARIABLE_COLUMN]).astype(np.int64)
    for role, by_variable in by_role.items():
        column = rows[_ROLE_COLUMNS[role]]
        chunk = column.chunk(0) if column.num_chunks == 1 else None
        if chunk is None or not pa.types.is_dictionary(chunk.type) or chunk.null_count:
            for code, dcids in by_variable.items():
                hit = (
                    _key_is_in(column, dcids)
                    .fill_null(pa.scalar(False))
                    .to_numpy(zero_copy_only=False)
                )
                mask |= (variables == code) & hit
            continue
        encoded = cast("pa.DictionaryArray", chunk)
        # Each excluded variable's row in `hits`, -1 for a variable excluding nothing here.
        slot = np.full(max(int(variables.max()), *by_variable) + 1, -1, dtype=np.int64)
        hits = np.zeros((len(by_variable), len(encoded.dictionary)), dtype=bool)
        for i, (code, dcids) in enumerate(by_variable.items()):
            slot[code] = i
            hits[i] = pc.is_in(
                encoded.dictionary, value_set=pa.array(sorted(dcids), pa.string())
            ).to_numpy(zero_copy_only=False)
        row_slots = slot[variables]
        named = np.flatnonzero(row_slots >= 0)
        entries = encoded.indices.to_numpy(zero_copy_only=False)
        mask[named] |= hits[row_slots[named], entries[named]]
    return mask


def admitted_row_mask(rows: pa.Table, admits: Callable[[str, str], bool]) -> np.ndarray:
    """Whether `admits` admits each of `rows`' variable and facet, asked once per
    distinct pair."""
    rows = rows.combine_chunks()
    variable_column = cast("pa.DictionaryArray", rows[VARIABLE_COLUMN].chunk(0))
    facet_column = cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))
    width = len(facet_column.dictionary)
    keys = _codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width + _codes(rows[FACET_COLUMN])
    pairs = np.unique(keys)
    variables = _decode(variable_column.dictionary, pairs // width)
    facets = _decode(facet_column.dictionary, pairs % width)
    admitted = [
        int(key)
        for key, variable, facet in zip(pairs.tolist(), variables, facets, strict=True)
        if admits(variable, facet)
    ]
    return np.isin(keys, np.array(admitted, dtype=np.int64))


def to_build_year(masks: np.ndarray, *, horizon: YearHorizon, build_year: int | None) -> np.ndarray:
    """`masks` without the years after `build_year`."""
    return masks & _window_words(horizon, first_year=None, last_year=build_year)


def year_count(rows: pa.Table, masks: np.ndarray, year: int, *, horizon: YearHorizon) -> YearCount:
    """`rows`' observation group, and their distinct provider and recipient dcids, with an
    observation in `year`, a year inside the horizon. `masks` is `rows`'
    `(rows, mask_words)` year-mask matrix."""
    active_rows = rows.filter(pa.array(_year_only_words(masks, year, horizon).any(axis=1)))
    series = (
        active_rows.select([VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN])
        .group_by([VARIABLE_COLUMN, RECIPIENT_COLUMN, DONOR_COLUMN])
        .aggregate([])
        .num_rows
    )
    role_counts: dict[Role, int] = {}
    for role, column in _ROLE_COLUMNS.items():
        found = set(cast("list[str]", pc.unique(active_rows[column]).to_pylist()))
        if count := len(found - {ABSENT_ENTITY}):
            role_counts[role] = count
    return YearCount(year=year, observations=series, series=series, role_counts=role_counts)


def elected_count(
    rows: pa.Table,
    masks: np.ndarray,
    elected: Mapping[str, int],
    *,
    horizon: YearHorizon,
    build_year: int | None,
    variable_codes: Mapping[str, int],
) -> YearCount:
    """The counts of the newest year a variable of `rows` heads under `latest`, over
    the rows of the variables heading it. A variable heads its `elected` year or,
    absent from `elected`, its latest year up to `build_year`, and no year when it
    has none that early. With no variable heading a year, each heads its latest.
    `rows` are grouped by variable and `masks` is their `(rows, mask_words)` year-mask
    matrix."""
    rows = rows.combine_chunks()
    codes = _codes(rows[VARIABLE_COLUMN])
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    held = np.bitwise_or.reduceat(masks, starts)
    built = to_build_year(held, horizon=horizon, build_year=build_year)
    heads = built.any(axis=1)
    if not heads.any():
        built, heads = held, np.ones(len(starts), dtype=bool)
    years = np.full(len(starts), -1, dtype=np.int64)
    years[heads] = _year_bounds(built[heads], horizon)[1]
    for variable, year in elected.items():
        years[codes[starts] == variable_codes.get(variable, -1)] = year
    year = int(years.max())
    serving = np.isin(codes, codes[starts][years == year])
    return year_count(rows.filter(pa.array(serving)), masks[serving], year, horizon=horizon)


def elected_over(masks: np.ndarray, *, horizon: YearHorizon, build_year: int | None) -> int | None:
    """The year `elected_year` elects over the observation group of `(series, mask_words)` year
    `masks`, among the three years ending at the newest one any has up to
    `build_year`; None when none has a year that early."""
    held = to_build_year(
        np.bitwise_or.reduce(masks, axis=0), horizon=horizon, build_year=build_year
    )
    if not held.any():
        return None
    newest = int(_year_bounds(held[None, :], horizon)[1][0])
    year = elected_year(
        {
            year: _series_holding(masks, year, horizon)
            for year in range(newest, newest - _HEADLINE_YEARS, -1)
        }
    )
    assert year is not None  # `newest` has an observation group
    return year


def seen_at(
    rows: pa.Table, masks: np.ndarray, year: int, latest_read: LatestRead, *, horizon: YearHorizon
) -> np.ndarray:
    """Clear years from `year` onward in `masks` for groups the read found absent.

    `masks` is the `(rows, mask_words)` matrix for `rows`. Use `latest_read`
    to identify groups read successfully but absent from the served cross-section.
    Keep the index's dates for unread groups.
    """
    rows = rows.combine_chunks()
    series, inverse = _row_series(rows)
    keys = _series_key_table(rows, series)
    indexed = np.ones(keys.num_rows, dtype=bool)
    missed = ~latest_read.holding(keys, indexed)[inverse]
    if not missed.any():
        return masks
    seen = masks.copy()
    seen[missed] &= _window_words(horizon, first_year=None, last_year=year - 1)
    return seen


def series_missing(
    rows: pa.Table,
    masks: np.ndarray,
    *,
    latest_read: LatestRead | None,
    year: int,
    horizon: YearHorizon,
) -> MissingYear | None:
    """`missing_year` over the observation group of `rows`, each a `(variable, recipient, donor)`
    key across its facets, whose `(rows, mask_words)` year masks are
    `masks`."""
    rows = rows.combine_chunks()
    series, inverse = _row_series(rows)
    order = np.argsort(inverse, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(inverse[order]) != 0])
    merged = np.bitwise_or.reduceat(masks[order], starts, axis=0)
    return missing_year(
        _series_key_table(rows, series),
        merged,
        latest_read=latest_read,
        year=year,
        horizon=horizon,
    )


def keeping(
    found: SeriesYears, kept_years: KeptYears, *, horizon: YearHorizon
) -> SeriesYears | None:
    """`found` with each observation group's years narrowed to `kept_years`, less the observation group left
    with none. None when none is left."""
    masks = found.masks.copy()
    by_pair: dict[tuple[str, str], np.ndarray | None] = {}
    for i, (_variable, recipient, donor) in enumerate(found.keys()):
        pair = (recipient, donor)
        if pair not in by_pair:
            years = kept_years(recipient, donor)
            by_pair[pair] = (
                None
                if years is None
                else np.array(
                    horizon.masks_from_years(
                        y for y in years if horizon.epoch_year <= y <= horizon.max_year
                    ),
                    dtype=np.uint64,
                )
            )
        if (mask := by_pair[pair]) is not None:
            masks[i] &= mask
    held = masks.any(axis=1)
    if not held.any():
        return None
    return SeriesYears(
        masks=masks[held],
        key_rows=found.key_rows.filter(pa.array(held)),
        variables=found.variables,
    )


def kept_facets(
    rows: pa.Table, *, facet_metadata: Mapping[str, FacetMetadata]
) -> dict[str, KeptFacets]:
    """The facets each variable of one-chunk `rows` sits in (`KeptFacets`)."""
    variable_column = cast("pa.DictionaryArray", rows[VARIABLE_COLUMN].chunk(0))
    facet_column = cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))
    width = len(facet_column.dictionary)
    pairs = np.unique(
        _codes(rows[VARIABLE_COLUMN]).astype(np.int64) * width + _codes(rows[FACET_COLUMN])
    )
    by_variable: dict[str, set[str]] = {}
    for variable, facet in zip(
        _decode(variable_column.dictionary, pairs // width),
        _decode(facet_column.dictionary, pairs % width),
        strict=True,
    ):
        by_variable.setdefault(variable, set()).add(facet)
    result: dict[str, KeptFacets] = {}
    for variable, facet_ids in by_variable.items():
        metadata = [facet_metadata.get(f) for f in facet_ids]
        groups = {
            (m.provenance_id, m.measurement_method, m.unit) if m is not None else None
            for m in metadata
        }
        result[variable] = KeptFacets(facet_ids=frozenset(facet_ids), groups=len(groups))
    return result


class CoverageIndex:
    def __init__(
        self,
        table: pa.Table,
        role_names: Mapping[str, RoleNames],
        facet_metadata: Mapping[str, FacetMetadata] = _NO_FACET_METADATA,
        *,
        horizon: YearHorizon,
        build_year: int | None = None,
        withheld: Mapping[tuple[str, str], frozenset[str]] | None = None,
    ) -> None:
        """Dictionary-encodes key columns, sorts rows by `(variable, facet_id)` and ORs each
        pair's year masks into one (`_pair_year_masks`), which `years_held` reads.

        `build_year` is the calendar year the coverage was read in, the last year a
        `latest` read elects (`elected_family_year`). None does not set any last year.
        `withheld` is the providers the build left out by `(variable, provenance)`
        (`dfo_data_tools.release.parts.coverage.withheld_rows`), which `withheld_donors` reads.

        Raises `ValueError` if mask columns differ from `horizon` or a
        `(variable, facet_id, donor, recipient)` key repeats.
        """
        self._rows = CoverageRows.from_table(table, horizon)
        self._horizon = horizon
        self._build_year = build_year
        self._withheld: Mapping[tuple[str, str], frozenset[str]] = MappingProxyType(
            dict(withheld or {})
        )
        self._role_names = dict(role_names)
        self._facet_metadata = dict(facet_metadata)
        views = _provenance_views(self._rows.table, self._role_names, self._facet_metadata)
        self._provenance_currencies = views.currencies
        self._provenance_shapes = views.shapes
        self._facet_summary = CoverageSummary(
            self._rows.table,
            variable_codes=self._rows.variable_codes,
            facet_metadata=self._facet_metadata,
        )
        self._admission = ScopeAdmission(self._facet_metadata)
        self._filers = FilerReads(self._rows, self._facet_metadata)
        self._cut = HeldBackCut(
            facet_ids=self._rows.facet_ids, facet_metadata=self._facet_metadata, horizon=horizon
        )

    def withheld_donors(self, variable: str, provenances: Iterable[str]) -> frozenset[str]:
        """The providers whose rows of `variable` under any of `provenances`, a table's member
        provenances (`CodeIndex.provenances_of`), the build left out, since the variable
        counts official finance alone there (`dfo_data_tools.indexes.code_index.views.donor_classes`). Empty where it left
        none out."""
        return frozenset(
            donor
            for provenance in provenances
            for donor in self._withheld.get((variable, provenance), ())
        )

    @property
    def build_year(self) -> int | None:
        """The calendar year the coverage was read in, from the release manifest's read
        timestamp, or None for an index built without one. A `latest` read elects no later year
        (`elected_family_year`), since a later year would include projections."""
        return self._build_year

    @property
    def horizon(self) -> YearHorizon:
        """The years this index's year masks represent, the release's
        mask horizon. A caller clamping a requested window to what coverage can
        confirm reads `horizon.epoch_year`/`horizon.max_year`."""
        return self._horizon

    @property
    def role_names(self) -> Mapping[str, RoleNames]:
        """Maps variables to their loaded provider and recipient role names.

        Every covered variable has an entry. The job may also record role
        names for variables without coverage rows.
        """
        return self._role_names

    @property
    def facet_metadata(self) -> Mapping[str, FacetMetadata]:
        """Loaded facet metadata, used to rank this index's coverage results.

        `checked_index` requires an entry for every facet of the rows. Direct
        construction defaults to an empty map.
        """
        return self._facet_metadata

    @property
    def provenance_currencies(self) -> Mapping[str, frozenset[str]]:
        """Maps each provenance id to the ISO 4217 codes of its covered facets' currency units.

        Built when the index loads, in the same pass and from the same
        distinct `(variable, facet_id)` pairs as `provenance_shapes`, so a
        facet counts only when coverage rows use it and its variable has role
        names. A unit counts when its dcid is `Currency` plus an upper-case
        three-letter code (`CurrencyUSD` gives `USD`). Other units and facets
        without a provenance or unit are skipped. A provenance with no covered
        currency facets has no entry, and every provenance with an entry also
        has one in `provenance_shapes`.
        """
        return self._provenance_currencies

    @property
    def provenance_shapes(self) -> Mapping[str, ProvenanceShape]:
        """Maps each provenance id to the periods and flow axes of its coverage observation group.

        Built when the index loads from the distinct `(variable, facet_id)`
        pairs of the coverage rows. A facet's provenance and period come from
        `facet_metadata`, and a variable's axes come from `role_names`. Pairs
        whose facet has no provenance, or whose variable has no role names,
        are skipped. A provenance with no coverage rows has no entry, which
        means unknown, because `dfo_data_tools.release.parts.coverage.coverage_rows` keeps only
        role-bearing variables.
        """
        return self._provenance_shapes

    @property
    def facet_summary(self) -> CoverageSummary:
        """Each variable's facets across the build, with their metadata, years, observation
        counts and parties by role, built when the index loads so a reload swaps it with
        the rows (`dfo_data_tools.indexes.series_coverage.summary`)."""
        return self._facet_summary

    @property
    def num_rows(self) -> int:
        return self._rows.table.num_rows

    def variable_provenances(self) -> dict[str, tuple[str, ...]]:
        """Maps each covered variable to the sorted provenances of its coverage facets.

        Read from the distinct `(variable, facet_id)` pairs of the coverage rows through
        `facet_metadata`. A facet with no metadata entry or no provenance adds none, so a
        variable whose facets all lack one maps to `()`.
        """
        pairs = (
            self._rows.table.select([VARIABLE_COLUMN, FACET_COLUMN])
            .group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
            .aggregate([])
        )
        found: dict[str, set[str]] = {}
        for variable, facet_id in zip(
            _key_values(pairs[VARIABLE_COLUMN]), _key_values(pairs[FACET_COLUMN]), strict=True
        ):
            provenances = found.setdefault(variable, set())
            metadata = self._facet_metadata.get(facet_id)
            if metadata is not None and metadata.provenance_id is not None:
                provenances.add(metadata.provenance_id)
        return {variable: tuple(sorted(provenances)) for variable, provenances in found.items()}

    def dataset_parties(self, provenances: Collection[str]) -> dict[str, frozenset[RoleAxis]]:
        """Every provider and recipient on a row with an observation whose facet includes one of
        `provenances`, with the flow axes it is published on: `origin` as a provider,
        `destination` as a recipient.

        A one-role variable's absent role is no party. A provenance with no facet in the build
        adds none.
        """
        facets = {
            facet_id
            for facet_id, metadata in self._facet_metadata.items()
            if metadata.provenance_id in provenances
        }
        axes: dict[str, set[RoleAxis]] = {}
        for role, axis in COVERAGE_ROLE_AXES.items():
            by_facet = self.grouped(by=(role, "facet_id"))
            for party, facet_id in zip(
                _key_values(by_facet[role]), _key_values(by_facet[FACET_COLUMN]), strict=True
            ):
                if facet_id in facets and party != ABSENT_ENTITY:
                    axes.setdefault(party, set()).add(axis)
        return {party: frozenset(found) for party, found in axes.items()}

    def _member_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> pa.Table:
        """The rows of `variables` surviving `bound` (`CoverageRows.positions`), in table order,
        less those the request's source scope does not admit (`ScopeAdmission.admit_scoped`). The
        cost follows the variables' rows rather than the table."""
        return self._admission.admit_scoped(
            self._rows.table.take(self._rows.positions(variables, bound))
        )

    def _candidate_member_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> pa.Table:
        """Rows that can validate a facet choice, independently of request scope.

        A pinned facet may replace the request's current provenance scope, so validating
        that pin must see every globally admitted provenance at the bound role tuples.
        This deliberately skips per-observation group source admission, which remains a
        served-read concern in :meth:`_member_rows`.
        """
        rows = self._rows.table.take(self._rows.positions(variables, bound))
        admitted = self._admission.admitted_facets(
            current_catalogue().is_admitted, unattributed=True
        )
        return rows.filter(_key_is_in(rows[FACET_COLUMN], admitted))

    def admitted_pairs(
        self, *, variable: str, bound: BoundRoles = _NO_BINDING
    ) -> Mapping[str, frozenset[tuple[str, str]]] | None:
        """The source-admitted provider/recipient pairs per facet for one variable.

        ``None`` is the unscoped sentinel.  An empty mapping means a scoped
        request admitted no coverage rows, which must differ from serving an
        unscoped response.
        """
        if current_source_scope() is None:
            return None
        rows = self._member_rows(variables=[variable], bound=bound)
        admitted: dict[str, set[tuple[str, str]]] = {}
        for facet_id, donor, recipient in zip(
            _key_values(rows[FACET_COLUMN]),
            _key_values(rows[DONOR_COLUMN]),
            _key_values(rows[RECIPIENT_COLUMN]),
            strict=True,
        ):
            admitted.setdefault(facet_id, set()).add((donor, recipient))
        return {facet_id: frozenset(pairs) for facet_id, pairs in admitted.items()}

    def _filtered(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None,
        last_year: int | None,
    ) -> pa.Table:
        filtered = self._member_rows(variables=variables, bound=bound)
        return _apply_window(
            filtered, horizon=self._horizon, first_year=first_year, last_year=last_year
        )

    def filter_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> list[VariableCoverage]:
        """Returns variables with surviving rows and their facet coverage.

        `year_counts` sums each facet's row masks after window clipping.
        Variables and facets with no rows in the window are omitted.
        """
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if filtered.num_rows == 0:
            return []
        by_variable: dict[str, list[FacetCoverage]] = {}
        for (variable,), facet in self._facet_coverages(filtered, role_columns=()):
            by_variable.setdefault(variable, []).append(facet)
        result: list[VariableCoverage] = []
        for variable, facets in by_variable.items():
            facets_sorted = tuple(sorted(facets, key=lambda f: f.facet_id))
            result.append(
                VariableCoverage(
                    variable=variable,
                    facets=facets_sorted,
                    n_obs=sum(f.n_obs for f in facets_sorted),
                    first_year=min(f.first_year for f in facets_sorted),
                    last_year=max(f.last_year for f in facets_sorted),
                )
            )
        return result

    def filter_facet_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
        include: frozenset[str] | None = None,
    ) -> list[VariableCoverage]:
        """Return globally admitted facet candidates under role and year bounds.

        Unlike :meth:`filter_candidates`, this is for validating a prospective
        facet pin or listing replacements for one.  It ignores a request's active
        source scope and per-observation group DFO precedence, while still excluding unknown,
        globally unavailable, and disabled-UN provenances.

        With `include`, each facet has only the years a read opting in to `include`
        serves (`HeldBackCut.cut`): with no opt-in, no year of a source's partial period and no
        projected facet, so its `n_obs` counts the points such a read serves. A facet
        left with no year is omitted. Without it, every year counts.

        Raises:
            CatalogueNotBound: `include` is given without `"partial"`, a judged facet
                has a year, and no origin catalogue is bound (`held_back.cut_catalogue`).
        """
        filtered = _apply_window(
            self._candidate_member_rows(variables=variables, bound=bound),
            horizon=self._horizon,
            first_year=first_year,
            last_year=last_year,
        )
        if include is not None and filtered.num_rows:
            filtered = self._cut.cut_rows(filtered, include)
        if filtered.num_rows == 0:
            return []
        by_variable: dict[str, list[FacetCoverage]] = {}
        for (variable,), facet in self._facet_coverages(filtered, role_columns=()):
            by_variable.setdefault(variable, []).append(facet)
        result: list[VariableCoverage] = []
        for variable, facets in by_variable.items():
            facets_sorted = tuple(sorted(facets, key=lambda f: f.facet_id))
            result.append(
                VariableCoverage(
                    variable=variable,
                    facets=facets_sorted,
                    n_obs=sum(f.n_obs for f in facets_sorted),
                    first_year=min(f.first_year for f in facets_sorted),
                    last_year=max(f.last_year for f in facets_sorted),
                )
            )
        return result

    def _pairs_with_data(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None,
        last_year: int | None,
        facet_candidates: bool = False,
    ) -> tuple[pa.Table, np.ndarray, np.ndarray]:
        """The rows of `variables` surviving `bound` over every year, each row's pair key (its
        variable and its dcid on each role in `pair_roles`, as one integer), and the distinct
        keys of the pairs with a row with data inside `[first_year, last_year]`, every row
        when both bounds are open, since each row has data. `pair_count` and
        `pair_facet_candidates` both select pairs here. `facet_candidates` reads the rows
        `filter_facet_candidates` reads (`_candidate_member_rows`) in place of the served
        rows (`_member_rows`)."""
        member_rows = self._candidate_member_rows if facet_candidates else self._member_rows
        rows = member_rows(variables=variables, bound=bound).combine_chunks()
        if rows.num_rows == 0:
            empty = np.empty(0, dtype=np.int64)
            return rows, empty, empty
        keys = np.zeros(rows.num_rows, dtype=np.int64)
        for column in (VARIABLE_COLUMN, *(_ROLE_COLUMNS[role] for role in pair_roles)):
            width = len(cast("pa.DictionaryArray", rows[column].chunk(0)).dictionary)
            keys = keys * width + _codes(rows[column]).astype(np.int64)
        held = keys
        if first_year is not None or last_year is not None:
            window = _window_words(self._horizon, first_year=first_year, last_year=last_year)
            held = keys[((_mask_matrix(rows, self._horizon) & window) != 0).any(axis=1)]
        # Arrow's hash-based distinct runs about twice as fast as `np.unique`'s sort here.
        return rows, keys, pc.unique(pa.array(held)).to_numpy()

    def pair_facet_candidates(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None = None,
        last_year: int | None = None,
        facet_candidates: bool = False,
    ) -> dict[tuple[str, tuple[str, ...]], tuple[FacetCoverage, ...]]:
        """Each pair's facet coverage over every year with observations, keyed by `(variable, dcids)`
        with one dcid per role in `pair_roles`, in that order, and facets sorted by
        `facet_id`, for pairs with data inside `[first_year, last_year]` (every pair
        with data when both bounds are open). A pair's facets are not clipped to the range.

        A pair is what a per-pair preview binds: its variable and one dcid on each role in
        `pair_roles`, with `bound` limiting those dcids. Rows on a role outside `pair_roles`
        pool into the pair, as `filter_candidates` pools them for a request binding that
        pair alone, so each value equals `filter_candidates(variables=[variable],
        bound=<the pair's dcids>)`'s facets from one grouped read. With `facet_candidates`,
        each value equals `filter_facet_candidates`' facets for the pair instead: every
        globally admitted facet, with no source scope or per-observation group precedence.
        """
        rows, keys, kept = self._pairs_with_data(
            variables=variables,
            bound=bound,
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
            facet_candidates=facet_candidates,
        )
        if kept.size == 0:
            return {}
        if not (in_kept := np.isin(keys, kept)).all():
            rows = rows.filter(pa.array(in_kept))
        by_pair: dict[tuple[str, tuple[str, ...]], list[FacetCoverage]] = {}
        role_columns = tuple(_ROLE_COLUMNS[role] for role in pair_roles)
        for (variable, *dcids), facet in self._facet_coverages(rows, role_columns=role_columns):
            by_pair.setdefault((variable, tuple(dcids)), []).append(facet)
        return {
            key: tuple(sorted(facets, key=lambda f: f.facet_id)) for key, facets in by_pair.items()
        }

    def pair_count(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        pair_roles: Sequence[Role],
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many pairs `pair_facet_candidates` returns for the same arguments: pairs
        with data inside `[first_year, last_year]`, counted without building any pair's
        facet coverage."""
        _rows, _keys, kept = self._pairs_with_data(
            variables=variables,
            bound=bound,
            pair_roles=pair_roles,
            first_year=first_year,
            last_year=last_year,
        )
        return int(kept.size)

    def series_counts(
        self,
        *,
        variable: str,
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> dict[str, int]:
        """How many observation groups for `variable` each facet has under `bound` with data inside `[first_year, last_year]`: one observation group per provider-recipient pair. Materialisation ranks a role-bearing member's facets by this count before their years and observations (`dfo_data_tools.materialise.facets.facets.rank_candidates`)."""
        rows = self._filtered(
            variables=[variable], bound=bound, first_year=first_year, last_year=last_year
        )
        counts: dict[str, int] = {}
        for facet_id in _key_values(rows[FACET_COLUMN]):
            counts[facet_id] = counts.get(facet_id, 0) + 1
        return counts

    def union_series_count(
        self,
        *,
        variable: str,
        facet_ids: Iterable[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many observation groups for `variable` under `bound` have data in any facet in `facet_ids` inside `[first_year, last_year]`. Materialisation uses this count to rank a joined candidate (`dfo_data_tools.materialise.facets.candidates.union_count`). `series_counts` gives the count for a single facet."""
        wanted = frozenset(facet_ids)
        rows = self._filtered(
            variables=[variable], bound=bound, first_year=first_year, last_year=last_year
        )
        return len(
            {
                (donor, recipient)
                for facet_id, donor, recipient in zip(
                    _key_values(rows[FACET_COLUMN]),
                    _key_values(rows[DONOR_COLUMN]),
                    _key_values(rows[RECIPIENT_COLUMN]),
                    strict=True,
                )
                if facet_id in wanted
            }
        )

    def facet_spans(
        self, *, variables: Sequence[str], bound: BoundRoles = _NO_BINDING
    ) -> dict[tuple[str, str], FacetSpan]:
        """Each `(variable, facet_id)`'s `n_obs`, first and last years with data
        and first observation group's end under `bound`, over every year: the `n_obs`, `first_year`,
        `last_year` and `first_series_end` `filter_candidates` states for the same rows with
        no window, read from the row columns in one grouped pass that builds no year counts.
        A bulk election ranks and continues a facet across up to 1.6M rows by these, the
        values a mint reads (`dfo_data_tools.materialise.facets.candidates.coverage_probe`)."""
        rows = self._member_rows(variables=variables, bound=bound)
        if rows.num_rows == 0:
            return {}
        grouped = rows.group_by([VARIABLE_COLUMN, FACET_COLUMN]).aggregate(
            (
                (N_OBS_COLUMN, "sum"),
                (FIRST_YEAR_COLUMN, "min"),
                (LAST_YEAR_COLUMN, "max"),
                (LAST_YEAR_COLUMN, "min"),
            )
        )
        return {
            (variable, facet_id): FacetSpan(
                n_obs=n_obs, first_year=first, last_year=last, first_series_end=series_end
            )
            for variable, facet_id, n_obs, first, last, series_end in zip(
                _key_values(grouped[VARIABLE_COLUMN]),
                _key_values(grouped[FACET_COLUMN]),
                _int_values(grouped[f"{N_OBS_COLUMN}_sum"]),
                _int_values(grouped[f"{FIRST_YEAR_COLUMN}_min"]),
                _int_values(grouped[f"{LAST_YEAR_COLUMN}_max"]),
                _int_values(grouped[f"{LAST_YEAR_COLUMN}_min"]),
                strict=True,
            )
        }

    def _facet_coverages(
        self, rows: pa.Table, *, role_columns: Sequence[str]
    ) -> list[tuple[tuple[str, ...], FacetCoverage]]:
        """`rows` grouped by variable, then `role_columns`, then facet, each group's masks
        summed into one `FacetCoverage`, keyed by its variable and role dcids, with the
        earliest of its rows' last years as the end of its first observation group to end."""
        # A tuple preserves each aggregate function's `Literal` type for
        # pyarrow-stubs.
        grouped = rows.group_by([VARIABLE_COLUMN, *role_columns, FACET_COLUMN]).aggregate(
            (
                *((name, "list") for name in self._horizon.mask_columns),
                (LAST_YEAR_COLUMN, "min"),
            )
        )
        # Arrow stubs mark `to_pylist()` values nullable. Writers populate
        # every non-nullable `YearHorizon.schema` field, as these casts record.
        key_columns = [_key_values(grouped[column]) for column in (VARIABLE_COLUMN, *role_columns)]
        facets_col = _key_values(grouped[FACET_COLUMN])
        words_by_column = [
            cast("list[list[int]]", grouped[f"{name}_list"].to_pylist())
            for name in self._horizon.mask_columns
        ]
        series_ends = _int_values(grouped[f"{LAST_YEAR_COLUMN}_min"])
        result: list[tuple[tuple[str, ...], FacetCoverage]] = []
        for row, facet_id in enumerate(facets_col):
            year_counts = _year_counts_from_masks(
                [words[row] for words in words_by_column], horizon=self._horizon
            )
            result.append(
                (
                    tuple(column[row] for column in key_columns),
                    FacetCoverage(
                        facet_id=facet_id,
                        n_obs=sum(year_counts.values()),
                        first_year=min(year_counts),
                        last_year=max(year_counts),
                        year_counts=year_counts,
                        first_series_end=series_ends[row],
                    ),
                )
            )
        return result

    def grouped(
        self, *, by: Sequence[SeriesKey], variables: Sequence[str] | None = None
    ) -> pa.Table:
        """One row per distinct combination of the `by` key columns among
        the rows with an observation, of `variables` or of every variable
        when `None`, in one pass over those rows.

        The `by` columns keep the index's dictionary encoding. `first_year`
        and `last_year` are the first and last year any row of the
        combination has data, read from the year masks.
        """
        rows = (
            self._rows.table
            if variables is None
            else self._member_rows(variables=variables, bound=_NO_BINDING)
        )
        # A group's highest year bit is that of its largest mask, and its
        # lowest that of its smallest lowest-bit, so both come from Arrow
        # aggregates without a row-sized year column.
        columns: dict[str, pa.ChunkedArray] = {name: rows[name] for name in by}
        zero, one = pa.scalar(0, pa.uint64()), pa.scalar(1, pa.uint64())
        for name in self._horizon.mask_columns:
            mask = rows[name]
            lowest_bit = pc.bit_wise_and(mask, pc.add(pc.bit_wise_not(mask), one))
            columns[f"{name}_low"] = pc.if_else(pc.equal(mask, zero), None, lowest_bit)
            columns[f"{name}_high"] = mask
        spans = (
            pa.table(columns)
            .group_by(list(by), use_threads=False)
            .aggregate(
                tuple(
                    aggregate
                    for name in self._horizon.mask_columns
                    for aggregate in ((f"{name}_low", "min"), (f"{name}_high", "max"))
                )
            )
        )
        lows, highs = (
            np.column_stack(
                [
                    spans[f"{name}_{suffix}"].fill_null(zero).to_numpy().astype(np.uint64)
                    for name in self._horizon.mask_columns
                ]
            )
            for suffix in ("low_min", "high_max")
        )
        observed = (highs != 0).any(axis=1)
        first_years, _ = _year_bounds(lows[observed], self._horizon)
        _, last_years = _year_bounds(highs[observed], self._horizon)
        return pa.table(
            {
                **{name: spans[name].filter(pa.array(observed)) for name in by},
                FIRST_YEAR_COLUMN: pa.array(first_years, type=pa.uint16()),
                LAST_YEAR_COLUMN: pa.array(last_years, type=pa.uint16()),
            }
        )

    def pair_rows(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> PairRows:
        """Every row of `variables` surviving `bound` and the `[first_year,
        last_year]` window, stored in columnar form as `PairRows`: one row per
        (variable, facet_id, provider, recipient) observation group, with `n_obs`/
        `first_year`/`last_year`/`year_mask` window-clipped by
        `_apply_window`. `bound` filters rows the same way it does for
        `filter_candidates`, so a surviving row keeps its real dcid on the
        axis `bound` leaves open, and a role bound to an empty set matches
        nothing (`BoundRoles`).
        """
        return PairRows(
            self._filtered(
                variables=variables, bound=bound, first_year=first_year, last_year=last_year
            ),
            horizon=self._horizon,
            variable_codes=self._rows.variable_codes,
            facet_codes=self._rows.facet_codes,
        )

    def open_axis(
        self,
        *,
        variables: Sequence[str],
        axis: Role,
        bound: BoundRoles = _NO_BINDING,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> frozenset[str]:
        """Every distinct dcid on `axis` across the rows surviving `bound`
        and the window for `variables`. For example, every recipient with data,
        `axis="recipient"`, under `bound={"donor": frozenset({"country/FRA"})}`.
        Replaces one of `discover_role_scope`'s three `availability_values`
        reads (`role_scope.py`).
        """
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if filtered.num_rows == 0:
            return frozenset()
        found = cast("list[str]", pc.unique(filtered[_ROLE_COLUMNS[axis]]).to_pylist())
        return frozenset(found) - {ABSENT_ENTITY}

    def headline(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int | None = None,
        last_year: int | None = None,
        elected: Mapping[str, int] | None = None,
        include: frozenset[str] = frozenset(),
        latest_read: LatestRead | None = None,
    ) -> Headline | None:
        """Count indexed observations, groups and distinct dcids by role.

        `first_year` and `last_year` select the latest year from the rows that
        survive `bound`. Count that year and up to two preceding calendar years
        in `recent_years`, newest first. Include years before the window and years
        with zero observations, stopping at the horizon's `epoch_year`. Return None
        if no row survives the selection and window.

        For `latest` reads, `elected` supplies each variable's elected year
        (`elected_family_year`). A variable omitted from `elected` uses its latest
        year up to `build_year`. The headline counts only variables whose chosen
        year is the newest. If every row comes after `build_year`, use the latest
        available year. `recent_years` counts all eligible rows and ends at the
        latest year up to `build_year`, or the latest available year if all rows
        come later.

        `served` filters to preview rows by `(variable, facet_id, recipient, donor)`,
        where None on a role matches any dcid. Pair previews select facets per pair.
        Bulk previews select one facet everywhere. Count years only from selected facets.
        `served=None` keeps all rows. `excluded` then drops each matching
        `(variable, role, dcid)` regardless of facet.

        An observation group has key `(variable, recipient, donor)`. Each group
        contributes one observation per year after facets sharing provenance, method
        and unit are collapsed (`dfo_data_tools.materialise.frames.facet_collapse`). The wire format keeps
        `observations` and `series` separate as `"N observations across M series"`.
        `role_counts` omits roles absent from all active rows. `HeldBackCut.cut` filters
        partial periods and projected facets unless enabled in `include`.

        A read that served its elected year passes `latest_read` (`LatestRead`).
        Groups read but absent from the result count as missing in that year. For
        unread groups, or all groups when `latest_read` is None, use the index's
        dates. `missing` reports the groups omitted from the cross-section
        (`missing_year`). `recent_years` always uses the index counts.
        """
        rows = self._member_rows(variables=variables, bound=bound)
        if served is not None and rows.num_rows:
            rows = rows.filter(
                pa.array(
                    served_row_mask(
                        rows,
                        served,
                        variable_codes=self._rows.variable_codes,
                        facet_codes=self._rows.facet_codes,
                    )
                )
            )
        if (
            rows.num_rows
            and (
                dropped := excluded_row_mask(
                    rows, excluded, variable_codes=self._rows.variable_codes
                )
            ).any()
        ):
            rows = rows.filter(pa.array(~dropped))
        if rows.num_rows == 0:
            return None
        rows = rows.combine_chunks()
        rows, masks = self._cut.cut(rows, _mask_matrix(rows, self._horizon), include)
        if rows.num_rows == 0:
            return None
        window = _window_words(self._horizon, first_year=first_year, last_year=last_year)
        combined = np.bitwise_or.reduce(masks, axis=0) & window
        if not combined.any():
            return None
        if (
            elected is not None
            and (
                built := to_build_year(combined, horizon=self._horizon, build_year=self._build_year)
            ).any()
        ):
            combined = built
        latest_year = int(_year_bounds(combined[None, :], self._horizon)[1][0])
        earliest = max(latest_year - _HEADLINE_YEARS + 1, self._horizon.epoch_year)
        recent_years = tuple(
            year_count(rows, masks, year, horizon=self._horizon)
            for year in range(latest_year, earliest - 1, -1)
        )
        if elected is None:
            counted, missing = recent_years[0], None
        else:
            seen = (
                seen_at(rows, masks, max(elected.values()), latest_read, horizon=self._horizon)
                if elected and latest_read is not None
                else masks
            )
            counted = elected_count(
                rows,
                seen,
                elected,
                horizon=self._horizon,
                build_year=self._build_year,
                variable_codes=self._rows.variable_codes,
            )
            missing = series_missing(
                rows, masks, latest_read=latest_read, year=counted.year, horizon=self._horizon
            )
        return Headline(
            year=counted.year,
            observations=counted.observations,
            series=counted.series,
            role_counts=counted.role_counts,
            recent_years=recent_years,
            missing=missing,
        )

    def missing_at(
        self,
        *,
        selection: SeriesSelection,
        latest_read: LatestRead | None,
        year: int,
        include: frozenset[str] = frozenset(),
    ) -> MissingYear | None:
        """Find groups in `selection` omitted from the `latest` cross-section for `year`.

        Use `latest_read` to decide observed presence. If it is None, use the index.
        Date the missing groups from the index after filtering excluded periods
        (`series_years`, `missing_year`).
        """
        found = self.series_years(
            variables=selection.variables,
            bound=selection.bound,
            served=selection.served,
            excluded=selection.excluded,
            include=include,
        )
        if found is None:
            return None
        return missing_year(
            found.key_rows, found.masks, latest_read=latest_read, year=year, horizon=self._horizon
        )

    def unread_at(
        self,
        *,
        selection: SeriesSelection,
        latest_read: LatestRead,
        year: int,
        include: frozenset[str] = frozenset(),
    ) -> pa.Table:
        """The observation groups of `selection` that `latest_read` did not read and the index dates in
        `year`, less the years excluded by `include` (`series_years`), as a
        table of the observation group key columns (`series_keys`). A read that read every observation group
        (`LatestRead.read` None) leaves none: a `latest` cross-section serving `year` excludes
        these observation groups from the index-dated set (`missing_year`)."""
        none = series_keys(())
        if latest_read.read is None:
            return none
        found = self.series_years(
            variables=selection.variables,
            bound=selection.bound,
            served=selection.served,
            excluded=selection.excluded,
            include=include,
        )
        if found is None:
            return none
        indexed = _year_only_words(found.masks, year, self._horizon).any(axis=1)
        unread = indexed & ~_keys_in(found.key_rows, latest_read.read)
        return found.key_rows.filter(pa.array(unread))

    def _year_only(self, masks: np.ndarray, year: int) -> np.ndarray:
        """Each row of `(rows, mask_words)` year masks keeping only `year`'s bit: zero for
        a row with no observation in `year`, and for a year outside the horizon."""
        return _year_only_words(masks, year, self._horizon)

    def elected_family_year(
        self,
        *,
        selections: Iterable[SeriesSelection],
        admits: Callable[[str, str], bool] | None = None,
        include: frozenset[str] = frozenset(),
    ) -> int | None:
        """Elect one year for all variables in a `latest` read.

        Pool the groups selected across variables, then apply `elected_year` up to
        `build_year`, excluding partial and projected periods unless requested in
        `include`. Each group key is `(variable, recipient, donor)`, so distinct
        variables contribute distinct groups. Return None if no group has a year up
        to `build_year`. A group without a row in the elected year serves nothing.

        Datasets group mints and staleness checks (`dfo_data_tools.materialise.run.served_rows.family_latest_year`),
        Search answers (`retrieval.coverage.plan_election`) and sources rows (`family_latest`)
        use this election.
        """
        found = self.family_latest(selections=selections, admits=admits, include=include)
        return None if found is None else found.year

    def family_latest(
        self,
        *,
        selections: Iterable[SeriesSelection],
        admits: Callable[[str, str], bool] | None = None,
        include: frozenset[str] = frozenset(),
    ) -> FamilyLatest | None:
        """The year a `latest` read of `selections` serves (`elected_family_year`) and how many
        selected observation groups have a row in that year. The count matches the read's headline
        (`headline` with every variable electing that year). Returns `None` when no selected
        observation groups have a year through `build_year`.

        Search's answer elects through `elected_family_year` (`retrieval.coverage
        .plan_election`), and a sources row states the year and count its request answers
        through this function (`search.engine.sources.mint`)."""
        pooled: list[np.ndarray] = []
        for selection in selections:
            read = self._series_read(
                variables=selection.variables,
                bound=selection.bound,
                served=selection.served,
                excluded=selection.excluded,
                admits=admits,
                first_year=None,
                last_year=None,
                include=include,
            )
            if read is not None:
                pooled.append(read.masks)
        if not pooled:
            return None
        masks = np.concatenate(pooled)
        year = elected_over(masks, horizon=self._horizon, build_year=self._build_year)
        if year is None:
            return None
        return FamilyLatest(year=year, series=_series_holding(masks, year, self._horizon))

    def series_by_year(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int,
        last_year: int,
        include: frozenset[str] = frozenset(),
    ) -> dict[int, int]:
        """How many observation groups of `variables` under `bound` have data in each year of
        `[first_year, last_year]`; years with no data have a zero count: the `series` field of `headline` counts observation groups in
        `recent_years` and `elected_family_year` elects over, selected by `served`, `excluded`
        and `include` as they select them."""
        read = self._series_read(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            admits=None,
            first_year=None,
            last_year=None,
            include=include,
        )
        counts = dict.fromkeys(range(first_year, last_year + 1), 0)
        if read is None:
            return counts
        held = _years_of(np.bitwise_or.reduce(read.masks, axis=0).tolist(), self._horizon)
        for year in held.intersection(counts):
            counts[year] = _series_holding(read.masks, year, self._horizon)
        return counts

    def years_held(
        self,
        *,
        variables: Iterable[str],
        bound: BoundRoles = _NO_BINDING,
        include: frozenset[str] = frozenset(),
    ) -> frozenset[int]:
        """Return years with observations for `variables` under `bound` across the full horizon.

        Use the common source scope (`ScopeAdmission.admit_scoped`) and apply the opt-ins in
        `include` (`HeldBackCut.cut`). `served` and `excluded` filters do not apply. Without role
        bindings, use cached masks (`_pair_year_masks`) so cost follows facets rather than
        rows. Otherwise return the years `series_years` serves."""
        if bound:
            found = self.series_years(variables=list(variables), bound=bound, include=include)
            if found is None:
                return frozenset()
            return _years_of(np.bitwise_or.reduce(found.masks, axis=0).tolist(), self._horizon)
        codes = {self._rows.variable_codes[v] for v in variables if v in self._rows.variable_codes}
        if not codes:
            return frozenset()
        pairs = self._rows.pair_years
        selected = _runs(pairs.variable_codes, codes)
        if current_source_scope() is not None:
            admitted = self._admission.admitted_facets(
                current_catalogue().admits_in_scope, unattributed=False
            )
            kept = pc.is_in(self._rows.facet_ids, value_set=admitted).to_numpy(zero_copy_only=False)
            selected = selected[kept[pairs.facet_codes[selected]]]
        masks = pairs.masks[selected]
        if not include >= HELD_KINDS and masks.shape[0]:
            masks = self._cut.facet_cut(pairs.facet_codes[selected], masks, include)
        held = np.bitwise_or.reduce(masks, axis=0)
        return _years_of(held.tolist(), self._horizon)

    def provenance_years(self, provenance: str) -> frozenset[int]:
        """The years any observation group of member provenance `provenance` has an observation in,
        over the whole horizon (`FilerReads._provenance_years`). Empty for a provenance no facet of the
        index names. A dataset declaring `members_report_overlapping_accounts` reads an
        absent observation as zero only in these years of the row's member
        (`dfo_data_tools.indexes.code_index.views.members.absent_reads_zero_in`)."""
        return self._filers.provenance_years(provenance)

    def series_provenances(
        self, *, variables: Collection[str], bound: BoundRoles = _NO_BINDING
    ) -> pa.Table:
        """The provenances filing each observation group of `variables` under `bound`, one row per
        distinct `(variable, donor, recipient, provenance)`.

        The columns are plain strings: `variable`, `donor` and `recipient` (`ABSENT_ENTITY`
        for a role the variable lacks), and `provenance`, the `FacetMetadata.provenance_id`
        of the row's facet: a declared dataset's member provenance, null for a facet with no
        metadata or no provenance. Every facet of the index is read, whatever the request's
        source scope, since the member filing an observation group is a fact of the release
        (`dfo_data_tools.indexes.code_index.exchange.export.check_member_series`). The rows read are the variables' rows at
        `bound`'s role values (`CoverageRows.positions`), and a variable the index does not cover
        adds none."""
        return self._filers.series_provenances(variables=variables, bound=bound)

    def series_filers(
        self,
        *,
        variables: Mapping[str, int],
        provenances: Collection[str],
        bound: BoundRoles = _NO_BINDING,
        open_roles: Collection[Role] = (),
        observed: pa.Table | None = None,
    ) -> SeriesFilers:
        """Counts the filers of each group of `variables` at each `(donor, recipient)` key
        under `bound`, and names the filers of each `observed` observation group, both over the rows'
        dictionary codes (`_filer_counts`).

        `variables` maps each variable to its group, a caller's id. A filer is one of
        `provenances` or, for a facet naming no provenance (no `FacetMetadata`, or a null
        `provenance_id`), the unattributed filer, a null `provenance`. A row whose facet lists
        a provenance outside `provenances` counts for none. Each role of `open_roles` is
        open: every value of it reads as one key value, null in the output, so a variable
        filed at several of its values counts once.

        `SeriesFilers.counts` has one row per group, key and filer: `group` (int64), `donor`
        and `recipient` (strings, `ABSENT_ENTITY` for a role the variable lacks, null for an
        open role), `provenance`, `series`, the distinct variables of the group the filer
        files there, and `key_series`, the distinct variables of the group any filer files
        there. It grows with the keys and their filers, whatever the number of variables in
        a group.

        `observed` lists the observation group to name, one per row: `variable`, `donor` and `recipient`
        (strings. The value of an open role is ignored). `SeriesFilers.observed` has one
        row per row of `observed` and distinct filer of that observation group under `bound`:
        `observed`, the row's position, and `provenance`. It grows with `observed` and the
        filers, and no coverage row is taken into a table for either result."""
        return self._filers.series_filers(
            variables=variables,
            provenances=provenances,
            bound=bound,
            open_roles=open_roles,
            observed=observed,
        )

    def filers(
        self, *, variables: Collection[str], bound: BoundRoles = _NO_BINDING
    ) -> frozenset[str | None]:
        """The distinct provenances filing the observation group of `variables` under `bound`: the
        `FacetMetadata.provenance_id` of each facet of the rows `CoverageRows.positions` selects,
        null for a facet naming no provenance (no metadata, or a null `provenance_id`).

        Every facet is read, whatever the request's source scope, as `series_provenances`
        reads them. The rows are read as facet codes (`FilerReads._facet_filers`), and none is taken
        into a table. Empty when no row of `variables` lies under `bound`."""
        return self._filers.filers(variables=variables, bound=bound)

    def covers(self, variable: str) -> bool:
        """Whether the index has any row of `variable`."""
        return variable in self._rows.variable_codes

    def series_years(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        admits: Callable[[str, str], bool] | None = None,
        first_year: int | None = None,
        last_year: int | None = None,
        latest: Mapping[str, int] | None = None,
        kept_years: KeptYears | None = None,
        include: frozenset[str] = frozenset(),
    ) -> SeriesYears | None:
        """Find the observation groups and years that `served_extent` counts.

        Select `variables` under `bound` in `[first_year, last_year]`.
        `served` and `excluded` filter as in `headline`. `admits` takes the
        variable and facet id. `kept_years` can limit each group's years by
        recipient and provider (`ABSENT_ENTITY` for an unbound role), as a
        conversion does.

        An observation group has key `(variable, recipient, donor)`. It
        contributes one point per year in which a selected facet has data.
        Materialisation collapses facets sharing provenance, method and unit
        to one row per date (`dfo_data_tools.materialise.frames.facet_collapse`), so the group mask
        combines the facet masks with OR.

        For a `latest` read, `latest` maps variables to their elected years
        (`elected_family_year`). Serve only groups with data in that variable's
        elected year, or its latest year across all groups when it elects none.
        `HeldBackCut.cut` drops source partial periods and projected facets unless
        enabled in `include`. Return None when no group has a remaining year.
        """
        read = self._series_read(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            admits=admits,
            first_year=first_year,
            last_year=last_year,
            include=include,
        )
        if read is None:
            return None
        filtered, masks, firsts = read.rows, read.masks, read.firsts
        if latest is not None:
            variable_codes = _codes(filtered[VARIABLE_COLUMN])[firsts]
            held = masks
            masks = _latest_year_only(held)
            kept = _at_variable_latest(masks, variable_codes)
            for variable, year in latest.items():
                elects = variable_codes == self._rows.variable_codes.get(variable, -1)
                masks[elects] = self._year_only(held[elects], year)
                kept[elects] = masks[elects].any(axis=1)
            masks, firsts = masks[kept], firsts[kept]
        found = SeriesYears(
            masks=masks,
            key_rows=filtered.select(list(_SERIES_COLUMNS)).take(firsts),
            variables=kept_facets(filtered, facet_metadata=self._facet_metadata),
        )
        return found if kept_years is None else keeping(found, kept_years, horizon=self._horizon)

    def _series_read(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        served: Iterable[tuple[str, str, str | None, str | None]] | None,
        excluded: Iterable[tuple[str, Role, str]],
        admits: Callable[[str, str], bool] | None,
        first_year: int | None,
        last_year: int | None,
        include: frozenset[str],
    ) -> _SeriesRead | None:
        """The rows a read of `variables` under `bound` keeps and each observation group's years, as
        `series_years` selects them before any `latest` or `kept_years` reduction. None
        when nothing survives."""
        filtered = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if admits is not None and filtered.num_rows:
            filtered = filtered.filter(pa.array(admitted_row_mask(filtered, admits)))
        if served is not None and filtered.num_rows:
            filtered = filtered.filter(
                pa.array(
                    served_row_mask(
                        filtered,
                        served,
                        variable_codes=self._rows.variable_codes,
                        facet_codes=self._rows.facet_codes,
                    )
                )
            )
        if (
            filtered.num_rows
            and (
                dropped := excluded_row_mask(
                    filtered, excluded, variable_codes=self._rows.variable_codes
                )
            ).any()
        ):
            filtered = filtered.filter(pa.array(~dropped))
        if filtered.num_rows == 0:
            return None
        filtered, row_masks = self._cut.cut(
            filtered.combine_chunks(), _mask_matrix(filtered, self._horizon), include
        )
        if filtered.num_rows == 0:
            return None
        keys = np.zeros(filtered.num_rows, dtype=np.int64)
        for column in _SERIES_COLUMNS:
            width = len(cast("pa.DictionaryArray", filtered[column].chunk(0)).dictionary)
            keys = keys * width + _codes(filtered[column]).astype(np.int64)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        return _SeriesRead(
            rows=filtered,
            masks=np.bitwise_or.reduceat(row_masks.take(order, axis=0), starts),
            firsts=order[starts],
        )

    def served_extent(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles = _NO_BINDING,
        served: Iterable[tuple[str, str, str | None, str | None]] | None = None,
        excluded: Iterable[tuple[str, Role, str]] = (),
        first_year: int | None = None,
        last_year: int | None = None,
        latest: Mapping[str, int] | None = None,
        kept_years: KeptYears | None = None,
        include: frozenset[str] = frozenset(),
    ) -> ServedExtent | None:
        """The rows, observation group and years a read of `variables` under `bound` serves inside
        `[first_year, last_year]`, over every year of the window where `headline` counts
        its latest: `rows` sums each observation group's distinct years (`series_years`). `served`
        and `excluded` select rows as they do for `headline`. `None` when nothing
        survives. With `latest`, each variable serves one year alone, the one it elected
        (`series_years`), and the years span the earliest and latest of those. `kept_years`
        and `include` narrow each observation group's years as they do for `series_years`.
        """
        found = self.series_years(
            variables=variables,
            bound=bound,
            served=served,
            excluded=excluded,
            first_year=first_year,
            last_year=last_year,
            latest=latest,
            kept_years=kept_years,
            include=include,
        )
        if found is None:
            return None
        first, last = _year_bounds(
            np.bitwise_or.reduce(found.masks, axis=0)[None, :], self._horizon
        )
        return ServedExtent(
            rows=found.rows,
            series=found.series,
            first_year=int(first[0]),
            last_year=int(last[0]),
        )

    def variables_with_rows(self, *, variables: Sequence[str], bound: BoundRoles) -> frozenset[str]:
        """The `variables` with a coverage row under `bound` in any year. A mint's facet
        probe (`dfo_data_tools.materialise.facets.candidates.coverage_probe`) does not find any candidate for any other, so its
        fetch never names them (`dfo_data_tools.materialise.run.generation._plan_collection_chunks`)."""
        rows = self._member_rows(variables=variables, bound=bound)
        return frozenset(cast("list[str]", pc.unique(rows[VARIABLE_COLUMN]).to_pylist()))

    def estimate(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None = None,
        last_year: int | None = None,
        lanes: int = DEFAULT_PLANNING_LANES,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
    ) -> Estimate:
        """Estimates covered observation rows and SDMX requests before I/O.

        `variables` is one already-chunked group where each `StatVar` appears
        once. Callers estimating a combined dispatch split it as the fetch does,
        call this once per chunk with `lanes=1`, and sum the results.

        `rows` sums `n_obs`, the years with data, over the rows surviving `bound` and the
        `[first_year, last_year]` window.

        `requests` ignores the window, as the fetch does: the facet probe
        (`dfo_data_tools.materialise.facets.candidates.role_bearing_facets`) reads
        coverage across all years, and `dfo_data_tools.materialise.run.generation._generate_chunk`
        names every `StatVar` of a chunk in which any member has a dispatch
        facet. So `variables` are grouped by their `RoleNames` in the order
        given, and each group with a coverage row under `bound` in any year
        counts `plan_request_chunks` over all of its variables. A group with
        no such row sends nothing and counts zero. A window outside coverage
        therefore gives zero rows and a non-zero request count. `lanes`
        defaults to 1. Already-chunked fetches also pass 1.

        `time_period` passes through unchanged and counts against the
        request byte budget. `None` models a fetch without a server-side
        time filter.

        Bound roles pass their dcid sets through. SDMX requires at least one
        entity filter, so a fully open request uses
        `exhaustive_single_axis_filter` over the group's variables, as the
        fetch does. A bound role matches no row of a variable that lacks it. A
        variable with a coverage row under `bound` and no `RoleNames` raises
        `KeyError`. Other variables without `RoleNames` add nothing to either
        count.
        """
        members = self._member_rows(variables=variables, bound=bound)
        if members.num_rows == 0:
            return Estimate(rows=0, requests=0)
        windowed = _apply_window(
            members, horizon=self._horizon, first_year=first_year, last_year=last_year
        )
        rows = int(pc.sum(windowed[N_OBS_COLUMN]).as_py() or 0)
        dispatching = set(cast("list[str]", pc.unique(members[VARIABLE_COLUMN]).to_pylist()))
        groups: dict[RoleNames, list[str]] = {}
        for variable in variables:
            names = self._role_names.get(variable)
            if names is None:
                if variable in dispatching:
                    raise KeyError(
                        f"variable {variable!r} has no RoleNames entry in this coverage index"
                    )
                continue
            groups.setdefault(names, []).append(variable)
        donor_bound = "donor" in bound
        recipient_bound = "recipient" in bound
        both_unbound = not donor_bound and not recipient_bound
        requests = 0
        for names, group_variables in groups.items():
            if dispatching.isdisjoint(group_variables):
                continue
            entities: dict[str, tuple[str, ...]] = {}
            # A bound role matches no row of a variable that lacks it, so a
            # surviving group has no entity to place on a role it lacks.
            if donor_bound and names.donor is not None:
                entities[names.donor] = tuple(sorted(bound["donor"]))
            if recipient_bound and names.recipient is not None:
                entities[names.recipient] = tuple(sorted(bound["recipient"]))
            if both_unbound:
                entities = self.exhaustive_single_axis_filter(
                    variables=group_variables,
                    donor_role=names.donor,
                    recipient_role=names.recipient,
                )
            chunks = plan_request_chunks(
                group_variables, entities=entities, lanes=lanes, time_period=time_period
            )
            requests += len(chunks)
        return Estimate(rows=rows, requests=requests)

    def cell_count(
        self,
        *,
        variables: Sequence[str],
        bound: BoundRoles,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """How many distinct cells, a provider and recipient pair and a year, any observation group of
        `variables` under `bound` has data in inside `[first_year, last_year]`. A read of
        `variables` serves rows in no other cell, so this bounds the cells a frame composed
        from them contains (`datasets_api.admission.sync_estimate`)."""
        rows = self._filtered(
            variables=variables, bound=bound, first_year=first_year, last_year=last_year
        )
        if rows.num_rows == 0:
            return 0
        rows = rows.combine_chunks()
        width = len(cast("pa.DictionaryArray", rows[RECIPIENT_COLUMN].chunk(0)).dictionary)
        keys = _codes(rows[DONOR_COLUMN]).astype(np.int64) * width + _codes(
            rows[RECIPIENT_COLUMN]
        ).astype(np.int64)
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        masks = np.bitwise_or.reduceat(_mask_matrix(rows, self._horizon)[order], starts)
        return int(popcount64(masks).sum())

    def exhaustive_single_axis_filter(
        self,
        *,
        variables: Sequence[str],
        donor_role: str | None,
        recipient_role: str | None,
    ) -> dict[str, tuple[str, ...]]:
        """Returns the exhaustive entities filter for an already-unbound
        fetch group. `variables` must share the supplied `RoleNames` pair.
        The filter lists every dcid `variables` cover on the smaller role
        axis, or on the one axis a one-role pair names, across all years,
        which satisfies SDMX's entity requirement while leaving the other axis
        open. `estimate` and the fetch both read it, so the
        request count priced is the one sent.

        The year window plays no part: a fetch chunk can include members with
        different windows, and one list over all years serves each of them.
        Returns `{}` only when `variables` have no coverage row at all.
        """
        rows = self._member_rows(variables=variables, bound=_NO_BINDING)
        if rows.num_rows == 0:
            return {}
        axes = [
            (role, tuple(sorted(cast("list[str]", pc.unique(rows[column]).to_pylist()))))
            for role, column in ((donor_role, DONOR_COLUMN), (recipient_role, RECIPIENT_COLUMN))
            if role is not None
        ]
        role, dcids = min(axes, key=lambda axis: len(axis[1]))
        return {role: dcids}


@dataclass(frozen=True, slots=True)
class PairGroup:
    """One (variable, facet_id)'s rows in a `PairRows`: how many (provider,
    recipient) pairs it includes, the latest of their last years with data, and
    the distinct dcids on each role. A one-role variable's set for the role it
    lacks is empty."""

    variable: str
    facet_id: str
    pair_count: int
    last_year: int
    donors: frozenset[str]
    recipients: frozenset[str]


class PairRows:
    """Stores filtered rows as a dictionary-encoded Arrow table.

    Sorted `(variable, facet_id)` codes keep groups contiguous. `groups`
    summarises them. Other lookups use binary search to read one group.
    """

    def __init__(
        self,
        table: pa.Table,
        *,
        horizon: YearHorizon,
        variable_codes: Mapping[str, int],
        facet_codes: Mapping[str, int],
    ) -> None:
        """`variable_codes`/`facet_codes` map each value to its code in the
        `CoverageIndex` table's `variable`/`facet_id` dictionaries,
        which `table` (a filter's output) keeps unchanged."""
        self._table = table
        self._horizon = horizon
        self._variable_codes = variable_codes
        self._facet_codes = facet_codes
        self._excluding: dict[tuple[Role, frozenset[str]], PairRows] = {}

    @property
    def num_rows(self) -> int:
        return self._table.num_rows

    def excluding(self, *, role: Role, dcids: frozenset[str]) -> PairRows:
        """These rows without those binding one of `dcids` on `role`, kept in the same
        sorted order, so every lookup reads only the remaining rows. Each `(role, dcids)`
        filters the table once. Later calls reuse it."""
        if not dcids or self._table.num_rows == 0:
            return self
        key = (role, dcids)
        if (kept := self._excluding.get(key)) is None:
            mask = pc.invert(_key_is_in(self._table[_ROLE_COLUMNS[role]], dcids))
            kept = self._excluding[key] = PairRows(
                self._table.filter(mask).combine_chunks(),
                horizon=self._horizon,
                variable_codes=self._variable_codes,
                facet_codes=self._facet_codes,
            )
        return kept

    def groups(self) -> list[PairGroup]:
        """One `PairGroup` per (variable, facet_id) these rows include, in
        (variable, facet_id) order. The distinct-dcid sets are computed on
        the dictionary indices and decoded once per distinct value."""
        if self._table.num_rows == 0:
            return []
        donor = cast("pa.DictionaryArray", self._table[DONOR_COLUMN].chunk(0))
        recipient = cast("pa.DictionaryArray", self._table[RECIPIENT_COLUMN].chunk(0))
        keyed = pa.table(
            {
                VARIABLE_COLUMN: self._table[VARIABLE_COLUMN],
                FACET_COLUMN: self._table[FACET_COLUMN],
                DONOR_COLUMN: donor.indices,
                RECIPIENT_COLUMN: recipient.indices,
                LAST_YEAR_COLUMN: self._table[LAST_YEAR_COLUMN],
            }
        )
        grouped = (
            keyed.group_by([VARIABLE_COLUMN, FACET_COLUMN], use_threads=False)
            .aggregate(
                (
                    (DONOR_COLUMN, "distinct"),
                    (RECIPIENT_COLUMN, "distinct"),
                    (LAST_YEAR_COLUMN, "max"),
                    (LAST_YEAR_COLUMN, "count"),
                )
            )
            .combine_chunks()
        )
        # Arrow's `group_by` states no output order. The index's dictionaries are sorted
        # (`_dictionary_encode_keys`), so ordering by codes orders by value.
        grouped = grouped.take(
            np.lexsort((_codes(grouped[FACET_COLUMN]), _codes(grouped[VARIABLE_COLUMN])))
        )
        donor_names = cast("list[str]", donor.dictionary.to_pylist())
        recipient_names = cast("list[str]", recipient.dictionary.to_pylist())
        donor_ids = cast("list[list[int]]", grouped[f"{DONOR_COLUMN}_distinct"].to_pylist())
        recipient_ids = cast("list[list[int]]", grouped[f"{RECIPIENT_COLUMN}_distinct"].to_pylist())
        return [
            PairGroup(
                variable=variable,
                facet_id=facet_id,
                pair_count=count,
                last_year=last_year,
                donors=frozenset(donor_names[i] for i in donors) - {ABSENT_ENTITY},
                recipients=frozenset(recipient_names[i] for i in recipients) - {ABSENT_ENTITY},
            )
            for variable, facet_id, count, last_year, donors, recipients in zip(
                _key_values(grouped[VARIABLE_COLUMN]),
                _key_values(grouped[FACET_COLUMN]),
                _int_values(grouped[f"{LAST_YEAR_COLUMN}_count"]),
                _int_values(grouped[f"{LAST_YEAR_COLUMN}_max"]),
                donor_ids,
                recipient_ids,
                strict=True,
            )
        ]

    @cached_property
    def _views(self) -> _RowViews:
        """Zero-copy numpy views over Arrow buffers. A buffer that requires a
        copy raises, avoiding row-sized allocations.
        """
        return _RowViews(
            variables=_codes(self._table[VARIABLE_COLUMN]),
            facets=_codes(self._table[FACET_COLUMN]),
            donors=_codes(self._table[DONOR_COLUMN]),
            recipients=_codes(self._table[RECIPIENT_COLUMN]),
            n_obs=self._table[N_OBS_COLUMN].chunk(0).to_numpy(),
            year_masks=tuple(
                self._table[name].chunk(0).to_numpy() for name in self._horizon.mask_columns
            ),
            donor_dictionary=cast(
                "pa.DictionaryArray", self._table[DONOR_COLUMN].chunk(0)
            ).dictionary,
            recipient_dictionary=cast(
                "pa.DictionaryArray", self._table[RECIPIENT_COLUMN].chunk(0)
            ).dictionary,
        )

    def _group(self, variable: str, facet_id: str) -> slice | None:
        """Returns a row slice or `None`. Sorted codes bound each group with
        four binary searches in O(log rows) and constant extra storage.
        """
        variable_code = self._variable_codes.get(variable)
        facet_code = self._facet_codes.get(facet_id)
        if variable_code is None or facet_code is None or self._table.num_rows == 0:
            return None
        views = self._views
        low, high = _run(views.variables, variable_code)
        start, stop = _run(views.facets[low:high], facet_code)
        return slice(low + start, low + stop) if start < stop else None

    def _counts(self, rows: slice, *, first_year: int | None, last_year: int | None) -> np.ndarray:
        """Each of `rows`' `n_obs`, the years with data, counted inside `[first_year,
        last_year]` as well as this lookup's window."""
        views = self._views
        if first_year is None and last_year is None:
            return views.n_obs[rows]
        wmasks = _window_words(self._horizon, first_year=first_year, last_year=last_year)
        counts = popcount64(views.year_masks[0][rows] & wmasks[0])
        for word, wmask in zip(views.year_masks[1:], wmasks[1:], strict=True):
            counts += popcount64(word[rows] & wmask)
        return counts

    def pairs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> list[tuple[str | None, str | None, int]]:
        """`(donor, recipient, n_obs)` for every row of one (variable,
        facet_id), in row order, with `None` for the role a one-role
        variable lacks. `n_obs` counts only the years inside `[first_year,
        last_year]` as well as this lookup's window, and is 0 when a row
        has no observations in the requested range. Every pair row remains
        listed."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        return [
            (donor or None, recipient or None, n_obs)
            for donor, recipient, n_obs in zip(
                _decode(views.donor_dictionary, views.donors[rows]),
                _decode(views.recipient_dictionary, views.recipients[rows]),
                cast("list[int]", counts.tolist()),
                strict=True,
            )
        ]

    def n_obs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """Summed `n_obs` over every row of one (variable, facet_id),
        counted inside `[first_year, last_year]` as well as this lookup's window."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return 0
        return int(self._counts(rows, first_year=first_year, last_year=last_year).sum())

    def rows_with_data(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """Count pair rows for `variable` and `facet_id` with at least one year
        inside `[first_year, last_year]` and the lookup's window. Uses the year
        masks without decoding the keys.
        """
        rows = self._group(variable, facet_id)
        if rows is None:
            return 0
        return int(np.count_nonzero(self._counts(rows, first_year=first_year, last_year=last_year)))

    def max_n_obs(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> int:
        """The largest one row's `n_obs` among one (variable, facet_id)'s rows, counted
        inside `[first_year, last_year]` as well as this lookup's window. 0 with no
        row."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return 0
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        return int(counts.max()) if counts.size else 0

    def year_span(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> tuple[int, int] | None:
        """The earliest and latest years any row of one (variable, facet_id) has data inside
        `[first_year, last_year]` as well as this lookup's window; None with no data."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return None
        wmasks = _window_words(self._horizon, first_year=first_year, last_year=last_year)
        words = [
            int(np.bitwise_or.reduce(masks[rows] & wmask)) if rows.stop > rows.start else 0
            for masks, wmask in zip(self._views.year_masks, wmasks, strict=True)
        ]
        occupied = [index for index, word in enumerate(words) if word]
        if not occupied:
            return None
        first_word, last_word = occupied[0], occupied[-1]
        lowest = (words[first_word] & -words[first_word]).bit_length() - 1
        highest = words[last_word].bit_length() - 1
        epoch = self._horizon.epoch_year
        return (
            epoch + MASK_WORD_BITS * first_word + lowest,
            epoch + MASK_WORD_BITS * last_word + highest,
        )

    def members_with_data(
        self,
        *,
        variable: str,
        facet_id: str,
        member_is_donor: bool,
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> frozenset[str]:
        """The distinct dcids on one role (the provider with `member_is_donor`, else the
        recipient) among one (variable, facet_id)'s rows with an observation inside
        `[first_year, last_year]`, decoding only those distinct codes."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return frozenset()
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        codes, names = (
            (views.donors[rows], views.donor_dictionary)
            if member_is_donor
            else (views.recipients[rows], views.recipient_dictionary)
        )
        return frozenset(_decode(names, np.unique(codes[counts > 0]))) - {ABSENT_ENTITY}

    def head_pairs(
        self,
        *,
        variable: str,
        facet_id: str,
        limit: int,
        first_year: int | None = None,
        last_year: int | None = None,
        member_is_donor: bool,
        has_opposite: bool,
        member_sorts_first: bool = True,
        with_data: bool = False,
    ) -> list[tuple[str, str | None, int]]:
        """Returns the first `limit` rows ranked as caller-built role tuples,
        decoding strings only for the returned rows. `with_data` skips rows, or
        summed members, with no observations inside `[first_year, last_year]`
        before the cut.

        `member_is_donor` selects the returned role. With no opposite role,
        rows sharing a member are summed and sorted by member. With both
        roles, `member_sorts_first` selects the primary key, and the role a
        one-role variable lacks reads as a `None` opposite. Sorted dictionary
        codes preserve string order, so each group needs one numpy sort.
        """
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        counts = self._counts(rows, first_year=first_year, last_year=last_year)
        if member_is_donor:
            member_codes, opposite_codes = views.donors[rows], views.recipients[rows]
            member_names, opposite_names = views.donor_dictionary, views.recipient_dictionary
        else:
            member_codes, opposite_codes = views.recipients[rows], views.donors[rows]
            member_names, opposite_names = views.recipient_dictionary, views.donor_dictionary

        if not has_opposite:
            head_codes, inverse = np.unique(member_codes, return_inverse=True)
            summed = np.zeros(head_codes.size, dtype=np.int64)
            np.add.at(summed, inverse, counts)
            if with_data:
                head_codes, summed = head_codes[summed > 0], summed[summed > 0]
            return [
                (name, None, n)
                for name, n in zip(
                    _decode(member_names, head_codes[:limit]),
                    cast("list[int]", summed[:limit].tolist()),
                    strict=True,
                )
            ]

        if with_data:
            kept = counts > 0
            member_codes, opposite_codes, counts = (
                member_codes[kept],
                opposite_codes[kept],
                counts[kept],
            )
        primary, secondary = (
            (member_codes, opposite_codes) if member_sorts_first else (opposite_codes, member_codes)
        )
        order = np.lexsort((secondary, primary))[:limit]
        return [
            (member_name, opposite_name or None, n)
            for member_name, opposite_name, n in zip(
                _decode(member_names, member_codes[order]),
                _decode(opposite_names, opposite_codes[order]),
                cast("list[int]", counts[order].tolist()),
                strict=True,
            )
        ]

    def pair_year_counts(
        self,
        *,
        variable: str,
        facet_id: str,
        first_year: int | None = None,
        last_year: int | None = None,
        member_is_donor: bool,
        has_opposite: bool,
    ) -> list[tuple[str, str | None, tuple[tuple[int, int], ...]]]:
        """Each row of one (variable, facet_id) with data inside `[first_year, last_year]`
        as well as this lookup's window, keyed as `head_pairs` keys it, with each year
        it has data in and the observations there, ascending: one a row, summed over the
        rows sharing a member when there is no opposite role, as a one-year `head_pairs`
        window counts them. Unordered, and read in one pass over the rows' year masks."""
        rows = self._group(variable, facet_id)
        if rows is None:
            return []
        views = self._views
        wmasks = _window_words(self._horizon, first_year=first_year, last_year=last_year)
        words = np.stack(
            [masks[rows] & wmask for masks, wmask in zip(views.year_masks, wmasks, strict=True)],
            axis=1,
        )
        # Bit `b` of word `w` marks year `epoch_year + 64 * w + b`: little-endian bytes
        # unpacked least significant bit first keep that order.
        bits = np.unpackbits(words.astype("<u8").view(np.uint8), axis=1, bitorder="little")
        held = np.flatnonzero(bits.any(axis=0))
        counts = bits[:, held].astype(np.int64)
        if member_is_donor:
            member_codes, opposite_codes = views.donors[rows], views.recipients[rows]
            member_names, opposite_names = views.donor_dictionary, views.recipient_dictionary
        else:
            member_codes, opposite_codes = views.recipients[rows], views.donors[rows]
            member_names, opposite_names = views.recipient_dictionary, views.donor_dictionary
        if not has_opposite:
            member_codes, inverse = np.unique(member_codes, return_inverse=True)
            summed = np.zeros((member_codes.size, held.size), dtype=np.int64)
            np.add.at(summed, inverse, counts)
            counts = summed
        kept = counts.any(axis=1)
        years = (self._horizon.epoch_year + held).tolist()
        by_row = [
            tuple((years[i], int(row[i])) for i in np.flatnonzero(row)) for row in counts[kept]
        ]
        opposites = (
            _decode(opposite_names, opposite_codes[kept]) if has_opposite else [""] * len(by_row)
        )
        return [
            (member, opposite or None, year_counts)
            for member, opposite, year_counts in zip(
                _decode(member_names, member_codes[kept]), opposites, by_row, strict=True
            )
        ]


@dataclass(frozen=True, slots=True)
class _RowViews:
    """`PairRows`' numpy views over its table's buffers, and the provider and
    recipient dictionaries (Arrow arrays, decoded per returned code)."""

    variables: np.ndarray
    facets: np.ndarray
    donors: np.ndarray
    recipients: np.ndarray
    n_obs: np.ndarray
    year_masks: tuple[np.ndarray, ...]
    donor_dictionary: pa.Array
    recipient_dictionary: pa.Array


__all__ = [
    "BoundRoles",
    "CoverageIndex",
    "Estimate",
    "FacetCoverage",
    "FamilyLatest",
    "Headline",
    "PairGroup",
    "PairRows",
    "ProvenanceShape",
    "Role",
    "SeriesKey",
    "SeriesSelection",
    "VariableCoverage",
    "YearCount",
    "missing_year",
]

# Not re-exported: `FacetMetadata` (imported for the `facet_metadata`
# property's type) is in and is exported from `dfo_data_tools.indexes.series_coverage.schema`.
