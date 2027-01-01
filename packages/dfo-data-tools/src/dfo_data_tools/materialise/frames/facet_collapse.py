"""Resolves duplicate `Frame.build` grain keys across facets: the best-ranked facet's rows win."""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import array_kernel

from dfo_data_tools.materialise.frames.frame_build import (
    # Reuse `frame_build`'s canonicaliser so grain keys match `Frame.build`.
    canonicalize_stat_var_ref,
)
from dfo_data_tools.materialise.vocabulary.window import (
    # Reuse `window`'s year parser so facet ranking matches the window rules.
    leading_year,
)
from dfo_data_tools.platform.telemetry import timings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

logger = logging.getLogger(__name__)

_FACET_ID_COLUMN = "facetId"


class CollapseCell(NamedTuple):
    """`role_values` follows the caller's sorted role order."""

    variable: str
    role_values: tuple[str | None, ...]
    time_period: str | None
    unit: str | None
    measurement_method: str | None
    provenance: str | None
    observation_period: str | None
    facet_id: str | None


def collapse_duplicate_identity_facets_table(
    table: pa.Table,
    *,
    declared_roles: Sequence[str],
    rank_within_series: bool = False,
    ranks: Mapping[str | None, FacetRank] | None = None,
) -> pa.Table:
    """Keep the best-ranked facet's rows for every contested grain key.

    `rank_within_series` collapses each observation group independently. `ranks` replaces ranking by
    rows, for a table with only part of them; if it lacks any facet, every facet ranks by rows, as
    the two scales differ.
    """
    facet_id_column = table[_FACET_ID_COLUMN]
    distinct = pc.count_distinct(facet_id_column, mode="all")
    distinct_facets = distinct.as_py()
    if distinct_facets <= 1:
        return table

    if ranks is not None and rank_within_series:
        raise ValueError("ranks are a whole table's; a within-series rank reads the cells")
    assert table["variableMeasured"].null_count == 0  # `observation_schema` guarantees it
    unranked = (
        set(pc.unique(facet_id_column).to_pylist()) - ranks.keys() if ranks is not None else set()
    )
    if ranks is not None and unranked:
        timings.count("collapse_rank_fallbacks")
        logger.info(
            "facet collapse ranks by rows: %d facets unranked",
            len(unranked),
            extra={
                JSON_FIELDS_ATTR: {
                    "collapse_rank_fallback": True,
                    "unranked_facets": sorted(unranked, key=str),
                }
            },
        )
        ranks = None
    keep = _columnar_keep_mask(
        table,
        sorted_declared_roles=sorted(declared_roles),
        rank_within_series=rank_within_series,
        ranks=ranks,
    )
    return table.filter(keep)


def keep_mask(
    cells: Sequence[CollapseCell],
    *,
    rank_within_series: bool,
    ranks: Mapping[str | None, FacetRank] | None = None,
) -> tuple[bool, ...]:
    """The cells that `collapse_duplicate_identity_facets_table` keeps, in input order.

    A caller holding part of a member's table passes `ranks` built over the whole table, so the
    winner does not depend on the cells it holds. `ranks` must name every facet, else
    `ValueError`, and applies only without `rank_within_series`.
    """
    if ranks is not None and rank_within_series:
        raise ValueError("ranks are a whole table's; a within-series rank reads the cells")
    keep = _duplicate_facet_keep_mask(cells, rank_within_series=rank_within_series, ranks=ranks)
    return keep if keep is not None else (True,) * len(cells)


def _non_null_variable(value: str | None) -> str:
    assert value is not None
    return value


def _columnar_keep_mask(
    table: pa.Table,
    *,
    sorted_declared_roles: Sequence[str],
    rank_within_series: bool,
    ranks: Mapping[str | None, FacetRank] | None,
) -> pa.Array:
    """`keep_mask` on dictionary codes, for a table with more than one `facetId`."""
    role_codes = [_dictionary_codes(table[role]) for role in sorted_declared_roles]
    facet_codes = _dictionary_codes(table[_FACET_ID_COLUMN])
    time_codes = _dictionary_codes(table["TIME_PERIOD"])
    series = [codes.raw for codes in role_codes] if rank_within_series else []

    group = _combined_codes([*series, facet_codes.raw])
    leading_years = pa.array(
        [leading_year(value) for value in time_codes.distinct], type=pa.int64()
    )
    group_stats = (
        pa.table(
            {
                "group": group.codes,
                "facet": facet_codes.raw.codes,
                "has_period": _flat(pc.is_valid(table["observationPeriod"])),
                "year": array_kernel("take", leading_years, time_codes.raw.codes),
            }
        )
        .group_by("group", use_threads=False)
        .aggregate(
            [
                ("facet", "min"),
                ("group", "count"),
                ("has_period", "any"),
                ("year", "min"),
                ("year", "max"),
            ]
        )
        .sort_by("group")
    )
    rank_by_group: list[FacetRank] = []
    for facet, rows, has_period, first_year, last_year in zip(
        group_stats["facet_min"].to_pylist(),
        group_stats["group_count"].to_pylist(),
        group_stats["has_period_any"].to_pylist(),
        group_stats["year_min"].to_pylist(),
        group_stats["year_max"].to_pylist(),
        strict=True,
    ):
        assert facet is not None and rows is not None and has_period is not None
        facet_id = facet_codes.distinct[facet]
        rank_by_group.append(
            ranks[facet_id]
            if ranks is not None
            else facet_rank(
                FacetRankStats(
                    facet_id=facet_id,
                    has_period=has_period,
                    rows=rows,
                    span_years=(
                        last_year - first_year
                        if first_year is not None and last_year is not None
                        else -1
                    ),
                )
            )
        )
    # `facet_rank` ends on the id, so ranks in a group are strict and positions pick the same
    # winner.
    position_by_group = [0] * group.count
    for position, group_code in enumerate(
        sorted(range(group.count), key=rank_by_group.__getitem__)
    ):
        position_by_group[group_code] = position
    row_position = array_kernel("take", pa.array(position_by_group, type=pa.int64()), group.codes)

    grain = _combined_codes(
        [
            *series,
            _dictionary_codes(table["variableMeasured"]).normalised(_grain_variable),
            *(codes.normalised(_nfc) for codes in role_codes),
            time_codes.normalised(_nfc),
            *(
                _dictionary_codes(table[column]).normalised(_nfc)
                for column in ("unit", "measurementMethod", "provenance")
            ),
        ]
    )
    best_position = _flat(
        pa.table({"grain": grain.codes, "position": row_position})
        .group_by("grain", use_threads=False)
        .aggregate([("position", "min")])
        .sort_by("grain")["position_min"]
    )
    return array_kernel("equal", row_position, array_kernel("take", best_position, grain.codes))


class _Codes(NamedTuple):
    codes: pa.Array
    count: int


class _ColumnCodes(NamedTuple):
    raw: _Codes
    distinct: list[str | None]

    def normalised(self, normalise: Callable[[str | None], str | None]) -> _Codes:
        code_by_value: dict[str | None, int] = {}
        remap = [
            code_by_value.setdefault(normalise(value), len(code_by_value))
            for value in self.distinct
        ]
        codes = array_kernel("take", pa.array(remap, type=pa.int64()), self.raw.codes)
        return _Codes(codes, len(code_by_value))


def _dictionary_codes(column: pa.ChunkedArray) -> _ColumnCodes:
    """Null is a distinct value."""
    distinct = pc.unique(column)
    codes = _flat(pc.index_in(column, value_set=distinct, skip_nulls=False))
    return _ColumnCodes(_Codes(codes.cast(pa.int64()), len(distinct)), distinct.to_pylist())


def _flat(values: pa.Array | pa.ChunkedArray) -> pa.Array:
    """Only for fixed-width columns, whose concatenation has no offset limit."""
    if isinstance(values, pa.Array):
        return values
    return pa.concat_arrays(values.chunks) if values.num_chunks else pa.array([], values.type)


def _combined_codes(columns: Sequence[_Codes]) -> _Codes:
    """Products stay below the row count squared."""
    combined = columns[0]
    for column in columns[1:]:
        merged = array_kernel(
            "add",
            array_kernel("multiply", combined.codes, pa.scalar(column.count, pa.int64())),
            column.codes,
        )
        encoded = array_kernel("dictionary_encode", merged)
        assert isinstance(encoded, pa.DictionaryArray)
        combined = _Codes(encoded.indices.cast(pa.int64()), len(encoded.dictionary))
    return combined


def _grain_variable(value: str | None) -> str | None:
    return _nfc(canonicalize_stat_var_ref(_non_null_variable(value)))


def _duplicate_facet_keep_mask(
    cells: Sequence[CollapseCell],
    *,
    rank_within_series: bool,
    ranks: Mapping[str | None, FacetRank] | None = None,
) -> tuple[bool, ...] | None:
    """`None` for at most one facet."""

    def series(cell: CollapseCell) -> tuple[str | None, ...]:
        return cell.role_values if rank_within_series else ()

    cells_by_group: dict[tuple[tuple[str | None, ...], str | None], list[CollapseCell]] = {}
    for cell in cells:
        cells_by_group.setdefault((series(cell), cell.facet_id), []).append(cell)

    if len({facet_id for _series, facet_id in cells_by_group}) <= 1:
        return None

    if ranks is not None and (unranked := {fid for _s, fid in cells_by_group} - ranks.keys()):
        raise ValueError(f"no rank given for facets {sorted(map(str, unranked))!r}")
    rank_by_group = {
        group: ranks[group[1]] if ranks is not None else _facet_selection_rank(group_cells)
        for group, group_cells in cells_by_group.items()
    }

    type SeriesGrainKey = tuple[tuple[str | None, ...], tuple[object, ...]]
    grain_key_by_cell: list[SeriesGrainKey] = []
    facet_ids_by_grain_key: dict[SeriesGrainKey, set[str | None]] = {}
    for cell in cells:
        key = (series(cell), _grain_key(cell))
        grain_key_by_cell.append(key)
        facet_ids_by_grain_key.setdefault(key, set()).add(cell.facet_id)

    winner_by_contested_key = {
        key: min(((key[0], fid) for fid in facet_ids), key=rank_by_group.__getitem__)[1]
        for key, facet_ids in facet_ids_by_grain_key.items()
        if len(facet_ids) > 1
    }

    return tuple(
        key not in winner_by_contested_key or cell.facet_id == winner_by_contested_key[key]
        for cell, key in zip(cells, grain_key_by_cell, strict=True)
    )


def _grain_key(cell: CollapseCell) -> tuple[object, ...]:
    """Must match `Frame.build`'s grain key, NFC normalisation included."""
    return (
        _nfc(canonicalize_stat_var_ref(cell.variable)),
        tuple(_nfc(value) for value in cell.role_values),
        _nfc(cell.time_period),
        _nfc(cell.unit),
        _nfc(cell.measurement_method),
        _nfc(cell.provenance),
    )


def _nfc(value: str | None) -> str | None:
    if value is None or value.isascii():
        return value
    return unicodedata.normalize("NFC", value)


class FacetRankStats(NamedTuple):
    facet_id: str | None
    has_period: bool
    rows: int
    span_years: int


type FacetRank = tuple[int, int, int, int, tuple[int, int, str] | tuple[int, str]]


def facet_rank(stats: FacetRankStats) -> FacetRank:
    """Smallest wins: has an id, states a period, most rows, widest span, then id."""
    return (
        0 if stats.facet_id is not None else 1,
        0 if stats.has_period else 1,
        -stats.rows,
        -stats.span_years,
        facet_id_sort_key(stats.facet_id),
    )


def _facet_selection_rank(facet_cells: Sequence[CollapseCell]) -> FacetRank:
    served_years = [
        year for cell in facet_cells if (year := leading_year(cell.time_period)) is not None
    ]
    return facet_rank(
        FacetRankStats(
            facet_id=facet_cells[0].facet_id,
            has_period=any(cell.observation_period is not None for cell in facet_cells),
            rows=len(facet_cells),
            span_years=(max(served_years) - min(served_years)) if served_years else -1,
        )
    )


def facet_id_sort_key(facet_id: str | None) -> tuple[int, int, str] | tuple[int, str]:
    """Numeric order for decimal ids, capped at 32 digits to stay under Python's `int()` limit."""
    if facet_id is not None and facet_id.isdecimal() and len(facet_id) <= 32:
        return (0, int(facet_id), facet_id)
    return (1, facet_id or "")
