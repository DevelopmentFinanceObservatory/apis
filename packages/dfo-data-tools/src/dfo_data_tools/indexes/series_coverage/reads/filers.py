from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import (
    ROLE_COLUMNS,
    dense_keys,
    dictionary_codes,
    distinct_sorted,
    found_codes,
    runs_of,
)
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import years_of
from dfo_data_tools.indexes.series_coverage.reads.rows import CoverageRows
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    FACET_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
)

# The column of `CoverageIndex.series_provenances` naming the provenance filing an observation group.
_PROVENANCE_COLUMN = "provenance"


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
    series = distinct_sorted(np.sort((keys * width_variable + variables) * width_filer + filers))
    pairs = series // width_filer
    filer = series % width_filer
    del series
    key_ids, key_counts = runs_of(distinct_sorted(pairs) // width_variable)
    per_filer, counts = runs_of(np.sort((pairs // width_variable) * width_filer + filer))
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
                names[int(provenance_codes[start])]: years_of(words.tolist(), self._rows.horizon)
                for start, words in zip(starts.tolist(), held, strict=True)
            }
        )

    def series_provenances(self, *, variables: Collection[str], bound: BoundRoles) -> pa.Table:
        """See `CoverageIndex.series_provenances`."""
        rows = self._rows.table.take(self._rows.positions(variables, bound)).combine_chunks()
        facet_codes = (
            dictionary_codes(rows[FACET_COLUMN]) if rows.num_rows else np.zeros(0, np.int64)
        )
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
        filer = self._facet_filers(tuple(filers))[
            dictionary_codes(self._rows.table[FACET_COLUMN])[positions]
        ]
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
        query_variables = found_codes(queries[VARIABLE_COLUMN], self._rows.table[VARIABLE_COLUMN])
        columns = [group_of[variable_codes]]
        query_columns = [group_of[query_variables]]
        dictionaries: list[pa.Array] = []
        for role, column in ROLE_COLUMNS.items():
            dictionaries.append(
                cast("pa.DictionaryArray", self._rows.table[column].chunk(0)).dictionary
            )
            if role in open_roles:
                columns.append(np.zeros(positions.size, dtype=np.int64))
                query_columns.append(np.zeros(queries.num_rows, dtype=np.int64))
            else:
                columns.append(
                    dictionary_codes(self._rows.table[column])[positions].astype(np.int64)
                )
                query_columns.append(found_codes(queries[column], self._rows.table[column]))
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
        dense, key_rows = dense_keys(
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
        for position, (role, column) in enumerate(ROLE_COLUMNS.items(), start=1):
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
        filed[dictionary_codes(self._rows.table[FACET_COLUMN])[positions]] = True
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
