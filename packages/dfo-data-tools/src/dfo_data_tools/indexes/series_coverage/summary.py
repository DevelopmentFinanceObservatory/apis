"""A per-variable facet summary built once when the coverage index loads, so a variable card does
not need a scan.

It covers every row: source admission and DFO precedence are a request's concern. Party kinds come
from the code index at read time, since a coverage build does not include them.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import cast

import numpy as np
import pyarrow as pa

from dfo_data_tools.indexes.code_index.model.types import PartyKind, PartyRow
from dfo_data_tools.indexes.series_coverage.coverage_types import COVERAGE_ROLE_AXES, Role
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    FACET_COLUMN,
    FIRST_YEAR_COLUMN,
    LAST_YEAR_COLUMN,
    N_OBS_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    FacetMetadata,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_NO_METADATA = FacetMetadata()
_KIND_PRECEDENCE: tuple[PartyKind, ...] = ("party", "residual", "total")
"""A kind with direct figures comes before one aggregating other parties' figures."""
_ROLE_COLUMNS: dict[Role, str] = {"donor": DONOR_COLUMN, "recipient": RECIPIENT_COLUMN}


@dataclass(frozen=True, slots=True)
class PartyCounts:
    """Distinct parties in one role by code index kind, each counted once under the first of
    `party`, `residual` and `total` it takes, so the kinds sum.

    `private` is a subset of `parties`. `unclassified` parties are not listed or published on no
    dataset on the role's axis.
    """

    parties: int = 0
    private: int = 0
    totals: int = 0
    residual: int = 0
    unclassified: int = 0


@dataclass(frozen=True, slots=True)
class FacetSummary:
    """One facet of one variable. Its years are a union over its series and claim no continuity. A
    role the variable lacks has no `parties` entry.
    """

    facet_id: str
    metadata: FacetMetadata
    first_year: int
    last_year: int
    observations: int
    parties: Mapping[Role, frozenset[str]]


@dataclass(frozen=True, slots=True)
class VariableSummary:
    variable: str
    facets: tuple[FacetSummary, ...]

    @property
    def first_year(self) -> int:
        return min(facet.first_year for facet in self.facets)

    @property
    def last_year(self) -> int:
        return max(facet.last_year for facet in self.facets)

    @property
    def observations(self) -> int:
        return sum(facet.observations for facet in self.facets)

    @property
    def provenances(self) -> frozenset[str]:
        return frozenset(
            facet.metadata.provenance_id
            for facet in self.facets
            if facet.metadata.provenance_id is not None
        )

    def party_counts(
        self, *, parties: Mapping[str, PartyRow], facet_ids: Collection[str] | None = None
    ) -> dict[Role, PartyCounts]:
        """Each party's kind is read for the provenances of the facets that have it."""
        selected = [
            facet for facet in self.facets if facet_ids is None or facet.facet_id in facet_ids
        ]
        roles = sorted({role for facet in selected for role in facet.parties})
        held: dict[Role, dict[str, set[str]]] = {role: defaultdict(set) for role in roles}
        for facet in selected:
            provenance = facet.metadata.provenance_id
            for role, dcids in facet.parties.items():
                for dcid in dcids:
                    datasets = held[role][dcid]
                    if provenance is not None:
                        datasets.add(provenance)
        return {
            role: _split_by_kind(held[role], parties, axis=COVERAGE_ROLE_AXES[role])
            for role in roles
        }


def _split_by_kind(
    held: Mapping[str, Collection[str]], parties: Mapping[str, PartyRow], *, axis: RoleAxis
) -> PartyCounts:
    kinds: Counter[PartyKind | None] = Counter()
    private = 0
    for dcid, datasets in held.items():
        row = parties.get(dcid)
        if row is None:
            kinds[None] += 1
            continue
        taken = row.kinds_over(axis, datasets)
        kind = next((kind for kind in _KIND_PRECEDENCE if kind in taken), None)
        kinds[kind] += 1
        if kind == "party" and row.class_of(kind) == "private":
            private += 1
    return PartyCounts(
        parties=kinds["party"],
        private=private,
        totals=kinds["total"],
        residual=kinds["residual"],
        unclassified=kinds[None],
    )


@dataclass(frozen=True, slots=True)
class _RoleParties:
    """Block `b` has sorted codes `codes[offsets[b]:offsets[b+1]]` into `names`."""

    names: tuple[str, ...]
    offsets: np.ndarray
    codes: np.ndarray


class CoverageSummary:
    """Has one entry per `(variable, facet_id)` block of the index's sorted rows."""

    def __init__(
        self,
        table: pa.Table,
        *,
        variable_codes: Mapping[str, int],
        facet_metadata: Mapping[str, FacetMetadata],
    ) -> None:
        """`table` must be one chunk with dictionary-encoded key columns, rows grouped by
        `(variable, facet_id)`.
        """
        self._variable_codes = variable_codes
        self._facet_metadata = facet_metadata
        variables = _codes(table, VARIABLE_COLUMN)
        facets = _codes(table, FACET_COLUMN)
        changed = (variables[1:] != variables[:-1]) | (facets[1:] != facets[:-1])
        starts = np.flatnonzero(np.r_[True, changed]) if table.num_rows else np.empty(0, np.int64)
        self._block_variables = variables[starts]
        self._block_facets = facets[starts]
        self._facet_names = _dictionary(table, FACET_COLUMN)
        if table.num_rows:
            self._observations = np.add.reduceat(
                table[N_OBS_COLUMN].to_numpy().astype(np.int64), starts
            )
            self._first_years = np.minimum.reduceat(table[FIRST_YEAR_COLUMN].to_numpy(), starts)
            self._last_years = np.maximum.reduceat(table[LAST_YEAR_COLUMN].to_numpy(), starts)
        else:
            self._observations = self._first_years = self._last_years = np.empty(0, np.int64)
        self._parties = {
            role: _role_parties(table, column, starts) for role, column in _ROLE_COLUMNS.items()
        }

    def _blocks(self, variable: str) -> range:
        code = self._variable_codes.get(variable)
        if code is None:
            return range(0)
        needle = self._block_variables.dtype.type(code)
        start = int(np.searchsorted(self._block_variables, needle, side="left"))
        return range(start, int(np.searchsorted(self._block_variables, needle, side="right")))

    def facet_ids(self, variable: str) -> tuple[str, ...]:
        return tuple(
            self._facet_names[int(self._block_facets[block])] for block in self._blocks(variable)
        )

    def variable(self, variable: str) -> VariableSummary | None:
        facets = [self._facet(block) for block in self._blocks(variable)]
        if not facets:
            return None
        return VariableSummary(
            variable=variable, facets=tuple(sorted(facets, key=lambda f: f.facet_id))
        )

    def _facet(self, block: int) -> FacetSummary:
        facet_id = self._facet_names[int(self._block_facets[block])]
        parties: dict[Role, frozenset[str]] = {}
        for role, found in self._parties.items():
            codes = found.codes[found.offsets[block] : found.offsets[block + 1]]
            if codes.size:
                parties[role] = frozenset(found.names[code] for code in codes.tolist())
        return FacetSummary(
            facet_id=facet_id,
            metadata=self._facet_metadata.get(facet_id, _NO_METADATA),
            first_year=int(self._first_years[block]),
            last_year=int(self._last_years[block]),
            observations=int(self._observations[block]),
            parties=parties,
        )


def _codes(table: pa.Table, column: str) -> np.ndarray:
    if table.num_rows == 0:
        return np.empty(0, np.int32)
    return cast("pa.DictionaryArray", table[column].chunk(0)).indices.to_numpy()


def _dictionary(table: pa.Table, column: str) -> tuple[str, ...]:
    if table[column].num_chunks == 0:
        return ()
    dictionary = cast("pa.DictionaryArray", table[column].chunk(0)).dictionary
    return tuple(cast("list[str]", dictionary.to_pylist()))


def _role_parties(table: pa.Table, column: str, starts: np.ndarray) -> _RoleParties:
    """Each block's distinct parties, without `ABSENT_ENTITY`. A boolean array of blocks by parties
    is faster than `np.unique` over the keys.
    """
    names = _dictionary(table, column)
    width = max(len(names), 1)
    blocks = np.repeat(np.arange(starts.size), np.diff(np.r_[starts, table.num_rows]))
    present = np.zeros((starts.size, width), dtype=bool)
    present[blocks, _codes(table, column)] = True
    if ABSENT_ENTITY in names:
        present[:, names.index(ABSENT_ENTITY)] = False
    keys = np.flatnonzero(present)
    return _RoleParties(
        names=names,
        offsets=np.r_[0, np.cumsum(present.sum(axis=1))],
        codes=(keys % width).astype(_code_dtype(len(names))),
    )


def _code_dtype(size: int) -> type[np.unsignedinteger]:
    return np.uint16 if size <= np.iinfo(np.uint16).max + 1 else np.uint32
