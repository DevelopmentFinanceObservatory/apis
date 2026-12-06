"""The donors an official-finance measure counts.

ODA is official finance, so a private donor is no member of the donor side of an ODA variable
(`code_index.scope_conventions.OFFICIAL_DONOR_MEASURES`). `official_exclusions` names, for each
such variable and each table publishing it, the private donors that table publishes on its
donor side. Three builds apply it, and every reader reads their output:

- the code index loader drops the private members' publications on a table every variable of
  which counts official finance alone, DAC2a's (`official_finance_tables`, `without_excluded`);
- the coverage view drops the coverage rows of an excluded donor and records the donors it
  dropped by provenance (`graph_release.coverage.withheld_rows`), reading the exclusions by
  provenance (`provenance_exclusions`) in place of the code index;
- observation ingestion drops an excluded donor's observations from every read
  (`materialise.observation_rows.stream_observation_batches`), and Search's preview drops its
  role series (`search.engine.clients.sdmx.official_role_series`).

The coverage view and the mint's ingestion decide each row through `excluded_rows`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from code_index.scope_conventions import OFFICIAL_DONOR_MEASURES
from code_index.shared import per_index

if TYPE_CHECKING:
    from code_index.query import CodeIndex
    from code_index.types import PartyRow, StatVarRow

OfficialExclusions = Mapping[tuple[str, str], frozenset[str]]
"""The donors each `(variable, table)` of an official-finance measure leaves out
(`official_exclusions`)."""


def official_finance_tables() -> frozenset[str]:
    """The tables every variable of which counts official finance alone: DAC2a's."""
    return frozenset(row.dataset for row in OFFICIAL_DONOR_MEASURES if row.flow_system is None)


def official_exclusions(
    parties: Iterable[PartyRow], statvars: Iterable[StatVarRow]
) -> dict[tuple[str, str], frozenset[str]]:
    """The private donors, totals included, each table publishes on its donor side, by each
    `(variable, table)` whose variable counts official finance alone there
    (`OFFICIAL_DONOR_MEASURES`): every DAC2a variable, and each CRS variable whose type of flow
    is ODA (10) or private sector instruments (60). A pair whose table publishes no private
    donor has no entry. The loader records it before it drops any publication
    (`without_excluded`), so DAC2a's private members are in it."""
    private: dict[str, set[str]] = {}
    for party in parties:
        for table, axis in party.published:
            if axis == "origin" and party.class_of(party.kind_in(table)) == "private":
                private.setdefault(table, set()).add(party.dcid)
    excluded = {table: frozenset(dcids) for table, dcids in private.items()}
    measures = {row.dataset: row for row in OFFICIAL_DONOR_MEASURES}
    found: dict[tuple[str, str], frozenset[str]] = {}
    for statvar in statvars:
        for table in statvar.datasets:
            row = measures.get(table)
            if row is None or not (donors := excluded.get(table)):
                continue
            if (
                row.flow_system is None
                or statvar.constraint_properties.get(row.flow_system) in row.flows
            ):
                found[statvar.dcid, table] = donors
    return found


@per_index
def table_exclusions(index: CodeIndex) -> dict[str, frozenset[str]]:
    """The donors every variable of a table excludes (`CodeIndex.official_exclusions`), by
    table, for the tables that exclude some on each of their variables: DAC2a's private
    donors, its private donors' total among them. The CRS excludes them on its ODA flows
    alone, so it has no entry."""
    variables: dict[str, set[str]] = {}
    for statvar in index.statvars:
        for table in statvar.datasets:
            variables.setdefault(table, set()).add(statvar.dcid)
    found: dict[str, frozenset[str]] = {}
    for table, held in variables.items():
        excluded = [index.official_exclusions.get((variable, table)) for variable in held]
        if excluded and all(donors is not None for donors in excluded):
            found[table] = frozenset.intersection(*cast("list[frozenset[str]]", excluded))
    return found


ProvenanceExclusions = Mapping[str, Mapping[str, list[str]]]
"""`official_exclusions` keyed by provenance, in the JSON form a view key reads
(`provenance_exclusions`): each provenance's `donors` and `variables`, both sorted."""


@per_index
def provenance_exclusions(index: CodeIndex) -> dict[str, dict[str, list[str]]]:
    """`index`'s `official_exclusions` by each member provenance of each table
    (`CodeIndex.provenances_of`): the donors the table leaves out and the variables leaving
    them out. A table leaves the same donors out of each variable that leaves any out, its
    private donors, so the two lists hold every pair. The coverage view keys on it and reads
    it in place of the code index (`graph_release.views.coverage_view_build`), so only a
    change to what is left out moves that view.

    Raises `ValueError` where a table leaves different donors out of two variables."""
    donors: dict[str, frozenset[str]] = {}
    variables: dict[str, set[str]] = {}
    for (variable, table), excluded in index.official_exclusions.items():
        if donors.setdefault(table, excluded) != excluded:
            raise ValueError(f"{table} leaves different donors out of its variables")
        variables.setdefault(table, set()).add(variable)
    return {
        provenance: {"donors": sorted(donors[table]), "variables": sorted(variables[table])}
        for table in sorted(donors)
        for provenance in index.provenances_of(table)
    }


def exclusions_by_provenance(exclusions: ProvenanceExclusions) -> OfficialExclusions:
    """`exclusions` (`provenance_exclusions`) as the donors each `(variable, provenance)`
    leaves out, the form `excluded_rows` reads."""
    return {
        (variable, provenance): frozenset(held["donors"])
        for provenance, held in exclusions.items()
        for variable in held["variables"]
    }


def without_excluded(party: PartyRow) -> PartyRow:
    """`party` less its donor-side publication on each table every variable of which counts
    official finance alone (`official_finance_tables`), where it is a private member there.
    A total keeps its publication and whole marker: `DACPrivateDonors` stays a member of
    "all donors including private", which a reader filters by `official_exclusions`."""
    tables = official_finance_tables()
    dropped = {
        (table, axis)
        for table, axis in party.published
        if axis == "origin"
        and table in tables
        and party.kind_in(table) != "total"
        and party.class_of(party.kind_in(table)) == "private"
    }
    if not dropped:
        return party
    tables_dropped = {table for table, _axis in dropped}
    published = tuple(pair for pair in party.published if pair not in dropped)
    kept_tables = {table for table, _axis in published}
    return dataclasses.replace(
        party,
        published=published,
        dataset_kinds=tuple(
            (table, kind)
            for table, kind in party.dataset_kinds
            if table not in tables_dropped or table in kept_tables
        ),
    )


type _Column = pa.Array | pa.ChunkedArray


def excluded_rows(
    exclusions: OfficialExclusions, *, variables: _Column, tables: _Column, donors: _Column
) -> tuple[np.ndarray | None, dict[tuple[str, str], frozenset[str]]]:
    """Which rows to keep of rows naming `variables`, `tables` and `donors`, columns of equal
    length, plain or dictionary-encoded strings: a mask keeping each row whose donor its
    `(variable, table)` does not exclude (`official_exclusions`), `None` where every row is
    kept, and the donors left out by each `(variable, table)` that left one out. A null cell
    excludes nothing."""
    if not exclusions or not len(donors):
        return None, {}
    union = sorted({donor for excluded in exclusions.values() for donor in excluded})
    candidate = (
        pc.is_in(_plain(donors), value_set=pa.array(union, pa.string()))
        .fill_null(False)
        .to_numpy(zero_copy_only=False)
    )
    positions = np.flatnonzero(candidate)
    if not len(positions):
        return None, {}
    keep = np.ones(len(donors), dtype=bool)
    withheld: dict[tuple[str, str], set[str]] = {}
    for position, variable, table, donor in zip(
        positions.tolist(),
        _plain(variables).take(positions).to_pylist(),
        _plain(tables).take(positions).to_pylist(),
        cast("list[str]", _plain(donors).take(positions).to_pylist()),
        strict=True,
    ):
        if variable is None or table is None:
            continue
        if donor in exclusions.get((variable, table), ()):
            keep[position] = False
            withheld.setdefault((variable, table), set()).add(donor)
    if keep.all():
        return None, {}
    return keep, {key: frozenset(found) for key, found in withheld.items()}


def _plain(column: _Column) -> _Column:
    return column.cast(pa.string()) if pa.types.is_dictionary(column.type) else column
