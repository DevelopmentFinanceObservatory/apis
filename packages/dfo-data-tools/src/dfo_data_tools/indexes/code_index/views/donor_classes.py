"""The providers an official-finance measure counts: ODA is official finance, so private providers
are left out of its provider side.

The index loader, the coverage view, observation ingestion and Search's preview all apply
`official_exclusions`, so they must agree.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.code_index.model.scope_conventions import OFFICIAL_DONOR_MEASURES
from dfo_data_tools.indexes.code_index.model.shared import per_index

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.code_index.model.types import PartyRow, StatVarRow

OfficialExclusions = Mapping[tuple[str, str], frozenset[str]]


def official_finance_tables() -> frozenset[str]:
    return frozenset(row.dataset for row in OFFICIAL_DONOR_MEASURES if row.flow_system is None)


def official_exclusions(
    parties: Iterable[PartyRow], statvars: Iterable[StatVarRow]
) -> dict[tuple[str, str], frozenset[str]]:
    """The private providers each `(variable, table)` of an official-finance measure publishes. The
    loader records it before `without_excluded` drops any, so DAC2a's are included.
    """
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
    """Only tables that exclude on every variable: the CRS excludes on ODA flows alone."""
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


@per_index
def provenance_exclusions(index: CodeIndex) -> dict[str, dict[str, list[str]]]:
    """`official_exclusions` by member provenance. A table leaves the same providers out of every
    variable that leaves any out, so the two lists name every pair. The coverage view keys on
    this, so only a change to what is left out moves that view.
    """
    donors: dict[str, frozenset[str]] = {}
    variables: dict[str, set[str]] = {}
    for (variable, table), excluded in index.official_exclusions.items():
        donors[table] = excluded
        variables.setdefault(table, set()).add(variable)
    return {
        provenance: {"donors": sorted(donors[table]), "variables": sorted(variables[table])}
        for table in sorted(donors)
        for provenance in index.provenances_of(table)
    }


def exclusions_by_provenance(exclusions: ProvenanceExclusions) -> OfficialExclusions:
    return {
        (variable, provenance): frozenset(held["donors"])
        for provenance, held in exclusions.items()
        for variable in held["variables"]
    }


def without_excluded(party: PartyRow) -> PartyRow:
    """A total keeps its publication and whole marker, so `DACPrivateDonors` stays in "all donors
    including private", which readers filter by `official_exclusions`.
    """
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


@dataclasses.dataclass(frozen=True, slots=True)
class _Grouped:
    exclusions: OfficialExclusions
    groups: tuple[tuple[str, pa.Array, pa.Array], ...]
    union: pa.Array


_last_grouped: list[_Grouped] = []


def _grouped(exclusions: OfficialExclusions) -> _Grouped:
    """Kept for the last mapping grouped. The entry is read once, so another thread cannot hand back
    its groups.
    """
    last = next(iter(_last_grouped), None)
    if last is not None and last.exclusions is exclusions:
        return last
    variables: dict[tuple[str, frozenset[str]], list[str]] = {}
    for (variable, table), donors in exclusions.items():
        variables.setdefault((table, donors), []).append(variable)
    grouped = _Grouped(
        exclusions=exclusions,
        groups=tuple(
            (table, pa.array(sorted(donors), pa.string()), pa.array(held, pa.string()))
            for (table, donors), held in variables.items()
        ),
        union=pa.array(
            sorted({donor for (_table, donors) in variables for donor in donors}), pa.string()
        ),
    )
    _last_grouped[:] = [grouped]
    return grouped


def _encoded(column: _Column) -> pa.DictionaryArray:
    if isinstance(column, pa.ChunkedArray):
        if pa.types.is_dictionary(column.type):
            column = column.unify_dictionaries()
        column = column.combine_chunks()
    return cast(
        "pa.DictionaryArray",
        column if pa.types.is_dictionary(column.type) else pc.dictionary_encode(column),
    )


def _in(column: pa.DictionaryArray, value_set: pa.Array) -> pa.BooleanArray:
    """Tested once per dictionary entry. A null cell is not in the set."""
    hit = pc.is_in(column.dictionary, value_set=value_set).fill_null(False)
    return cast("pa.BooleanArray", pc.take(hit, column.indices).fill_null(False))


def excluded_rows(
    exclusions: OfficialExclusions, *, variables: _Column, tables: _Column, donors: _Column
) -> tuple[pa.BooleanArray | None, dict[tuple[str, str], frozenset[str]]]:
    """A mask of rows whose provider their `(variable, table)` does not exclude, `None` when all are
    kept, and the providers dropped per pair. A null cell excludes nothing. PyArrow alone, since
    `dfo_data_tools.materialise` installs without numpy.
    """
    if not exclusions or not len(donors):
        return None, {}
    grouped = _grouped(exclusions)
    donor_column = _encoded(donors)
    candidate = _in(donor_column, grouped.union)
    if not pc.any(candidate).as_py():
        return None, {}
    positions = pc.indices_nonzero(candidate)
    donor_column = cast("pa.DictionaryArray", donor_column.take(positions))
    variable_column = _encoded(variables.take(positions))
    table_column = _encoded(tables.take(positions))
    left_out = pa.repeat(False, len(donor_column))
    for table, excluded, held in grouped.groups:
        in_table = _in(table_column, pa.array([table], pa.string()))
        held_out = pc.and_(in_table, _in(variable_column, held))
        held_out = pc.and_(held_out, _in(donor_column, excluded))
        left_out = cast("pa.BooleanArray", pc.or_(left_out, held_out))
    if not pc.any(left_out).as_py():
        return None, {}
    found = (
        pa.table(
            {
                "variable": variable_column.filter(left_out).cast(pa.string()),
                "table": table_column.filter(left_out).cast(pa.string()),
                "donor": donor_column.filter(left_out).cast(pa.string()),
            }
        )
        .group_by(["variable", "table", "donor"])
        .aggregate([])
        .to_pylist()
    )
    withheld: dict[tuple[str, str], set[str]] = {}
    for row in found:
        withheld.setdefault((row["variable"], row["table"]), set()).add(row["donor"])
    return (
        cast("pa.BooleanArray", pc.invert(pc.replace_with_mask(candidate, candidate, left_out))),
        {key: frozenset(held) for key, held in withheld.items()},
    )


def private_donors_left_out(count: int) -> str:
    """A `count` of 0 states it without a count, when only the private providers' total is left out."""
    if count == 0:
        return (
            "Private donors that report to this table are left out because their flows are "
            "private development finance."
        )
    if count == 1:
        return (
            "One private donor that reports to this table is left out because its flows are "
            "private development finance."
        )
    return (
        f"The {count} private donors that report to this table, such as foundations, are "
        "left out because their flows are private development finance."
    )
