"""Protocol tests for member facts. Graph arcs and fixture index rows must
yield the same five-tuple, constraints, and declared roles.
"""

from __future__ import annotations

import dataclasses

import pytest

from dfo_apis.search.families.series import member_facts
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts, IndexMemberFacts
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _arcs_from_row(row: StatVarRow) -> dict:
    """Build graph-shaped arcs from the typed fields in `row`."""
    arcs: dict = {
        "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
        "observationProperties": {"nodes": [{"dcid": r} for r in row.observation_properties]},
    }
    if row.population_type:
        arcs["populationType"] = {"nodes": [{"dcid": row.population_type}]}
    if row.stat_type:
        arcs["statType"] = {"nodes": [{"dcid": row.stat_type}]}
    if row.measurement_qualifier:
        arcs["measurementQualifier"] = {"nodes": [{"dcid": row.measurement_qualifier}]}
    if row.measurement_denominator:
        arcs["measurementDenominator"] = {"nodes": [{"dcid": row.measurement_denominator}]}
    for prop, value in row.constraint_properties.items():
        arcs[prop] = {"nodes": [{"dcid": value}]}
    return arcs


def _real_crs_row() -> StatVarRow:
    """Return a fixture row with a qualifier and at least 3 constraints."""
    index = get_index()
    for row in index.statvars:
        if row.measurement_qualifier and len(row.constraint_properties) >= 3:
            return row
    raise AssertionError("fixture index carries no StatVarRow rich enough for this test")


def test_read_five_tuple_agrees_between_arcs_and_index_sources():
    row = _real_crs_row()
    arcs_facts = ArcsMemberFacts(arcs=_arcs_from_row(row))
    index_facts = IndexMemberFacts(row=row)

    assert arcs_facts.read_five_tuple() == index_facts.read_five_tuple()


def test_read_constraints_agrees_between_arcs_and_index_sources():
    row = _real_crs_row()
    arcs_facts = ArcsMemberFacts(arcs=_arcs_from_row(row))
    index_facts = IndexMemberFacts(row=row)

    assert arcs_facts.read_constraints() == index_facts.read_constraints()
    assert arcs_facts.read_constraints() == dict(row.constraint_properties)


def test_read_declared_roles_agrees_between_arcs_and_index_sources():
    row = _real_crs_row()
    arcs_facts = ArcsMemberFacts(arcs=_arcs_from_row(row))
    index_facts = IndexMemberFacts(row=row)

    assert arcs_facts.read_declared_roles() == index_facts.read_declared_roles()
    assert arcs_facts.read_declared_roles() == row.observation_properties


def test_index_sourced_member_reports_no_unresolved_constraints():
    """Packaged rows contain resolved facts, so unresolved constraints are empty."""
    row = _real_crs_row()

    assert IndexMemberFacts(row=row).read_unresolved_constraints() == frozenset()


def test_arcs_sourced_member_still_reports_unresolved_constraints():
    """A declared constraint node without a dcid is unresolved."""
    arcs = {
        "constraintProperties": {"nodes": [{"dcid": "crsPurpose"}]},
        "crsPurpose": {"nodes": [{}]},  # present, but no dcid/value: unresolved
    }

    assert ArcsMemberFacts(arcs=arcs).read_unresolved_constraints() == frozenset({"crsPurpose"})


class _DatasetMembers:
    """The one read `IndexMemberFacts.read_dataset` makes of a code index."""

    def __init__(self, members: dict[str, tuple[str, ...]]) -> None:
        self._members = members
        self.memos: dict[object, object] = {}

    def provenances_of(self, dataset: str) -> tuple[str, ...]:
        return self._members.get(dataset, (dataset,))


def test_each_index_elects_through_its_own_dataset_members(monkeypatch: pytest.MonkeyPatch):
    """A row read under a new release's index takes that index's dataset members, also after
    the same row was read under the one before, and each recorded dataset set reads its own."""
    row = _real_crs_row()
    both = dataclasses.replace(row, datasets=("elected", "other"))
    alone = dataclasses.replace(row, datasets=("elected",))
    indexes = [_DatasetMembers({"elected": ("old",)}), _DatasetMembers({"elected": ("new",)})]

    read = []
    for index in (*indexes, indexes[0]):
        monkeypatch.setattr(member_facts, "get_index", lambda index=index: index)
        for recorded in (both, alone):
            elected = IndexMemberFacts(row=recorded, dataset="elected").read_dataset()
            assert elected is not None
            read.append((elected.provenances, elected.recorded_provenances))

    old = [(("old",), ("old", "other")), (("old",), ("old",))]
    new = [(("new",), ("new", "other")), (("new",), ("new",))]
    assert read == [*old, *new, *old]
