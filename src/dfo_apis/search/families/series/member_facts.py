"""Unify recall-sourced arcs and index-sourced rows behind one member-facts API.

Both resolvers use the same readers. Index rows use typed fields directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from dfo_apis.search.families.series.facts import (
    FiveTuple,
    read_constraints,
    read_declared_constraint_properties,
    read_declared_roles,
    read_five_tuple,
    read_name,
    read_unresolved_constraints,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.statvar_members.member_groups import Member
from dfo_data_tools.indexes.statvar_members.types import FiveTuple as MemberFiveTuple
from dfo_data_tools.materialise.facets.candidates import ElectedDataset


class MemberFacts(Protocol):
    """Read one member's identity, constraints, and declared roles."""

    def read_five_tuple(self) -> FiveTuple: ...
    def constraints_known(self) -> bool: ...
    def read_constraints(self) -> dict[str, str]: ...
    def read_declared_constraint_properties(self) -> tuple[str, ...]: ...
    def read_unresolved_constraints(self) -> frozenset[str]: ...
    def read_declared_roles(self) -> tuple[str, ...]: ...
    def read_dataset(self) -> ElectedDataset | None: ...


@per_index
def _elections(_index: CodeIndex) -> dict[tuple[str, tuple[str, ...]], ElectedDataset]:
    """The elected datasets read so far (`IndexMemberFacts.read_dataset`), by elected dataset
    and the datasets a row is recorded under. The rows of an index share a few of each."""
    return {}


def asserted_constraint_properties(facts: MemberFacts) -> frozenset[str] | None:
    """Return every constraint property the member asserts, with or without a resolved value.

    ``None`` when the member's constraints are unknown, which differs from the empty
    set of a member known to assert none.
    """
    if not facts.constraints_known():
        return None
    return frozenset(facts.read_constraints()) | facts.read_unresolved_constraints()


def member_name(dcid: str, facts: MemberFacts) -> str | None:
    """The graph name of member `dcid` whose fetched arcs are in `facts` (`ArcsMemberFacts`).
    None for a member with no name arc and for a code index row, which includes none."""
    return read_name(facts.arcs, dcid) if isinstance(facts, ArcsMemberFacts) else None


@dataclass(frozen=True, slots=True)
class ArcsMemberFacts:
    """Read a member's fetched graph arcs.

    `dataset` is set for a posted member that is a row of the family the code index elects
    for its identity (`bound_values.shape_member_facts`), so a resubmit reads it from the
    dataset its first answer and a mint read it from."""

    arcs: dict
    dataset: ElectedDataset | None = None

    def read_five_tuple(self) -> FiveTuple:
        return read_five_tuple(self.arcs)

    def constraints_known(self) -> bool:
        """An empty mapping has no facts. A full ``->*`` read lists only the arcs a
        node has, so a non-empty one without ``constraintProperties`` asserts none."""
        return bool(self.arcs)

    def read_constraints(self) -> dict[str, str]:
        return read_constraints(self.arcs)

    def read_declared_constraint_properties(self) -> tuple[str, ...]:
        return read_declared_constraint_properties(self.arcs)

    def read_unresolved_constraints(self) -> frozenset[str]:
        return read_unresolved_constraints(self.arcs)

    def read_declared_roles(self) -> tuple[str, ...]:
        return read_declared_roles(self.arcs)

    def read_dataset(self) -> ElectedDataset | None:
        """None for a recall-sourced member, which belongs to no elected dataset."""
        return self.dataset


def walked_member_facts(five_tuple: MemberFiveTuple, member: Member) -> ArcsMemberFacts:
    """The facts of a `member` the mint's walk confirmed for `five_tuple`. An unresolved
    denominator is a target with no dcid, as `read_five_tuple` reads one."""
    arcs = {
        "populationType": five_tuple.population_type,
        "measuredProperty": five_tuple.measured_property,
        "statType": five_tuple.stat_type,
        "measurementQualifier": five_tuple.measurement_qualifier,
        "measurementDenominator": five_tuple.measurement_denominator,
        **member.constraints,
    }
    nodes: dict[str, dict] = {
        prop: {"nodes": [{"dcid": value}]} for prop, value in arcs.items() if value is not None
    }
    if five_tuple.denominator_unresolved:
        nodes["measurementDenominator"] = {"nodes": [{}]}
    for prop, values in (
        ("constraintProperties", member.constraints),
        ("observationProperties", member.declared_roles),
    ):
        nodes[prop] = {"nodes": [{"dcid": value} for value in values]}
    return ArcsMemberFacts(arcs=nodes)


@dataclass(frozen=True, slots=True)
class IndexMemberFacts:
    """Read a code index row. Rows have no unresolved-arc state.

    `dataset` is the provenance of the dataset elected for the family the row was read
    into (`dfo_data_tools.indexes.code_index.views.members.DatasetFamily.provenance`), or None for a row read outside
    an election."""

    row: StatVarRow
    dataset: str | None = None

    def read_five_tuple(self) -> FiveTuple:
        return FiveTuple(
            population_type=self.row.population_type or "",
            measured_property=self.row.measured_property,
            stat_type=self.row.stat_type or "",
            measurement_qualifier=self.row.measurement_qualifier,
            measurement_denominator=self.row.measurement_denominator,
            # Index rows come from resolved graph reads. shape_member_facts
            # excludes unresolved-denominator shapes before index sourcing.
            denominator_unresolved=False,
        )

    def constraints_known(self) -> bool:
        return True

    def read_constraints(self) -> dict[str, str]:
        return dict(self.row.constraint_properties)

    def read_declared_constraint_properties(self) -> tuple[str, ...]:
        return tuple(self.row.constraint_properties)

    def read_unresolved_constraints(self) -> frozenset[str]:
        return frozenset()

    def read_declared_roles(self) -> tuple[str, ...]:
        return self.row.observation_properties or ("observationAbout",)

    def read_dataset(self) -> ElectedDataset | None:
        """The elected dataset as a mint of the member includes it
        (`dfo_apis.datasets.identities.adapter.resolve_definition_members`), each dataset's member
        provenances read from the bound code index (`dfo_data_tools.indexes.code_index.model.shared.get_index`)."""
        if self.dataset is None:
            return None
        index = get_index()
        elections = _elections(index)
        key = (self.dataset, self.row.datasets)
        if (elected := elections.get(key)) is None:
            elected = elections[key] = ElectedDataset.of(
                self.dataset, recorded=self.row.datasets, provenances_of=index.provenances_of
            )
        return elected
