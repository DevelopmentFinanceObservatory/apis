"""Search and the Datasets mint state one family by one digest and one served count.

The mint's `trace.family_member_digest` hashes the family its member resolution admits,
before antichain reduction, `trace.family_member_count` counts it, and
`trace.resolved_stat_vars` lists the members it serves after it. Search states the same
three facts (`walked_members.stated_members`) as `resolved.shape.member_digest`,
`resolved.shape.member_count` and `resolved.stat_vars.served_count`: from the same index rows
for a family the code index decides, and from the same `MemberGroup` for a walked one
(`MemberGroup.stated_family`). Both digests come from `dfo_data_tools.indexes.statvar_members.digest.member_digest`.
"""

from __future__ import annotations

import pytest

import dfo_apis.search.families.values.bound_values as bound_values_module
from dfo_apis.datasets.identities.adapter import (
    resolve_definition_members,
    to_materialisation_request,
)
from dfo_apis.search.families.values import measure_election, measure_families, walked_members
from dfo_apis.search.families.values.measure_election import (
    StatedMembers,
)
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    stated_members,
)
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery, MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.digest import member_digest
from dfo_data_tools.indexes.statvar_members.member_groups import MemberGroup
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.datasets.identities.test_resolve_definition_members_index import (
    _empty_code_index,
    _gender_family_identity,
    _person_family_graph,
    _person_family_index,
)

# The dataset the fixture index records the two members under, which the mint serves from.


_PERSON_FAMILY = {"Person", "Person_Male", "Person_Female"}


def test_a_family_with_a_dominated_member_has_one_digest_and_a_reduced_served_set(monkeypatch):
    """The root `Person` dominates the two gendered members. The code index decides the
    identity, and Search and the mint both state the family of three and serve the root
    alone."""
    index = _person_family_index()
    monkeypatch.setattr(bound_values_module, "get_index", lambda: index)
    monkeypatch.setattr(measure_election, "get_index", lambda: index)
    monkeypatch.setattr(measure_families, "get_index", lambda: index)
    monkeypatch.setattr(walked_members, "get_index", lambda: index)
    identity = _gender_family_identity()

    stated = stated_members(BaseIdentity.model_validate(identity), None)
    resolved = resolve_definition_members(
        MemberQuery(identity),
        spec_id="spec_person",
        graph=FakeMintGraphReader(arcs={}),
        enumerator=MemberEnumerator(),
        code_index=index,
        bounds=mint_bounds(),
    )
    (served,) = resolved.shapes
    request = to_materialisation_request(MemberQuery(identity), shape=served, code_index=index)

    assert served.stat_var == "dcid:Person"
    assert request.family is not None
    assert (request.family.digest, request.family.count) == (member_digest(_PERSON_FAMILY), 3)
    assert stated == StatedMembers(served_count=1, family=request.family)


class _RecordingEnumerator(MemberEnumerator):
    """An enumerator that keeps every group it returns."""

    def __init__(self) -> None:
        super().__init__()
        self.groups: list[MemberGroup] = []

    def enumerate(self, **kwargs) -> MemberGroup:  # type: ignore[override]
        group = super().enumerate(**kwargs)
        self.groups.append(group)
        return group


def test_a_graph_walk_that_reads_every_candidate_states_the_same_family():
    """Search states what the mint states of one walk's group: its antichain-minimal members
    served and its whole family digested."""
    identity = _gender_family_identity()
    graph = _person_family_graph()
    enumerator = _RecordingEnumerator()

    resolved = resolve_definition_members(
        MemberQuery(identity),
        spec_id="spec_person",
        graph=graph,
        enumerator=enumerator,
        code_index=_empty_code_index(),
        bounds=mint_bounds(),
    )

    (served,) = resolved.shapes
    (group,) = enumerator.groups
    walked = WalkedMembers.of(FamilyQuery(group.five_tuple, slots={}, source=None), group)
    assert served.stat_var == "dcid:Person"
    assert served.family is not None
    assert served.family.digest == member_digest(_PERSON_FAMILY)
    assert served.family.count == 3
    assert walked.stated == StatedMembers(served_count=len(resolved.shapes), family=served.family)


@pytest.mark.parametrize("stat_var", ["Person", "Person_Male"])
def test_a_pinned_identity_admits_its_one_stat_var(stat_var: str):
    identity = {
        "identity_version": "spec1",
        "shape": {"kind": "stat_var", "id": stat_var},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    graph = _person_family_graph()
    (shape,) = resolve_definition_members(
        MemberQuery(identity),
        spec_id="spec_pinned",
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=_empty_code_index(),
        bounds=mint_bounds(),
    ).shapes

    request = to_materialisation_request(
        MemberQuery(identity), shape=shape, code_index=_empty_code_index()
    )

    assert request.family is not None
    assert request.family.digest == member_digest([stat_var])
    assert request.family.count == 1
