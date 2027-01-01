from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest
import rfc8785

from dfo_apis.search.families.values.measure_election import (
    StatedMembers,
    identity_query,
    walk_key,
)
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    stated_members,
)
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.indexes.statvar_members.member_groups import Member, MemberGroup
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.code_index.aid_identity import education_aid_identity

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FIVE_TUPLE = FiveTuple(population_type="Person", measured_property="count")
_QUERY = FamilyQuery(_FIVE_TUPLE, slots={"gender": ("unbound",)}, source=None)


def _group(family: tuple[str, ...], *, truncated: bool = False) -> MemberGroup:
    return MemberGroup(
        five_tuple=_FIVE_TUPLE,
        members=(Member(stat_var=family[0], constraints={}, declared_roles=("observationAbout",)),),
        family=family,
        candidates_considered=len(family),
        candidate_cap=4_000,
        truncated=truncated,
        proven_complete=True,
        root_confirmed=True,
    )


def _expected_digest(dcids: list[str]) -> str:
    return hashlib.sha256(rfc8785.dumps(sorted(dcids))).hexdigest()


def test_a_complete_walk_states_its_served_members_and_hashes_its_sorted_family():
    walked = WalkedMembers.of(_QUERY, _group(("Count_Person", "Count_Person_Female")))

    assert walked.key == walk_key(_QUERY)
    assert walked.stated == StatedMembers(
        served_count=1,
        family=MemberFamily(
            digest=_expected_digest(["Count_Person", "Count_Person_Female"]), count=2
        ),
    )


def test_the_digest_is_independent_of_confirmation_order():
    forward = WalkedMembers.of(_QUERY, _group(("Count_Person", "Count_Person_Female")))
    backward = WalkedMembers.of(_QUERY, _group(("Count_Person_Female", "Count_Person")))

    assert forward.stated.family == backward.stated.family


@pytest.mark.parametrize("truncated", [True, False])
def test_a_walk_that_left_candidates_unread_states_no_digest(truncated: bool):
    """A truncated page proven complete still serves its members, so the count stands; the unread
    family is not digested.
    """
    group = _group(("Count_Person",), truncated=truncated)

    walked = WalkedMembers.of(_QUERY, group)

    assert group.stated_family == (None if truncated else frozenset({"Count_Person"}))
    assert walked.stated == StatedMembers(
        served_count=1,
        family=None
        if truncated
        else MemberFamily(digest=_expected_digest(["Count_Person"]), count=1),
    )


def test_a_walk_asked_an_open_role_its_members_do_not_serve_states_the_answers_members():
    """A walk that elected under an open role resolved another identity's members and states nothing
    for this one.
    """
    document = education_aid_identity()
    document["shape"]["population_type"] = "EconomicActivity"
    _, identity = mint_identity(document)
    asked = replace(identity_query(identity), open_role_keys=frozenset({"origin"}))
    dropped = _group(("Amount_EconomicActivity",))
    served = replace(dropped, elected_open_role_keys=frozenset({"origin"}))

    assert stated_members(identity, WalkedMembers.of(asked, dropped)) == StatedMembers(
        served_count=1,
        family=MemberFamily(digest=_expected_digest(["Amount_EconomicActivity"]), count=1),
    )
    assert WalkedMembers.of(asked, served).key == walk_key(asked)
    assert stated_members(identity, WalkedMembers.of(asked, served)) is None
