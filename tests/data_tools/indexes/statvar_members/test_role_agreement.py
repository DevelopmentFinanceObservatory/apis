"""`dfo_apis.datasets.identities.adapter` builds shapes from the members' roles without re-reading,
so this check is the only place a role-drifted group is refused.
"""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.statvar_members.enumerate import (
    enumerate_members,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    MemberRoleDisagreement,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.statvar_members.conftest import FakeMemberArcReader

_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="count", stat_type="measuredValue"
)
_UNBOUND = ("unbound",)


def _member_arcs(*, gender: str, roles: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "observationProperties": roles,
        "gender": (gender,),
    }


def test_a_single_surviving_member_trivially_agrees_with_itself():
    reader = FakeMemberArcReader(
        arcs={"Count_Person_Male": _member_arcs(gender="Male", roles=("recipient",))}
    )

    group = enumerate_members(
        five_tuple=_FIVE_TUPLE, slots={"gender": ("value", "Male")}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person_Male"]


def test_members_agreeing_on_declared_roles_return_the_group_unrefused():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person_Male": _member_arcs(gender="Male", roles=("recipient",)),
            "Count_Person_Female": _member_arcs(gender="Female", roles=("recipient",)),
        }
    )

    group = enumerate_members(five_tuple=_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader)

    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert {member.declared_roles for member in group.members} == {("recipient",)}


def test_members_disagreeing_on_declared_roles_refuse_the_whole_group():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person_Male": _member_arcs(gender="Male", roles=("recipient",)),
            "Count_Person_Female": _member_arcs(gender="Female", roles=("provider",)),
        }
    )

    with pytest.raises(MemberRoleDisagreement) as exc_info:
        enumerate_members(five_tuple=_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader)

    assert exc_info.value.roles_by_stat_var == {
        "Count_Person_Male": ("recipient",),
        "Count_Person_Female": ("provider",),
    }
