"""Pins recovery of dropped `observationProperties` during antichain reverification."""

from __future__ import annotations

import pytest

from dfo_data_tools.indexes.statvar_members.enumerate import (
    _REPROBE_BUDGET,
    enumerate_members,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    MemberRoleDisagreement,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.statvar_members.conftest import FlakyMemberArcReader

_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="count", stat_type="measuredValue"
)
_UNBOUND = ("unbound",)
_SLOTS = {"gender": _UNBOUND, "age": _UNBOUND}

_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    "Count_Person_Gendered": {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "observationProperties": ("unit",),
        "gender": ("Male",),
    },
    "Count_Person_Aged": {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("age",),
        "observationProperties": ("unit",),
        "age": ("Years0",),
    },
}
"""The incomparable `{gender}` and `{age}` members both declare the `unit` role."""


def _reader(**kwargs) -> FlakyMemberArcReader:
    return FlakyMemberArcReader(arcs=_ARCS, **kwargs)


def test_dropped_role_on_the_reverify_reread_is_recovered_not_refused():
    """The second batch drops `Gendered`'s role arc.
    Re-probing restores `unit` and avoids a false role disagreement."""
    reader = _reader(drop_second_batch={"Count_Person_Gendered": "observationProperties"})

    group = enumerate_members(five_tuple=_FIVE_TUPLE, slots=_SLOTS, graph=reader)

    assert {member.stat_var: member.declared_roles for member in group.members} == {
        "Count_Person_Gendered": ("unit",),
        "Count_Person_Aged": ("unit",),
    }
    assert group.inconsistent_candidates == ()


_DISAGREEING_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    "Count_Person_Gendered": {
        **_ARCS["Count_Person_Gendered"],
        "observationProperties": ("unit",),
    },
    "Count_Person_Aged": {
        **_ARCS["Count_Person_Aged"],
        "observationProperties": ("consecutiveValue",),
    },
}
"""These members genuinely declare different roles, `unit` and `consecutiveValue`."""


def test_genuine_role_disagreement_still_raises():
    """A genuine role mismatch between surviving members still raises
    `MemberRoleDisagreement`."""
    reader = FlakyMemberArcReader(arcs=_DISAGREEING_ARCS)

    with pytest.raises(MemberRoleDisagreement):
        enumerate_members(five_tuple=_FIVE_TUPLE, slots=_SLOTS, graph=reader)


_ROLE_BUDGET_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    f"Count_Person_Bucket{i:02d}": {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("bucket",),
        "observationProperties": ("unit",),
        "bucket": (f"Bucket{i:02d}",),
    }
    for i in range(_REPROBE_BUDGET + 8)
}
"""Eight more distinct bucket members than `_REPROBE_BUDGET`, all surviving reduction and
declaring `unit`."""


def test_role_reverification_respects_the_shared_reprobe_budget():
    """Of eight more candidates than the re-probe budget, `_REPROBE_BUDGET` fit it.
    Their second batch drops `observationProperties`, so single-dcid probes restore `unit`.
    The other 8 are inconsistent, resting on their batch reads, so a later walk can settle
    them."""
    reader = FlakyMemberArcReader(
        arcs=_ROLE_BUDGET_ARCS,
        drop_second_batch=dict.fromkeys(_ROLE_BUDGET_ARCS, "observationProperties"),
    )

    group = enumerate_members(
        five_tuple=_FIVE_TUPLE,
        slots={"bucket": _UNBOUND},
        graph=reader,
        member_cap=_REPROBE_BUDGET + 8,
    )

    assert len(group.members) == _REPROBE_BUDGET
    assert all(member.declared_roles == ("unit",) for member in group.members)
    assert len(group.inconsistent_candidates) == 8
    assert group.undismissed_rereadable
    # One initial batch call, one batched re-verify round covering every winner, and one
    # individual fallback call per budgeted winner: every budgeted winner's role-signature
    # check disagrees with the batched re-read, unlike the constraint-only budget test where
    # a recovered (grown) constraint set never counts as a shrink.
    assert reader.calls["node_arcs_many"] == 1 + 1 + _REPROBE_BUDGET


def _root_twin_arcs(roles: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        **_ROLE_BUDGET_ARCS["Count_Person_Bucket00"],
        "constraintProperties": (),
        "observationProperties": roles,
    }


_ROOT_TWIN_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    **{
        f"Count_Person_Root{i:03d}": _root_twin_arcs(("recipient",))
        for i in range(_REPROBE_BUDGET + 7)
    },
    "Count_Person_RootZ": _root_twin_arcs(("target",)),
}
"""Eight more same-keyset roots than `_REPROBE_BUDGET`, each placing the destination. The last
in antichain order declares a different role, so a stable read refuses the group with
`MemberRoleDisagreement`."""


def test_a_root_twin_left_unverified_by_the_budget_is_read_alone():
    """The re-verify batch drops every root's `typeOf`, so each needs a single-dcid fallback.
    The budget covers `_REPROBE_BUDGET`, and `Count_Person_RootZ` is among the 8 left
    unverified. The confirmed roots agree, and the root-twin read finds the one that does
    not."""
    reader = FlakyMemberArcReader(
        arcs=_ROOT_TWIN_ARCS, drop_second_batch=dict.fromkeys(_ROOT_TWIN_ARCS, "typeOf")
    )

    with pytest.raises(MemberRoleDisagreement) as exc_info:
        enumerate_members(
            five_tuple=_FIVE_TUPLE,
            slots={},
            graph=reader,
            member_cap=len(_ROOT_TWIN_ARCS),
            role_keys=("destination",),
        )

    assert len(exc_info.value.roles_by_stat_var) == len(_ROOT_TWIN_ARCS)
    assert exc_info.value.roles_by_stat_var["Count_Person_RootZ"] == ("target",)


def test_a_stable_read_of_the_same_roots_refuses_the_role_disagreement():
    reader = FlakyMemberArcReader(arcs=_ROOT_TWIN_ARCS)

    with pytest.raises(MemberRoleDisagreement):
        enumerate_members(
            five_tuple=_FIVE_TUPLE,
            slots={},
            graph=reader,
            member_cap=len(_ROOT_TWIN_ARCS),
            role_keys=("destination",),
        )
