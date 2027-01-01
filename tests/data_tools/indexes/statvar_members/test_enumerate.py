from __future__ import annotations

import inspect

import pytest

from dfo_data_tools.indexes.statvar_members.enumerate import (
    REPROBE_BUDGET,
    Confirmer,
    enumerate_members,
    group_of_arcs,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    CANDIDATE_CAP,
    EXTRA_CANDIDATE_PROBE_BUDGET,
    Member,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import MemberQueryUnanchored, SlotBinding
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from tests.data_tools.indexes.statvar_members.conftest import (
    KENYA_LIFE_EXPECTANCY_ARCS,
    FakeMemberArcReader,
    FakeSubjectPage,
    FlakyMemberArcReader,
    kenya_reader,
    male_female_only_reader,
)

_KENYA_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)
_COUNT_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="count", stat_type="measuredValue"
)
_UNBOUND = ("unbound",)


def test_unbound_gender_reduces_to_the_unconstrained_kenya_member():
    reader = kenya_reader()

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.members == (
        Member(
            stat_var="LifeExpectancy_Person", constraints={}, declared_roles=("observationAbout",)
        ),
    )
    assert group.truncated is False
    assert group.five_tuple == _KENYA_FIVE_TUPLE


def _incomparable_member_case(case: str):
    if case == "unbound":
        return (
            male_female_only_reader(),
            _COUNT_FIVE_TUPLE,
            {"gender": _UNBOUND},
            None,
        )
    if case == "set-bound":
        return (
            kenya_reader(),
            _KENYA_FIVE_TUPLE,
            {"gender": ("set", ("Male", "Female"))},
            None,
        )

    arcs = {
        f"Count_Person_Bucket{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": (f"Value{i}",),
        }
        for i in range(30)
    }
    return (
        FakeMemberArcReader(arcs=arcs),
        _COUNT_FIVE_TUPLE,
        {"bucket": ("set", ("Value0", "Value1"))},
        25,
    )


@pytest.mark.parametrize(
    ("case", "expected_stat_vars"),
    [
        pytest.param(
            "unbound",
            {"Count_Person_Male", "Count_Person_Female"},
            id="unbound-incomparable",
        ),
        pytest.param(
            "set-bound",
            {"LifeExpectancy_Person_Male", "LifeExpectancy_Person_Female"},
            id="set-bound",
        ),
        pytest.param(
            "set-bound-under-cap",
            {"Count_Person_Bucket0", "Count_Person_Bucket1"},
            id="set-bound-under-cap",
        ),
    ],
)
def test_incomparable_members_are_retained(case: str, expected_stat_vars: set[str]):
    reader, five_tuple, slots, member_cap = _incomparable_member_case(case)

    group = enumerate_members(
        five_tuple=five_tuple,
        slots=slots,
        graph=reader,
        **({"member_cap": member_cap} if member_cap is not None else {}),
    )

    assert {member.stat_var for member in group.members} == expected_stat_vars


def test_value_bound_slot_selects_one_member():
    reader = kenya_reader()

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE, slots={"gender": ("value", "Male")}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["LifeExpectancy_Person_Male"]


def test_value_bound_slot_matching_nothing_returns_an_empty_group():
    reader = kenya_reader()

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE,
        slots={"gender": ("value", "Nonbinary")},
        graph=reader,
    )

    assert group.members == ()
    assert group.truncated is False


def test_a_multi_valued_constraint_matching_the_ask_raises():
    # The bound value matches one of two gender values and no root dominates the candidate.
    reader = FakeMemberArcReader(
        arcs={
            "LifeExpectancy_Person_Male": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("lifeExpectancy",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Male", "Female"),
            },
        }
    )

    with pytest.raises(MultiValuedConstraint) as excinfo:
        enumerate_members(
            five_tuple=_KENYA_FIVE_TUPLE,
            slots={"gender": ("value", "Male")},
            graph=reader,
        )

    assert excinfo.value.stat_var == "LifeExpectancy_Person_Male"
    assert excinfo.value.property == "gender"
    assert excinfo.value.values == ("Male", "Female")


def test_a_multi_valued_constraint_not_matching_the_ask_is_excluded_not_raised():
    # The binding matches neither value, so the slot check excludes it before the multi-value guard.
    reader = FakeMemberArcReader(
        arcs={
            "LifeExpectancy_Person_Male": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("lifeExpectancy",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Female", "Male"),
            },
        }
    )

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE,
        slots={"gender": ("value", "Nonbinary")},
        graph=reader,
    )

    assert group.members == ()


def _count_arcs(**constraints: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": tuple(constraints),
        "observationProperties": (),
        **constraints,
    }


_CONFLICTED = "Count_Person_Female_RaceConflict"
_COUNT_FAMILY = {
    "Count_Person": _count_arcs(),
    "Count_Person_Female": _count_arcs(gender=("Female",)),
    _CONFLICTED: _count_arcs(gender=("Female",), race=("RaceA", "RaceB")),
}


def _walk(walk: str, arcs: dict, slots: dict[str, SlotBinding]):
    if walk == "arcs":
        return group_of_arcs(_COUNT_FIVE_TUPLE, arcs, slots=slots)
    reader = (
        FlakyMemberArcReader(arcs=arcs, drop_first_batch={_CONFLICTED: "race"})
        if walk == "graph-dropping-the-conflict"
        else FakeMemberArcReader(arcs=arcs)
    )
    return enumerate_members(five_tuple=_COUNT_FIVE_TUPLE, slots=slots, graph=reader)


@pytest.mark.parametrize("walk", ["graph", "arcs", "graph-dropping-the-conflict"])
@pytest.mark.parametrize(
    ("gender", "root"), [(_UNBOUND, "Count_Person"), (("value", "Female"), "Count_Person_Female")]
)
def test_a_multi_valued_member_a_confirmed_root_dominates_is_set_aside(walk, gender, root):
    slots: dict[str, SlotBinding] = {"gender": gender, "race": _UNBOUND}

    group = _walk(walk, _COUNT_FAMILY, slots)

    assert [member.stat_var for member in group.members] == [root]
    assert group.root_confirmed is True
    assert group.multi_valued_candidates == (_CONFLICTED,)
    assert _CONFLICTED not in group.family


_GENDER_CONFLICTED = "Count_Person_Female_GenderConflict"


@pytest.mark.parametrize("walk", ["graph", "arcs"])
@pytest.mark.parametrize(
    ("arcs", "slots", "conflict"),
    [
        # The ask is the conflicted member's identity, so it would be the root.
        (
            _COUNT_FAMILY,
            {"gender": ("value", "Female"), "race": ("value", "RaceA")},
            (_CONFLICTED, "race"),
        ),
        # Every member conflicts, so no confirmed root dominates any of them.
        (
            {
                _CONFLICTED: _COUNT_FAMILY[_CONFLICTED],
                "Count_Person_Male_RaceConflict": _count_arcs(
                    gender=("Male",), race=("RaceA", "RaceB")
                ),
            },
            {"gender": _UNBOUND, "race": _UNBOUND},
            (_CONFLICTED, "race"),
        ),
        # The conflicted member has the root's keys, so it may be a twin of the root.
        (
            {
                "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
                _GENDER_CONFLICTED: _count_arcs(gender=("Female", "Male")),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        (
            {
                "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
                _GENDER_CONFLICTED: _count_arcs(gender=("Male", "Female")),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        # Leaving out the only root would answer from the deeper race split.
        (
            {
                _GENDER_CONFLICTED: _count_arcs(gender=("Female", "Male")),
                "Count_Person_Female_RaceA": _count_arcs(gender=("Female",), race=("RaceA",)),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        # A `set`-bound slot lets no root prove the family.
        (
            {
                "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
                "Count_Person_Male": _count_arcs(gender=("Male",)),
                _CONFLICTED: _COUNT_FAMILY[_CONFLICTED],
            },
            {"gender": ("set", ("Female", "Male")), "race": _UNBOUND},
            (_CONFLICTED, "race"),
        ),
    ],
    ids=[
        "own-identity",
        "every-member-conflicts",
        "twin-of-a-confirmed-root",
        "twin-with-the-bound-value-second",
        "conflicted-root-above-deeper-members",
        "deeper-member-under-a-set-bound-slot",
    ],
)
def test_a_multi_valued_member_no_confirmed_root_dominates_still_raises(
    walk, arcs, slots, conflict
):
    with pytest.raises(MultiValuedConstraint) as excinfo:
        _walk(walk, arcs, slots)

    assert (excinfo.value.stat_var, excinfo.value.property) == conflict


@pytest.mark.parametrize("walk", ["graph", "arcs"])
def test_a_multi_valued_member_outside_the_elected_role_class_is_not_listed(walk):
    flow = "Count_Person_Female_RaceConflict_ToDestination"
    arcs = {
        **_COUNT_FAMILY,
        flow: {
            **_count_arcs(gender=("Female",), race=("RaceA", "RaceB")),
            "observationProperties": ("destination",),
        },
    }

    group = _walk(walk, arcs, {"gender": ("value", "Female"), "race": _UNBOUND})

    assert [member.stat_var for member in group.members] == ["Count_Person_Female"]
    assert group.multi_valued_candidates == (_CONFLICTED,)


class _RecordingReader(FlakyMemberArcReader):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.reads: list[tuple[str, ...]] = []

    def node_arcs_many(self, dcids, **kwargs):
        self.reads.append(tuple(dcids))
        return super().node_arcs_many(dcids, **kwargs)


_DESTINATION_ROOT = "Count_Person_Female_ToDestination"
_ORIGIN_CONFLICT = "Count_Person_GenderConflict_FromOrigin"


@pytest.mark.parametrize(
    ("walk", "read_alone"),
    [("graph", False), ("graph-dropping-the-roles", True), ("arcs", False)],
)
def test_a_root_keyed_conflict_outside_the_elected_role_class_leaves_the_root(walk, read_alone):
    """The origin-only candidate's roles place no destination, so the election would not read it,
    but a batch read that drops its roles shows nothing.
    """
    arcs = {
        _DESTINATION_ROOT: {
            **_count_arcs(gender=("Female",)),
            "observationProperties": ("destination",),
        },
        _ORIGIN_CONFLICT: {
            **_count_arcs(gender=("Female", "Male")),
            "observationProperties": ("origin",),
        },
    }
    slots: dict[str, SlotBinding] = {"gender": ("value", "Female")}
    reader = _RecordingReader(
        arcs=arcs,
        drop_first_batch=(
            {_ORIGIN_CONFLICT: "observationProperties"}
            if walk == "graph-dropping-the-roles"
            else None
        ),
    )

    if walk == "arcs":
        group = group_of_arcs(_COUNT_FIVE_TUPLE, arcs, slots=slots, role_keys=("destination",))
    else:
        group = enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE, slots=slots, graph=reader, role_keys=("destination",)
        )

    assert [member.stat_var for member in group.members] == [_DESTINATION_ROOT]
    assert group.family == (_DESTINATION_ROOT,)
    assert group.multi_valued_candidates == ()
    assert ((_ORIGIN_CONFLICT,) in reader.reads) is read_alone


class _VanishingReader(FlakyMemberArcReader):
    def __init__(self, *, vanish: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self._vanish = vanish

    def node_arcs_many(self, dcids, **kwargs):
        if list(dcids) == [self._vanish]:
            return {self._vanish: None}
        return super().node_arcs_many(dcids, **kwargs)


@pytest.mark.parametrize(
    ("roles", "drop_roles", "budget", "outcome"),
    [
        (("destination",), False, 0, "refused"),
        (("origin",), True, 0, "undismissed"),
        (("origin",), True, 1, "undismissed"),
    ],
    ids=["roles-place-the-destination", "roles-past-the-budget", "no-node-read-alone"],
)
def test_a_root_keyed_conflict_the_election_may_read_still_blocks(
    monkeypatch: pytest.MonkeyPatch,
    roles: tuple[str, ...],
    drop_roles: bool,
    budget: int,
    outcome: str,
):
    """A conflict whose roles place the destination may be a twin of the root."""
    monkeypatch.setattr(
        "dfo_data_tools.indexes.statvar_members.enumerate.ROLE_PROBE_BUDGET", budget
    )
    arcs = {
        _DESTINATION_ROOT: {
            **_count_arcs(gender=("Female",)),
            "observationProperties": ("destination",),
        },
        _ORIGIN_CONFLICT: {
            **_count_arcs(gender=("Female", "Male")),
            "observationProperties": roles,
        },
    }
    reader = _VanishingReader(
        vanish=_ORIGIN_CONFLICT if outcome == "undismissed" else "",
        arcs=arcs,
        drop_always={_ORIGIN_CONFLICT: "observationProperties"} if drop_roles else None,
    )

    def walk():
        return enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Female")},
            graph=reader,
            role_keys=("destination",),
        )

    if outcome == "refused":
        with pytest.raises(MultiValuedConstraint) as excinfo:
            walk()
        assert excinfo.value.stat_var == _ORIGIN_CONFLICT
        assert excinfo.value.conflict_role_reads == int(drop_roles)
        return
    group = walk()
    assert [member.stat_var for member in group.members] == [_DESTINATION_ROOT]
    assert group.undismissed_candidates == (_ORIGIN_CONFLICT,)
    assert group.undismissed_rereadable
    assert group.multi_valued_candidates == ()


class _BatchDropsReader(FakeMemberArcReader):
    def __init__(self, *, dropped: str, properties: tuple[str, ...], **kwargs) -> None:
        super().__init__(**kwargs)
        self._dropped = dropped
        self._properties = properties
        self.alone: list[str] = []

    def node_arcs_many(self, dcids, **kwargs):
        read = super().node_arcs_many(dcids, **kwargs)
        if len(dcids) == 1:
            self.alone.append(dcids[0])
        arcs = read.get(self._dropped)
        if len(dcids) > 1 and arcs is not None:
            read[self._dropped] = {**arcs, **dict.fromkeys(self._properties, ())}
        return read


@pytest.mark.parametrize(
    ("type_of", "qualifier", "outcome"),
    [
        (("StatisticalVariable",), (), MultiValuedConstraint),
        (("Topic",), (), None),
        ((), (), NotAStatisticalVariable),
        (("StatisticalVariable",), ("Annual",), None),
    ],
    ids=[
        "a-stat-var-refuses",
        "no-stat-var-drops-out",
        "no-type-refuses-as-no-stat-var",
        "no-member-drops-out",
    ],
)
def test_a_root_keyed_conflict_read_alone_is_confirmed_with_its_type_trusted(
    type_of: tuple[str, ...], qualifier: tuple[str, ...], outcome: type[Exception] | None
):
    arcs = {
        _DESTINATION_ROOT: {
            **_count_arcs(gender=("Female",)),
            "observationProperties": ("destination",),
        },
        _ORIGIN_CONFLICT: {
            **_count_arcs(gender=("Female", "Male")),
            "typeOf": type_of,
            "measurementQualifier": qualifier,
            "observationProperties": ("destination",),
        },
    }

    def walk():
        return enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Female")},
            graph=_BatchDropsReader(
                dropped=_ORIGIN_CONFLICT,
                properties=("typeOf", "observationProperties", "measurementQualifier"),
                arcs=arcs,
            ),
            role_keys=("destination",),
        )

    if outcome is not None:
        with pytest.raises(outcome) as excinfo:
            walk()
        assert excinfo.value.stat_var == _ORIGIN_CONFLICT
        return
    group = walk()
    assert [member.stat_var for member in group.members] == [_DESTINATION_ROOT]
    assert group.undismissed_candidates == ()
    assert group.multi_valued_candidates == ()
    assert group.conflict_role_reads == 1


_FEMALE_RACE = "Count_Person_Female_RaceA_ToDestination"


@pytest.mark.parametrize(
    ("root", "qualifier", "budget", "outcome"),
    [
        (_DESTINATION_ROOT, (), None, "refused"),
        (_DESTINATION_ROOT, ("Annual",), None, "dropped"),
        (_DESTINATION_ROOT, ("Annual",), 0, "undismissed"),
        (_FEMALE_RACE, (), None, "refused"),
        (_FEMALE_RACE, ("Annual",), None, "dropped"),
        (_FEMALE_RACE, ("Annual",), 0, "undismissed"),
    ],
    ids=[
        "root-conflict-refuses",
        "root-no-member-drops-out",
        "root-past-the-budget",
        "rootless-conflict-refuses",
        "rootless-no-member-drops-out",
        "rootless-past-the-budget",
    ],
)
def test_a_conflict_refuses_only_on_a_trusted_read(
    monkeypatch: pytest.MonkeyPatch,
    root: str,
    qualifier: tuple[str, ...],
    budget: int | None,
    outcome: str,
):
    if budget is not None:
        monkeypatch.setattr(
            "dfo_data_tools.indexes.statvar_members.enumerate.CONFLICT_PROBE_BUDGET", budget
        )
    arcs = {
        _DESTINATION_ROOT: {
            **_count_arcs(gender=("Female",)),
            "observationProperties": ("destination",),
        },
        _FEMALE_RACE: {
            **_count_arcs(gender=("Female",), race=("RaceA",)),
            "observationProperties": ("destination",),
        },
        _ORIGIN_CONFLICT: {
            **_count_arcs(gender=("Female", "Male")),
            "measurementQualifier": qualifier,
            "observationProperties": ("destination",),
        },
    }
    reader = _BatchDropsReader(
        dropped=_ORIGIN_CONFLICT,
        properties=("measurementQualifier",),
        arcs={dcid: arcs[dcid] for dcid in (root, _ORIGIN_CONFLICT)},
    )

    def walk():
        return enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Female"), "race": _UNBOUND},
            graph=reader,
            role_keys=("destination",),
        )

    if outcome == "refused":
        with pytest.raises(MultiValuedConstraint) as excinfo:
            walk()
        assert excinfo.value.stat_var == _ORIGIN_CONFLICT
        assert reader.alone.count(_ORIGIN_CONFLICT) == 1
        return
    group = walk()
    assert [member.stat_var for member in group.members] == [root]
    assert group.root_confirmed is (root == _DESTINATION_ROOT)
    assert group.multi_valued_candidates == ()
    if outcome == "dropped":
        assert group.undismissed_candidates == ()
        assert reader.alone.count(_ORIGIN_CONFLICT) == 1
        return
    assert group.undismissed_candidates == (_ORIGIN_CONFLICT,)
    assert group.undismissed_rereadable
    assert _ORIGIN_CONFLICT not in reader.alone


def test_a_conflict_past_the_role_budget_leaves_later_ones_to_their_held_reads(
    monkeypatch: pytest.MonkeyPatch,
):
    """The role budget is spent before the first root-keyed conflict, and the walk goes on past it."""
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.ROLE_PROBE_BUDGET", 0)
    unread, later, held = (
        "Count_Person_GenderConflict_A",
        "Count_Person_GenderConflict_B",
        "Count_Person_GenderConflict_C",
    )
    arcs = {
        "Count_Person_Female": _count_arcs(gender=("Female",)),
        unread: _count_arcs(gender=("Female", "Male")),
        later: _count_arcs(gender=("Female", "Male")),
        held: _count_arcs(gender=("Female", "Male")),
    }

    class _HeldReader(FakeMemberArcReader):
        def arcs_complete(self, dcid: str) -> bool:
            return dcid == held

    with pytest.raises(MultiValuedConstraint) as excinfo:
        enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Female")},
            graph=_HeldReader(arcs=arcs),
        )

    assert (excinfo.value.stat_var, excinfo.value.conflict_role_reads) == (held, 2)


def test_a_firm_read_of_a_conflict_replaces_one_resting_on_an_unresolved_value():
    confirmer = Confirmer(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": ("value", "Female"), "race": _UNBOUND}
    )

    confirmer.confirm(_CONFLICTED, _count_arcs(gender=("Female",), race=("RaceA", UNRESOLVED_NODE)))
    confirmer.confirm(_CONFLICTED, _count_arcs(gender=("Female",), race=("RaceA", "RaceB")))

    assert not confirmer.conflicts[_CONFLICTED].error.rests_on_unresolved_value


def test_a_conflict_keeps_the_keys_of_its_fullest_read():
    """A read naming fewer constraint keys would make the candidate look root-keyed, so keys are
    joined.
    """
    confirmer = Confirmer(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": ("value", "Female"), "race": _UNBOUND}
    )
    full = _count_arcs(gender=("Female", "Male"), race=("RaceA",))
    shrunken = {**full, "constraintProperties": ("gender",)}

    confirmer.confirm(_GENDER_CONFLICTED, shrunken)
    confirmer.confirm(_GENDER_CONFLICTED, full)

    assert confirmer.settle(
        (_GENDER_CONFLICTED,), root_confirmed=True, proven_complete=True, role_keys=()
    ).multi_valued == (_GENDER_CONFLICTED,)


def test_a_multi_valued_member_another_constraint_rejects_is_rejected_not_set_aside():
    """A graph walk's reverse filter never reads it, so the arcs walk covers the case."""
    rejected = "Count_Person_Male_RaceConflict"
    arcs = {**_COUNT_FAMILY, rejected: _count_arcs(race=("RaceA", "RaceB"), gender=("Male",))}

    group = _walk("arcs", arcs, {"gender": ("value", "Female"), "race": _UNBOUND})

    assert group.multi_valued_candidates == (_CONFLICTED,)
    assert rejected not in group.family


@pytest.mark.parametrize("walk", ["graph", "arcs"])
@pytest.mark.parametrize("genders", [("Male", "Female"), ("Female", "Male")])
def test_a_bound_property_with_two_values_admits_whatever_their_order(walk, genders):
    conflicted = "Count_Person_GenderConflict_RaceA"
    arcs = {
        "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
        conflicted: _count_arcs(gender=genders, race=("RaceA",)),
    }

    group = _walk(walk, arcs, {"gender": ("value", "Female"), "race": _UNBOUND})

    assert group.multi_valued_candidates == (conflicted,)


def test_five_tuple_with_no_statvars_at_all_returns_an_empty_group_not_an_exception():
    reader = FakeMemberArcReader(arcs={})

    group = enumerate_members(five_tuple=_COUNT_FIVE_TUPLE, slots={}, graph=reader)

    assert group.members == ()
    assert group.candidates_considered == 0
    assert group.truncated is False


def test_measured_property_absent_raises_member_query_unanchored():
    reader = FakeMemberArcReader(arcs={})

    with pytest.raises(MemberQueryUnanchored) as excinfo:
        enumerate_members(five_tuple=FiveTuple(population_type="Person"), slots={}, graph=reader)

    assert excinfo.value.five_tuple == FiveTuple(population_type="Person")


def test_one_member_arm_with_only_measured_property_matches_a_bare_statvar():
    reader = FakeMemberArcReader(
        arcs={
            "Count": {
                "typeOf": ("StatisticalVariable",),
                "populationType": (),
                "measuredProperty": ("count",),
                "statType": (),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            },
        }
    )

    group = enumerate_members(
        five_tuple=FiveTuple(measured_property="count"), slots={}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count"]


@pytest.mark.parametrize(
    ("five_tuple", "arcs", "expected_candidates"),
    [
        pytest.param(
            FiveTuple(measured_property="count", stat_type="measuredValue"),
            {
                "Count_Person": {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": ("Person",),
                    "measuredProperty": ("count",),
                    "statType": ("measuredValue",),
                    "measurementQualifier": (),
                    "measurementDenominator": (),
                    "constraintProperties": (),
                    "observationProperties": (),
                },
            },
            1,
            id="absent_population_type_uses_forward_confirmation",
        ),
        pytest.param(
            FiveTuple(measured_property="amount", measurement_denominator="Count_Person"),
            {
                "Amount_OtherDenom": {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": (),
                    "measuredProperty": ("amount",),
                    "statType": (),
                    "measurementQualifier": (),
                    "measurementDenominator": ("Count_Household",),
                    "constraintProperties": (),
                    "observationProperties": (),
                },
            },
            0,
            id="concrete_denominator_filters_other_dcid_server_side",
        ),
        pytest.param(
            FiveTuple(measured_property="amount", denominator_unresolved=True),
            {
                "Amount_ResolvedDenom": {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": (),
                    "measuredProperty": ("amount",),
                    "statType": (),
                    "measurementQualifier": (),
                    "measurementDenominator": ("Count_Person",),
                    "constraintProperties": (),
                    "observationProperties": (),
                },
            },
            1,
            id="unresolved_denominator_uses_forward_confirmation",
        ),
        pytest.param(
            FiveTuple(measured_property="amount"),
            {
                "Amount_ResolvedDenom": {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": (),
                    "measuredProperty": ("amount",),
                    "statType": (),
                    "measurementQualifier": (),
                    "measurementDenominator": ("Count_Person",),
                    "constraintProperties": (),
                    "observationProperties": (),
                },
            },
            1,
            id="absent_denominator_uses_forward_confirmation",
        ),
        pytest.param(
            FiveTuple(measured_property="amount", measurement_denominator="Count_Person"),
            {
                "Amount_WithDenom": {
                    "typeOf": ("StatisticalVariable",),
                    "populationType": (),
                    "measuredProperty": ("amount",),
                    "statType": (),
                    "measurementQualifier": (),
                    "measurementDenominator": (UNRESOLVED_NODE,),
                    "constraintProperties": (),
                    "observationProperties": (),
                },
            },
            0,
            id="concrete_denominator_filters_marker_server_side",
        ),
    ],
)
def test_optional_five_tuple_fields_preserve_filter_and_confirmation_boundaries(
    five_tuple, arcs, expected_candidates
):
    """Concrete values filter server-side; absent and unresolved ones need forward confirmation."""
    group = enumerate_members(
        five_tuple=five_tuple,
        slots={},
        graph=FakeMemberArcReader(arcs=arcs),
    )

    assert group.candidates_considered == expected_candidates
    assert group.members == ()


def test_truncated_page_still_confirms_a_dominating_member_inside_the_window():
    # Every page reads truncated, though this one already has the dominating member.
    reader = kenya_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.truncated is True
    assert group.members == (
        Member(
            stat_var="LifeExpectancy_Person", constraints={}, declared_roles=("observationAbout",)
        ),
    )
    # No property outside the identity's keys reads other than "aggregate", so the reduction is
    # complete despite the truncation.
    assert group.proven_complete is True
    assert reader.calls["node_arcs_many"] > 0
    # So a caller can state the window it crossed.
    assert group.candidate_cap == CANDIDATE_CAP


class _FewCandidatesTruncatedReader(FakeMemberArcReader):
    """The shape `GraphClient.node_subjects` returns when a continuation token survives at or under
    the page cap.
    """

    def __init__(
        self, *, arcs: dict[str, dict[str, tuple[str, ...]]], page: tuple[str, ...]
    ) -> None:
        super().__init__(arcs=arcs)
        self._page = page

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        self.calls["node_subjects"] += 1
        return FakeSubjectPage(dcids=self._page, truncated=True)


def test_a_truncated_page_holding_fewer_candidates_than_the_cap_reports_what_it_read():
    page = tuple(f"Count_Person_Detail{i:02d}" for i in range(37))
    arcs: dict[str, dict[str, tuple[str, ...]]] = {
        dcid: {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": (),
            "gender": ("Male",),
        }
        for dcid in page
    }
    reader = _FewCandidatesTruncatedReader(arcs=arcs, page=page)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": ("set", ("Male", "Female"))}, graph=reader
    )

    assert group.truncated is True
    assert group.proven_complete is False
    assert group.candidates_considered == 37
    assert group.candidate_cap == CANDIDATE_CAP


def test_a_truncated_unproven_group_is_a_sample_of_the_window_not_the_population():
    """The withheld root would dominate both gendered survivors."""
    arcs = {
        "Count_Person": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
        **_male_female_arcs(),
    }
    reader = _WithheldFromWalkReader(
        arcs=arcs, withheld=frozenset({"Count_Person"}), force_truncated=True
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.truncated is True
    assert group.proven_complete is False
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert group.candidate_cap == CANDIDATE_CAP


def test_truncated_page_with_two_incomparable_members_is_not_proven_complete():
    # Neither member's constraint keys equal the identity's, so a dominating member could sit past
    # the window.
    reader = male_female_only_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.truncated is True
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert group.proven_complete is False


def test_truncated_page_with_a_not_declared_unbound_property_is_not_proven_complete():
    # `gender` reads "not_declared", so an unseen sibling past the window cannot be ruled out.
    reader = kenya_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        readings={"gender": "not_declared"},
    )

    assert group.truncated is True
    # "not_declared" also blocks the reduction among the page's candidates, so all three survive.
    assert {member.stat_var for member in group.members} == {
        "LifeExpectancy_Person",
        "LifeExpectancy_Person_Male",
        "LifeExpectancy_Person_Female",
    }
    assert group.proven_complete is False


def test_truncated_page_with_a_set_bound_slot_is_not_proven_complete():
    # A "set" slot admits several refs, so a confirmed member proves nothing about the refs past a
    # truncated page.
    reader = male_female_only_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": ("set", ("Male", "Female"))},
        graph=reader,
    )

    assert group.truncated is True
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert group.proven_complete is False


def test_truncated_page_with_no_matching_candidate_confirms_an_empty_group():
    reader = kenya_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE, slots={"gender": ("value", "Nonbinary")}, graph=reader
    )

    assert group.truncated is True
    assert group.members == ()
    assert group.proven_complete is False
    assert reader.calls["node_arcs_many"] > 0


def test_a_raw_count_between_1001_and_the_cap_confirms_every_candidate():
    # 1,001 candidates, past a 1,000-candidate count, are confirmed in full.
    arcs = {
        f"Count_Person_Bucket{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        }
        for i in range(1_001)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={}, graph=reader, member_cap=1_001
    )

    assert group.truncated is False
    assert group.candidates_considered == 1_001
    # Equal constraint sets, so none dominates another.
    assert len(group.members) == 1_001


def test_candidate_cap_still_confirms_the_truncated_page_and_can_exceed_member_cap():
    # It is `member_cap`, not truncation, that refuses a fan-out this wide.
    arcs = {
        f"Count_Person_Bucket{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        }
        for i in range(CANDIDATE_CAP + 1)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    with pytest.raises(MemberEnumerationTooLarge) as excinfo:
        enumerate_members(five_tuple=_COUNT_FIVE_TUPLE, slots={}, graph=reader)

    assert excinfo.value.count == CANDIDATE_CAP
    assert reader.calls["node_arcs_many"] > 0


def test_a_value_bound_slot_narrows_a_raw_population_over_the_cap_to_enumerate():
    # Over `CANDIDATE_CAP` in all, but the server-side `bucket` filter leaves one candidate.
    arcs = {
        f"Count_Person_Other{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": ("Other",),
        }
        for i in range(CANDIDATE_CAP)
    }
    arcs["Count_Person_Target"] = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("bucket",),
        "observationProperties": (),
        "bucket": ("Target",),
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"bucket": ("value", "Target")}, graph=reader
    )

    assert group.truncated is False
    assert [member.stat_var for member in group.members] == ["Count_Person_Target"]


def test_truncation_still_applies_after_narrowing_by_a_value_bound_slot():
    # Every candidate matches the filter, so the page still truncates.
    arcs = {
        f"Count_Person_Target{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": ("Target",),
        }
        for i in range(CANDIDATE_CAP + 1)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    with pytest.raises(MemberEnumerationTooLarge) as excinfo:
        enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE, slots={"bucket": ("value", "Target")}, graph=reader
        )

    assert excinfo.value.count == CANDIDATE_CAP
    assert reader.calls["node_arcs_many"] > 0


class _FilterRecordingReader(FakeMemberArcReader):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_filters: dict[str, str] = {}

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        self.last_filters = dict(filters or {})
        return super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )


def test_reverse_query_filters_carry_only_the_value_bound_slots():
    reader = _FilterRecordingReader(arcs={})

    enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE,
        slots={
            "gender": ("value", "Male"),
            "age": ("set", ("Years0", "Years1")),
            "region": _UNBOUND,
        },
        graph=reader,
    )

    assert reader.last_filters == {
        "populationType": "Person",
        "statType": "measuredValue",
        "gender": "Male",
    }


def test_member_cap_raises_after_the_antichain_reduction_when_nothing_dominates():
    # No candidate dominates another, so the cap refuses on the reduced count.
    arcs = {
        f"Count_Person_Bucket{i}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        }
        for i in range(30)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    with pytest.raises(MemberEnumerationTooLarge) as exc_info:
        enumerate_members(five_tuple=_COUNT_FIVE_TUPLE, slots={}, graph=reader, member_cap=25)

    assert exc_info.value.count == 30
    assert exc_info.value.member_cap == 25


def test_stable_antichain_larger_than_reprobe_budget_raises_at_its_full_size():
    arcs = {
        f"Count_Person_Bucket{i:03d}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": (f"Value{i:03d}",),
        }
        for i in range(101)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    with pytest.raises(MemberEnumerationTooLarge) as exc_info:
        enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"bucket": _UNBOUND},
            graph=reader,
            member_cap=100,
        )

    assert exc_info.value.count == 101
    assert exc_info.value.member_cap == 100
    # No single-dcid fallback.
    assert reader.calls["node_arcs_many"] == 2


def test_bare_representative_dominates_more_than_the_cap_of_specific_siblings():
    # 101 raw members exceed `member_cap` (25), but the reduction runs before the cap check.
    arcs = {
        "Count_Person": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
        **{
            f"Count_Person_Bucket{i}": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("bucket",),
                "observationProperties": (),
                "bucket": (f"Value{i}",),
            }
            for i in range(100)
        },
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"bucket": _UNBOUND},
        graph=reader,
        member_cap=25,
    )

    assert group.members == (
        Member(stat_var="Count_Person", constraints={}, declared_roles=("observationAbout",)),
    )


def test_surviving_members_with_different_roles_raise_naming_both_signatures():
    arcs = {
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("unitOfMeasure",),
            "gender": ("Male",),
        },
        "Count_Person_Female": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("financingRecipient",),
            "gender": ("Female",),
        },
    }
    reader = FakeMemberArcReader(arcs=arcs)

    with pytest.raises(MemberRoleDisagreement) as exc_info:
        enumerate_members(five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader)

    assert exc_info.value.roles_by_stat_var == {
        "Count_Person_Male": ("unitOfMeasure",),
        "Count_Person_Female": ("financingRecipient",),
    }
    message = str(exc_info.value)
    assert "Count_Person_Male" in message
    assert "Count_Person_Female" in message
    assert "unitOfMeasure" in message
    assert "financingRecipient" in message


def test_surviving_members_with_same_roles_in_different_wire_order_do_not_raise():
    arcs = {
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("unitOfMeasure", "measurementMethod"),
            "gender": ("Male",),
        },
        "Count_Person_Female": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("measurementMethod", "unitOfMeasure"),
            "gender": ("Female",),
        },
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }


def test_antichain_eliminated_role_divergence_does_not_raise():
    arcs = {
        "Count_Person": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("unitOfMeasure",),
            "gender": ("Male",),
        },
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.members == (
        Member(stat_var="Count_Person", constraints={}, declared_roles=("observationAbout",)),
    )


def test_reconciliation_inconsistent_candidate_gates_role_check():
    """Ghost passes the reverse filter but has empty forward reads."""
    arcs = {
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("unitOfMeasure",),
            "gender": ("Male",),
        },
        "Count_Person_Female": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": ("financingRecipient",),
            "gender": ("Female",),
        },
        "Count_Person_Ghost": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
    }
    reader = FlakyMemberArcReader(arcs=arcs, empty_always=["Count_Person_Ghost"])

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert group.inconsistent_candidates == ("Count_Person_Ghost",)
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert {frozenset(member.declared_roles) for member in group.members} == {
        frozenset(("unitOfMeasure",)),
        frozenset(("financingRecipient",)),
    }


def test_reverification_keeps_stable_winners_beyond_the_fallback_budget():
    """The fallback budget applies only to winners whose re-read looks suspicious."""
    arcs = {
        f"Count_Person_Bucket{i:02d}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": (f"Bucket{i:02d}",),
        }
        for i in range(33)
    }
    reader = FakeMemberArcReader(arcs=arcs)

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"bucket": _UNBOUND},
        graph=reader,
        member_cap=40,
    )

    assert len(group.members) == 33
    assert group.inconsistent_candidates == ()
    assert reader.calls["node_arcs_many"] == 2


def test_reverification_reports_only_suspicious_winners_beyond_fallback_budget():
    """One more suspicious winner than the fallback budget."""
    arcs = {
        f"Count_Person_Bucket{i:03d}": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("bucket",),
            "observationProperties": (),
            "bucket": (f"Bucket{i:03d}",),
        }
        for i in range(REPROBE_BUDGET + 1)
    }
    reader = FlakyMemberArcReader(
        arcs=arcs,
        drop_second_batch=dict.fromkeys(arcs, "typeOf"),
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"bucket": _UNBOUND},
        graph=reader,
        member_cap=REPROBE_BUDGET + 8,
    )

    assert len(group.members) == REPROBE_BUDGET
    assert group.inconsistent_candidates == (f"Count_Person_Bucket{REPROBE_BUDGET:03d}",)
    assert group.undismissed_rereadable
    assert reader.calls["node_arcs_many"] == REPROBE_BUDGET + 2


def test_candidate_missing_statistical_variable_raises_not_a_statistical_variable():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person_Male": {
                "typeOf": (),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Male",),
            },
        }
    )

    with pytest.raises(NotAStatisticalVariable) as exc_info:
        enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Male")},
            graph=reader,
        )

    assert exc_info.value.stat_var == "Count_Person_Male"
    assert exc_info.value.type_of == ()


def test_non_statistical_variable_failing_a_bound_slot_does_not_block_valid_members():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person_Male": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Male",),
            },
            "Count_Person_NotAVar": {
                "typeOf": (),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Female",),
            },
        }
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": ("value", "Male")}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person_Male"]
    assert group.inconsistent_candidates == ()


def test_non_statistical_variable_dominated_in_the_antichain_does_not_block_valid_members():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            },
            "Count_Person_Male": {
                "typeOf": (),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": ("gender",),
                "observationProperties": (),
                "gender": ("Male",),
            },
        }
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person"]
    assert group.inconsistent_candidates == ()


def test_non_statistical_variable_on_the_reverse_arc_is_excluded_before_confirmation():
    """A reverse query also finds a `MeasurementDenominatorEnum` node (#876)."""
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person": {
                "typeOf": ("StatisticalVariable",),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            },
            "Count_Person_IncomeOfUSDollar15000To24999": {
                "typeOf": ("MeasurementDenominatorEnum",),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            },
        }
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person"]
    assert group.inconsistent_candidates == ()


def test_candidate_with_absent_type_of_arc_still_appears_as_a_member():
    arcs = {
        "Count_Person": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": (),
            "gender": ("Male",),
        },
    }
    reader = FlakyMemberArcReader(arcs=arcs, drop_first_batch={"Count_Person": "typeOf"})

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person"]


def test_candidate_with_statistical_variable_plus_another_type_stays_a_member():
    reader = FakeMemberArcReader(
        arcs={
            "Count_Person": {
                "typeOf": ("StatisticalVariable", "MeasurementDenominatorEnum"),
                "populationType": ("Person",),
                "measuredProperty": ("count",),
                "statType": ("measuredValue",),
                "measurementQualifier": (),
                "measurementDenominator": (),
                "constraintProperties": (),
                "observationProperties": (),
            },
        }
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )

    assert [member.stat_var for member in group.members] == ["Count_Person"]


def test_member_cap_default_is_700():
    # Health elects 241 members; 700 keeps a broad read near 128 MiB and 13 s.
    assert inspect.signature(enumerate_members).parameters["member_cap"].default == 700


class _WithheldFromWalkReader(FakeMemberArcReader):
    """Never returns `withheld` from the walk, as a member past a truncated page's window."""

    def __init__(
        self,
        *,
        arcs: dict[str, dict[str, tuple[str, ...]]],
        withheld: frozenset[str],
        force_truncated: bool = False,
    ) -> None:
        super().__init__(arcs=arcs, force_truncated=force_truncated)
        self._withheld = withheld

    def node_subjects(self, dcid, *, property, filters=None, max_results):
        page = super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )
        return type(page)(
            dcids=tuple(d for d in page.dcids if d not in self._withheld), truncated=page.truncated
        )


_FOREIGN_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    "Amount_EconomicActivity": {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("EconomicActivity",),
        "measuredProperty": ("amount",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": (),
    },
}


def _male_female_arcs() -> dict[str, dict[str, tuple[str, ...]]]:
    return {
        "Count_Person_Male": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": (),
            "gender": ("Male",),
        },
        "Count_Person_Female": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": (),
            "gender": ("Female",),
        },
    }


def test_a_root_extra_candidate_makes_a_truncated_page_prove_complete():
    # Posted as an extra candidate, the root dominates the window's survivors and proves the
    # reduction complete.
    arcs = {
        "Count_Person": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": (),
            "observationProperties": (),
        },
        **_male_female_arcs(),
    }
    reader = _WithheldFromWalkReader(
        arcs=arcs, withheld=frozenset({"Count_Person"}), force_truncated=True
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=("Count_Person",),
    )

    assert group.truncated is True
    assert [member.stat_var for member in group.members] == ["Count_Person"]
    assert group.proven_complete is True


def test_a_non_root_extra_candidate_does_not_prove_completeness():
    # Its constraint keys are `{gender}`, so it cannot stand in for the whole family.
    arcs = {
        **_male_female_arcs(),
        "Count_Person_Nonbinary": {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("Person",),
            "measuredProperty": ("count",),
            "statType": ("measuredValue",),
            "measurementQualifier": (),
            "measurementDenominator": (),
            "constraintProperties": ("gender",),
            "observationProperties": (),
            "gender": ("Nonbinary",),
        },
    }
    reader = _WithheldFromWalkReader(
        arcs=arcs, withheld=frozenset({"Count_Person_Nonbinary"}), force_truncated=True
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=("Count_Person_Nonbinary",),
    )

    assert group.truncated is True
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
        "Count_Person_Nonbinary",
    }
    assert group.proven_complete is False


def test_a_foreign_extra_candidate_is_excluded_and_changes_nothing():
    # A posted candidate matching neither the five-tuple nor the slots is excluded like any other.
    reader = FakeMemberArcReader(
        arcs={**_male_female_arcs(), **_FOREIGN_ARCS}, force_truncated=True
    )

    without_extra = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": _UNBOUND}, graph=reader
    )
    with_extra = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=("Amount_EconomicActivity",),
    )

    assert with_extra == without_extra


def test_extra_candidates_already_in_the_walked_page_are_not_duplicated():
    reader = male_female_only_reader()

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=("Count_Person_Male",),
    )

    assert group.candidates_considered == 2


class _ProbeBudgetTrackingReader(FakeMemberArcReader):
    """Caps the individual probes of dcids absent from `arcs` at the call's budget, as
    `GraphClient.node_arcs_many` does.
    """

    def __init__(self, *, arcs: dict[str, dict[str, tuple[str, ...]]]) -> None:
        super().__init__(arcs=arcs)
        self.probe_budgets: list[int | None] = []
        self.individual_probes = 0

    def node_arcs_many(
        self,
        dcids,
        *,
        properties,
        individual_probe_budget=None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self.probe_budgets.append(individual_probe_budget)
        self.count("node_arcs_many")
        result: dict[str, dict[str, tuple[str, ...]] | None] = {}
        probed = 0
        for dcid in dcids:
            stat_var_arcs = self._arcs.get(dcid)
            if stat_var_arcs is None:
                if individual_probe_budget is None or probed < individual_probe_budget:
                    probed += 1
                    self.individual_probes += 1
                result[dcid] = None
                continue
            result[dcid] = {
                prop: tuple(dict.fromkeys(stat_var_arcs.get(prop, ()))) for prop in properties
            }
        return result


def test_extra_candidates_beyond_the_probe_budget_are_not_individually_probed():
    # 40 nonexistent extras, 8 more than `EXTRA_CANDIDATE_PROBE_BUDGET`.
    reader = _ProbeBudgetTrackingReader(arcs=_male_female_arcs())
    fake_extras = tuple(f"NoSuchStatVar{i}" for i in range(EXTRA_CANDIDATE_PROBE_BUDGET + 8))

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=fake_extras,
    )

    # Later calls never have this budget, so only the first two are pinned.
    assert reader.probe_budgets[:2] == [None, EXTRA_CANDIDATE_PROBE_BUDGET]
    assert reader.probe_budgets.count(EXTRA_CANDIDATE_PROBE_BUDGET) == 1
    assert reader.individual_probes == EXTRA_CANDIDATE_PROBE_BUDGET
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }


@pytest.mark.parametrize(
    ("missing", "budget", "too_large"),
    [
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, 0, False),
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, REPROBE_BUDGET, True),
        ({"empty_always": ["LifeExpectancy_Person"]}, REPROBE_BUDGET, True),
    ],
    ids=["root-past-the-reprobe-budget", "root-read-alone-contradicts", "root-read-as-no-node"],
)
def test_a_root_a_later_read_may_confirm_holds_back_the_member_cap(
    monkeypatch: pytest.MonkeyPatch, missing: dict[str, object], budget: int, too_large: bool
):
    """Past the re-probe budget a later read may confirm the root, which would dominate the members,
    so the walk returns its group in place of the cap refusal.
    """
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", budget)
    reader = FlakyMemberArcReader(arcs=KENYA_LIFE_EXPECTANCY_ARCS, **missing)

    def walk():
        return enumerate_members(
            five_tuple=_KENYA_FIVE_TUPLE,
            slots={"gender": _UNBOUND, "age": _UNBOUND},
            graph=reader,
            member_cap=2,
        )

    if too_large:
        with pytest.raises(MemberEnumerationTooLarge):
            walk()
        return
    group = walk()
    assert len(group.members) > 2
    assert group.undismissed_candidates == ("LifeExpectancy_Person",)
    assert group.undismissed_rereadable
