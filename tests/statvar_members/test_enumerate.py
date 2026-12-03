"""Pins `enumerate_members` against a fake member-arc reader."""

from __future__ import annotations

import inspect

import pytest

from statvar_members.enumerate import (
    _EXTRA_CANDIDATE_PROBE_BUDGET,
    _REPROBE_BUDGET,
    CANDIDATE_CAP,
    Member,
    MemberEnumerationTooLarge,
    MemberQueryUnanchored,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
    SlotBinding,
    _Confirmer,
    enumerate_members,
    group_of_arcs,
)
from statvar_members.types import UNRESOLVED_NODE, FiveTuple

from .conftest import (
    _KENYA_LIFE_EXPECTANCY_ARCS,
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
    # The bound value matches one of two gender values and no root dominates the
    # candidate, so the walk refuses it.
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
    # The binding matches neither value, so the ordinary slot check excludes
    # the candidate before the multi-value guard runs.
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
    """Walk `arcs` through the graph walk, through `group_of_arcs`, or through a graph walk
    whose first batch read drops `_CONFLICTED`'s `race` arc."""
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
    """A batch read that drops the conflicted arc makes the candidate an absence suspect, and
    the re-read that shows both values sets it aside as the first read would have."""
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
        # The ask is the conflicted member's own identity, so it would be the root.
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
        # A root confirms, and the conflicted member holds the root's own keys, so it may be
        # a twin of the root.
        (
            {
                "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
                _GENDER_CONFLICTED: _count_arcs(gender=("Female", "Male")),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        # The same twin with the bound value listed second.
        (
            {
                "Count_Person_Female": _COUNT_FAMILY["Count_Person_Female"],
                _GENDER_CONFLICTED: _count_arcs(gender=("Male", "Female")),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        # The conflicted member is the only root, so leaving it out would answer from the
        # deeper race split.
        (
            {
                _GENDER_CONFLICTED: _count_arcs(gender=("Female", "Male")),
                "Count_Person_Female_RaceA": _count_arcs(gender=("Female",), race=("RaceA",)),
            },
            {"gender": ("value", "Female"), "race": _UNBOUND},
            (_GENDER_CONFLICTED, "gender"),
        ),
        # A `set`-bound slot lets no root prove the family, so the conflicted race split
        # beside its siblings would leave the family short.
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
    """Records the dcids of each forward read."""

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
    """The origin-only candidate holds the root's constraint keys and both genders, but its
    roles place no destination, so whichever gender it held the election would not read it.
    A batch read that drops its roles shows nothing about them, so the walk reads it alone
    before setting it aside."""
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
    """Reads `vanish` in a batch, but finds no node for it read alone."""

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
    """A conflict whose roles place the destination may be a twin of the root, and so may
    one whose roles no read showed. The walk refuses the first, a settled refusal. Past the
    role budget the second's roles rest on a batch read, so the walk leaves it undismissed
    for a later walk to read, and so it leaves a conflict a batch read showed but whose read
    alone finds no node."""
    monkeypatch.setattr("statvar_members.enumerate._ROLE_PROBE_BUDGET", budget)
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
    """Drops the arcs `properties` names of `dropped` from every batch read; a read of it
    alone shows them. Records the dcids each read alone names."""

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
        ((), (), None),
        (("StatisticalVariable",), ("Annual",), None),
    ],
    ids=[
        "a-stat-var-refuses",
        "no-stat-var-drops-out",
        "no-type-drops-out",
        "no-member-drops-out",
    ],
)
def test_a_root_keyed_conflict_read_alone_is_confirmed_with_its_type_trusted(
    type_of: tuple[str, ...], qualifier: tuple[str, ...], outcome: type[Exception] | None
):
    """Batch reads drop the conflict's `typeOf`, roles and qualifier, so the walk reads it
    alone. Its roles there place the destination, so as a StatVar it may be a twin of the
    root and refuses. A read alone naming another type, or no type, shows it is no StatVar,
    so it drops out. One whose qualifier the ask does not name is no member, so it drops out
    too."""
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
    """Batch reads show the conflict's roles but drop its qualifier, so it looks a member
    with two genders, under a confirmed root or with none. Before it refuses the walk, the
    walk reads it alone: a conflict there refuses, settled; a qualifier the ask does not name
    shows it is no member, and it drops out. Past the budget it rests on its batch reads, so
    the walk leaves it undismissed for a later walk to read."""
    if budget is not None:
        monkeypatch.setattr("statvar_members.enumerate._CONFLICT_PROBE_BUDGET", budget)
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
    """The role budget is spent before the first root-keyed conflict, whose roles stay
    unread on a batch read, so the walk leaves it for a later walk. The walk goes on past it:
    the second, also batch-read, counts among the conflicts that needed a read alone, and
    the third, held complete, needed none and is the settled refusal."""
    monkeypatch.setattr("statvar_members.enumerate._ROLE_PROBE_BUDGET", 0)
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
    confirmer = _Confirmer(
        five_tuple=_COUNT_FIVE_TUPLE, slots={"gender": ("value", "Female"), "race": _UNBOUND}
    )

    confirmer.confirm(_CONFLICTED, _count_arcs(gender=("Female",), race=("RaceA", UNRESOLVED_NODE)))
    confirmer.confirm(_CONFLICTED, _count_arcs(gender=("Female",), race=("RaceA", "RaceB")))

    assert not confirmer.conflicts[_CONFLICTED].error.rests_on_unresolved_value


@pytest.mark.parametrize(
    ("held", "unresolved"), [(True, ()), (False, (_CONFLICTED,))], ids=["held", "batch-read"]
)
def test_a_conflict_held_complete_shows_its_roles(held: bool, unresolved: tuple[str, ...]):
    """A dominated conflict resting on an unresolved value reads subject-only. Held complete,
    its empty `observationProperties` arc shows it declares the subject alone, outside the
    destination class, so it is not listed; on a batch read its roles are unknown, so it is."""
    confirmer = _Confirmer(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": ("value", "Female"), "race": _UNBOUND},
        arcs_complete=lambda dcid: held,
    )

    confirmer.confirm(_CONFLICTED, _count_arcs(gender=("Female",), race=("RaceA", UNRESOLVED_NODE)))

    assert (
        confirmer.settle(
            (_CONFLICTED,), root_confirmed=True, proven_complete=True, role_keys=("destination",)
        ).unresolved
        == unresolved
    )


def test_a_refusal_reads_conflicts_alone_eight_at_a_time_and_stops_at_a_settled_one():
    """Nine conflicts that may be twins of the root rest on batch reads. The walk reads the
    first eight alone, in candidate order, and refuses on the first, a settled refusal, so
    the ninth is never read alone."""
    conflicts = [f"Count_Person_GenderConflict_{i}" for i in range(9)]
    arcs = {
        _DESTINATION_ROOT: {
            **_count_arcs(gender=("Female",)),
            "observationProperties": ("destination",),
        },
        **{
            dcid: {
                **_count_arcs(gender=("Female", "Male")),
                "observationProperties": ("destination",),
            }
            for dcid in conflicts
        },
    }
    reader = _BatchDropsReader(dropped="", properties=(), arcs=arcs)

    with pytest.raises(MultiValuedConstraint) as excinfo:
        enumerate_members(
            five_tuple=_COUNT_FIVE_TUPLE,
            slots={"gender": ("value", "Female")},
            graph=reader,
            role_keys=("destination",),
        )

    assert excinfo.value.stat_var == conflicts[0]
    assert sorted(set(reader.alone) & set(conflicts)) == conflicts[:8]


def test_a_conflict_keeps_the_keys_of_its_fullest_read():
    """A read naming fewer constraint keys than another read of the same node would make the
    candidate look root-keyed, so the keys of every conflicted read are joined."""
    confirmer = _Confirmer(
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
    """Its two races come first, but its gender fails the Female ask, so it is no member.
    A graph walk's reverse filter never reads it, so the arcs walk carries the case."""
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
    """A `FiveTuple` naming only `measured_property` -- every other field
    absent -- matches a StatVar carrying no other five-tuple arc at all,
    exercising the sparsest arm the entry contract admits."""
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
    """Concrete values filter server-side; absent and unresolved values require
    forward confirmation, which the candidate count distinguishes."""
    group = enumerate_members(
        five_tuple=five_tuple,
        slots={},
        graph=FakeMemberArcReader(arcs=arcs),
    )

    assert group.candidates_considered == expected_candidates
    assert group.members == ()


def test_truncated_page_still_confirms_a_dominating_member_inside_the_window():
    # `force_truncated` reports every `node_subjects` page truncated
    # regardless of how few candidates it actually holds, so the reverse
    # query's own page here is the same six-dcid Kenya family as the
    # non-truncated case above -- exercising confirmation over a truncated
    # page that happens to already hold the dominating member.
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
    # The confirmed member's own constraint keys equal the identity's bound
    # keys exactly (empty: `gender` is unbound), and the only property
    # outside that set (`gender` itself) reads "aggregate" by default -- the
    # antichain reduction proves itself complete despite the page having
    # truncated, so no candidate the page never read could still be hiding
    # a dominating member.
    assert group.proven_complete is True
    # A truncated page still runs the ordinary forward-arc confirmation
    # step over the candidates its own page holds.
    assert reader.calls["node_arcs_many"] > 0
    # The group carries the reverse query's own `max_results` as
    # `candidate_cap`, so a caller reporting the truncated refusal states the
    # window it crossed without reading the module's constant back.
    assert group.candidate_cap == CANDIDATE_CAP


class _FewCandidatesTruncatedReader(FakeMemberArcReader):
    """A `FakeMemberArcReader` whose `node_subjects` reports
    `truncated=True` while returning exactly the candidates it was given --
    the shape `dc_graph.GraphClient.node_subjects` returns
    when a continuation token survives at or under the page cap, so the
    page holds fewer candidates than the cap. `candidates_considered` is
    then the page's own size, strictly below `candidate_cap`.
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
    """The truncated page returns 37 of `CANDIDATE_CAP` candidates; the set-bound result
    remains an unproven sample."""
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
    """The withheld unconstrained root would dominate both gendered survivors.
    Because the page misses that root, its truncated result remains a sample."""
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
    # Neither `Count_Person_Male` nor `Count_Person_Female` has constraint
    # keys equal to the identity's own bound keys (empty: `gender` is
    # unbound here too), so no confirmed member can stand in for the whole
    # family -- the truncated page's own antichain does not prove itself
    # complete, and a dominating, less-constrained member could still sit
    # past the window.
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
    # The confirmed member's own constraint keys still equal the identity's
    # bound keys exactly (empty), but `gender` -- the one property outside
    # that set -- reads "not_declared" rather than the default "aggregate":
    # `dominates_constraint_keys` itself refuses to let a member's silence
    # on a "not_declared" property stand in for a genuine value of it, so an
    # unseen `gender`-bound sibling past the truncated page's own window
    # cannot be ruled out.
    reader = kenya_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        readings={"gender": "not_declared"},
    )

    assert group.truncated is True
    # `gender` reading "not_declared" also blocks the antichain reduction
    # itself, from the page's own candidates: `LifeExpectancy_Person`'s
    # empty constraint set no longer dominates its `gender`-bearing
    # siblings, so all three survive as an antichain, not just the one this
    # module's other truncated-page test confirms alone.
    assert {member.stat_var for member in group.members} == {
        "LifeExpectancy_Person",
        "LifeExpectancy_Person_Male",
        "LifeExpectancy_Person_Female",
    }
    assert group.proven_complete is False


def test_truncated_page_with_a_set_bound_slot_is_not_proven_complete():
    # A `"set"`-bound slot accepts more than one ref, so more than one true
    # member can legitimately share the same constraint keys including that
    # property -- one per ref the graph holds data for. A confirmed member
    # already carrying that property proves nothing about whether every
    # such ref was read before the page truncated, so the proof never fires
    # when a slot is `"set"`-bound, even though both confirmed members here
    # already have constraint keys equal to the identity's own bound keys.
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
    # The page finds no match, but truncation leaves the rest of the population unknown.
    reader = kenya_reader(force_truncated=True)

    group = enumerate_members(
        five_tuple=_KENYA_FIVE_TUPLE, slots={"gender": ("value", "Nonbinary")}, graph=reader
    )

    assert group.truncated is True
    assert group.members == ()
    assert group.proven_complete is False
    assert reader.calls["node_arcs_many"] > 0


def test_a_raw_count_between_1001_and_the_cap_confirms_every_candidate():
    # 1,001 candidates: past a 1,000-candidate count and well under the
    # measured cost bound, so a raw candidate count this size is confirmed
    # in full.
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
    # Every candidate shares the same empty constraint set, so the
    # antichain reduction can never dominate one away: all 1,001 survive.
    assert len(group.members) == 1_001


def test_candidate_cap_still_confirms_the_truncated_page_and_can_exceed_member_cap():
    # Every candidate shares the same empty constraint set, so none
    # dominates any other and all `CANDIDATE_CAP` candidates the truncated
    # page holds survive the antichain reduction -- confirmed the same way
    # a complete page's candidates would be, past the default
    # `member_cap=700`. `CANDIDATE_CAP` bounds the raw read cost; it is
    # `member_cap`, not truncation, that refuses a fan-out this wide.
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
    # `CANDIDATE_CAP` candidates share the five-tuple but bind `bucket` to
    # a value the ask doesn't name, plus one further candidate bound to the
    # value the ask does name -- over `CANDIDATE_CAP` total, so the raw
    # five-tuple population alone would always truncate. Pushing the
    # `value`-bound `bucket` filter server-side narrows the reverse query
    # to the one matching candidate, well under the cap.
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
    # All candidates now share the value-bound slot too, so pushing it
    # server-side narrows nothing: the filtered population itself still
    # exceeds `CANDIDATE_CAP`, and the page truncates the same as an
    # unfiltered population would. Every candidate shares the same
    # constraint set (`{bucket}`, all bound to "Target"), so none dominates
    # any other and the truncated page's own candidates all survive
    # confirmation, past the default `member_cap=700`.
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
    """Records the last `filters` dict `node_subjects` received, for
    verifying which slot bindings `_reverse_query` pushes server-side
    without depending on `enumerate.py`'s own private helpers."""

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
    # Every candidate shares the same empty constraint set, so none is a
    # proper subset of another and the antichain reduction keeps all 30 --
    # the reduced count equals the raw count here, and the cap still
    # refuses, naming the reduced (post-reduction) count.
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
    """Every stable winner counts toward the post-verification cap, even
    when the batch contains more members than `_REPROBE_BUDGET`."""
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
    # Initial confirmation plus one complete stable-winner re-read: none of
    # the 101 members needs a single-dcid fallback or is discarded.
    assert reader.calls["node_arcs_many"] == 2


def test_bare_representative_dominates_more_than_the_cap_of_specific_siblings():
    # An all-unbound ask over a bare representative plus more than
    # `member_cap` more specific siblings: the raw consistent set (101)
    # exceeds `member_cap` (25), but the antichain reduction collapses
    # every sibling into the one dominating, least-constrained
    # representative before the cap is checked, so this enumerates cleanly
    # to that single member.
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
    """`Count_Person_Male` disagrees with `Count_Person` on `declared_roles`,
    but the antichain reduction drops it (`{} ⊂ {gender}`) before the group
    is returned, so the disagreement is never real."""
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
    """Ghost passes the reverse filter but has empty forward reads. It is reported inconsistent,
    so disagreement among the confirmed members does not raise."""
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
    """33 stable winners are all accepted from the batch; the fallback
    budget applies only to winners whose batch re-read looks suspicious."""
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
    """A batch degradation makes every winner suspicious, one more than the fallback budget.
    The first `_REPROBE_BUDGET` recover through their single-dcid fallbacks; the unprobed
    remainder is still reported inconsistent, resting on its batch reads, so a later walk
    can settle it."""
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
        for i in range(_REPROBE_BUDGET + 1)
    }
    reader = FlakyMemberArcReader(
        arcs=arcs,
        drop_second_batch=dict.fromkeys(arcs, "typeOf"),
    )

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"bucket": _UNBOUND},
        graph=reader,
        member_cap=_REPROBE_BUDGET + 8,
    )

    assert len(group.members) == _REPROBE_BUDGET
    assert group.inconsistent_candidates == (f"Count_Person_Bucket{_REPROBE_BUDGET:03d}",)
    assert group.undismissed_rereadable
    assert reader.calls["node_arcs_many"] == _REPROBE_BUDGET + 2


def test_candidate_missing_statistical_variable_raises_not_a_statistical_variable():
    """The batch matches the five-tuple and slot but finds no `StatisticalVariable` type.
    It raises without a second per-member graph read."""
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
    """The `Female` slot mismatch excludes this non-StatVar before the type check; the valid
    `Male` member still resolves."""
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
    """The unconstrained member dominates the gendered candidate before type reverification.
    The non-StatVar loser is dropped; only `Count_Person` resolves."""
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
    """A reverse query also finds a `MeasurementDenominatorEnum` node (#876).
    Its non-StatVar `typeOf` excludes it before reduction, preserving the real count member."""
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
    """A dropped `typeOf` arc says nothing about the node's type.
    The winner's single-dcid re-read restores it before the member is returned."""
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
    """A candidate whose `typeOf` includes `StatisticalVariable` alongside
    another type is still a StatVar: the exclusion only fires when the arc is
    present and excludes `StatisticalVariable`."""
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
    # Health elects 241 members (benchmark 5); 700 holds a broad read near
    # 128 MiB and 13 s, per-member cost measured at 0.18 MiB/0.019 s.
    assert inspect.signature(enumerate_members).parameters["member_cap"].default == 700


# `extra_candidates`: a caller-posted StatVar dcid list unioned into the
# walked page before confirmation, standing in for a candidate the walk
# itself did not read (e.g. a root member past a truncated page's own
# window).


class _WithheldFromWalkReader(FakeMemberArcReader):
    """A `FakeMemberArcReader` whose `node_subjects` walk never returns a
    named dcid, even though `node_arcs_many` still holds it -- simulating a
    member sitting past a truncated page's own window, reachable only as a
    posted `extra_candidates` entry rather than something the walk itself
    read.
    """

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
    # `Count_Person` sits past the truncated page's own window -- the walk
    # never returns it -- but the caller posts it as an extra candidate.
    # Its constraint keys equal the identity's own bound keys (empty:
    # `gender` is unbound), so once confirmed it dominates the two
    # gender-bound survivors the window did hold, and the antichain
    # reduction proves itself complete, exactly as it would if the walk
    # had read it directly (see
    # `test_truncated_page_still_confirms_a_dominating_member_inside_the_window`).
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
    # `Count_Person_Nonbinary`, posted as an extra candidate past the
    # truncated page's own window, confirms as an ordinary member, but its
    # constraint keys are `{gender}`, not the identity's own empty bound
    # key set -- it dominates nothing and cannot stand in for the whole
    # family, so posting it does not make the reduction provably complete.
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
    # `Amount_EconomicActivity` matches neither `_COUNT_FIVE_TUPLE`'s
    # populationType/measuredProperty nor anything in `slots`:
    # `_confirm_member` excludes it the ordinary way, the same as any
    # non-matching walked candidate would be. No refusal, no special case
    # -- the result is identical to the same ask with no extra candidates
    # at all.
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
    # A posted dcid the walk already read is deduplicated against
    # `candidate_dcids` rather than confirmed twice.
    reader = male_female_only_reader()

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=("Count_Person_Male",),
    )

    assert group.candidates_considered == 2


class _ProbeBudgetTrackingReader(FakeMemberArcReader):
    """Tracks the `individual_probe_budget` each `node_arcs_many` call
    carries, and how many dcids absent from `arcs` that call resolves --
    capped at the call's own budget, the same way
    `dc_graph.GraphClient.node_arcs_many`'s own individual-probe
    phase stops probing a still-empty suspect once its budget is spent and
    lets the group retry's own empty result stand for the rest (see that
    method's own docstring). A dcid present in `arcs` resolves the ordinary
    batched way, uncounted and unbounded, exactly as `FakeMemberArcReader`
    already does.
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


@pytest.mark.parametrize(
    ("extra", "undismissed"), [(8, True), (0, False)], ids=["past-the-budget", "within-the-budget"]
)
def test_extra_candidates_beyond_the_probe_budget_are_not_individually_probed(
    extra: int, undismissed: bool
):
    # Nonexistent extras, up to 8 more than `_EXTRA_CANDIDATE_PROBE_BUDGET`
    # (32). The walked-candidate call carries no budget at all (`None`), and
    # the extras call's own probing stops at the budget rather than paying
    # for one sequential single-dcid read per nonexistent dcid -- the real
    # members the walk finds are unaffected either way, since a nonexistent
    # extra was never going to match `slots`. Past the budget the read does not
    # say which extras went unprobed, so each that reads no node stays
    # undismissed for a later walk to read; within it each `None` is probed.
    reader = _ProbeBudgetTrackingReader(arcs=_male_female_arcs())
    fake_extras = tuple(f"NoSuchStatVar{i}" for i in range(_EXTRA_CANDIDATE_PROBE_BUDGET + extra))

    group = enumerate_members(
        five_tuple=_COUNT_FIVE_TUPLE,
        slots={"gender": _UNBOUND},
        graph=reader,
        extra_candidates=fake_extras,
    )

    # The first two calls are `_confirm_group`'s own split: walked
    # candidates unbudgeted, then extras budgeted. Later calls (e.g.
    # `_reverify_antichain`'s own re-verification round) never carry this
    # budget, so only the first two are pinned by position.
    assert reader.probe_budgets[:2] == [None, _EXTRA_CANDIDATE_PROBE_BUDGET]
    assert reader.probe_budgets.count(_EXTRA_CANDIDATE_PROBE_BUDGET) == 1
    assert reader.individual_probes == _EXTRA_CANDIDATE_PROBE_BUDGET
    assert {member.stat_var for member in group.members} == {
        "Count_Person_Male",
        "Count_Person_Female",
    }
    assert group.undismissed_candidates == (fake_extras if undismissed else ())
    assert group.undismissed_rereadable is undismissed


@pytest.mark.parametrize(
    ("missing", "budget", "too_large"),
    [
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, 0, False),
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, _REPROBE_BUDGET, True),
        ({"empty_always": ["LifeExpectancy_Person"]}, _REPROBE_BUDGET, True),
    ],
    ids=["root-past-the-reprobe-budget", "root-read-alone-contradicts", "root-read-as-no-node"],
)
def test_a_root_a_later_read_may_confirm_holds_back_the_member_cap(
    monkeypatch: pytest.MonkeyPatch, missing: dict[str, object], budget: int, too_large: bool
):
    """Without the root `LifeExpectancy_Person`, the gender and age series are all members,
    past a cap of two. A batch read that drops the root's `statType` arc, past the re-probe
    budget, leaves a root a later read may confirm, which would dominate them, so the walk
    returns its group with the root undismissed in place of the cap refusal. A read alone
    that drops the arc too contradicts the reverse index, and a read with no probe budget
    that finds no node settles the root's absence, so the cap refuses."""
    monkeypatch.setattr("statvar_members.enumerate._REPROBE_BUDGET", budget)
    reader = FlakyMemberArcReader(arcs=_KENYA_LIFE_EXPECTANCY_ARCS, **missing)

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
