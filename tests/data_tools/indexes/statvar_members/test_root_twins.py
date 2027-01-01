from __future__ import annotations

import threading

import pytest

from dfo_data_tools.indexes.statvar_members.enumerate import (
    REPROBE_BUDGET,
    TWIN_PROBE_BUDGET,
    Confirmer,
    enumerate_members,
    read_root_twins,
)
from dfo_data_tools.indexes.statvar_members.member_groups import (
    SINGLE_READ_CONCURRENCY,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    ProvisionalDenominatorReader,
    SingleReads,
    arcs_unproven,
)
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from tests.data_tools.indexes.statvar_members.conftest import (
    FakeMemberArcReader,
    FlakyMemberArcReader,
    SequencedMemberArcReader,
)

_COUNT = FiveTuple(population_type="Person", measured_property="count", stat_type="measuredValue")
_DESTINATION = ("destination",)
"""A root that covers no role key confirms nothing, since an unread member that covers would replace
it.
"""


def _confirmer(five_tuple: FiveTuple) -> Confirmer:
    return Confirmer(five_tuple=five_tuple, slots={})


def _root(roles: tuple[str, ...] = ()) -> dict[str, tuple[str, ...]]:
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": roles,
    }


_DISAGREEING_ROOTS = {
    "Count_Person_A": _root(("recipient",)),
    "Count_Person_B": _root(("target",)),
    "Count_Person_Z": _root(("recipient",)),
}


def test_confirmed_roots_that_disagree_refuse_beside_an_unreadable_twin():
    """Whatever Z declares, it cannot remove A or B, whose roles disagree."""
    reader = FlakyMemberArcReader(arcs=_DISAGREEING_ROOTS, empty_always=["Count_Person_Z"])

    with pytest.raises(MemberRoleDisagreement) as exc_info:
        enumerate_members(five_tuple=_COUNT, slots={}, graph=reader, role_keys=_DESTINATION)

    assert exc_info.value.roles_by_stat_var == {
        "Count_Person_A": ("recipient",),
        "Count_Person_B": ("target",),
    }


def test_a_twin_that_reads_no_node_alone_beside_agreeing_roots_settles_as_a_stub():
    arcs = {**_DISAGREEING_ROOTS, "Count_Person_B": _root(("recipient",))}
    reader = FlakyMemberArcReader(arcs=arcs, empty_always=["Count_Person_Z"])

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader, role_keys=_DESTINATION)

    assert [member.stat_var for member in group.members] == ["Count_Person_A", "Count_Person_B"]
    assert group.root_confirmed is True
    assert group.stub_candidates == ("Count_Person_Z",)
    assert group.inconsistent_candidates == ()
    assert group.undismissed_candidates == ()


_CONTRADICTED_TWIN = {
    "Count_Person_A": _root(("recipient",)),
    "Count_Person_B": _root(("recipient",)),
    "Count_Person_Z": _root(("target",)),
}


def test_a_stable_read_of_the_contradicted_twin_family_refuses_the_role_disagreement():
    with pytest.raises(MemberRoleDisagreement):
        enumerate_members(
            five_tuple=_COUNT,
            slots={},
            graph=FakeMemberArcReader(arcs=_CONTRADICTED_TWIN),
            role_keys=_DESTINATION,
        )


def test_a_walked_twin_whose_read_contradicts_the_reverse_index_stays_undismissed():
    """The twin read cannot dismiss a candidate the index lists as a member."""
    reader = FlakyMemberArcReader(
        arcs=_CONTRADICTED_TWIN, drop_always={"Count_Person_Z": "statType"}
    )

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader, role_keys=_DESTINATION)

    assert [member.stat_var for member in group.members] == ["Count_Person_A", "Count_Person_B"]
    assert group.root_confirmed is True
    assert group.inconsistent_candidates == ("Count_Person_Z",)
    assert group.undismissed_candidates == ("Count_Person_Z",)
    assert not group.undismissed_rereadable


@pytest.mark.parametrize(
    ("walked", "unsettled"),
    [(frozenset({"Count_Person_Z"}), ("Count_Person_Z",)), (frozenset(), ())],
    ids=["walked", "caller_supplied"],
)
def test_a_twin_read_missing_a_filtered_arc_settles_only_a_caller_supplied_twin(
    walked: frozenset[str], unsettled: tuple[str, ...]
):
    """No query vouches for a caller-supplied twin's `statType`, so a read without it dismisses it."""
    reader = FlakyMemberArcReader(
        arcs=_CONTRADICTED_TWIN, drop_always={"Count_Person_Z": "statType"}
    )

    confirmed, still_unsettled, _ = read_root_twins(
        ["Count_Person_Z"],
        walked=walked,
        arcs_by_dcid={},
        arcs_complete=arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=SingleReads(reader, properties=tuple(_root())),
    )

    assert confirmed == ()
    assert still_unsettled == unsettled


def test_a_conflict_first_seen_on_a_twin_read_alone_refuses(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", 0)
    twin = "Count_Person_Female_Twin"
    arcs = {
        "Count_Person_Female": {
            **_root(),
            "constraintProperties": ("gender",),
            "gender": ("Female",),
        },
        twin: {**_root(), "constraintProperties": ("gender",), "gender": ("Female", "Male")},
    }
    reader = FlakyMemberArcReader(arcs=arcs, drop_first_batch={twin: "gender"})

    with pytest.raises(MultiValuedConstraint) as exc_info:
        enumerate_members(five_tuple=_COUNT, slots={"gender": ("value", "Female")}, graph=reader)

    assert (exc_info.value.stat_var, exc_info.value.property) == (twin, "gender")


def test_roots_past_the_reprobe_budget_are_read_alone_and_join_the_members():
    arcs = {f"Count_Person_Root{i:02d}": _root() for i in range(REPROBE_BUDGET + 8)}
    reader = FlakyMemberArcReader(arcs=arcs, drop_first_batch=dict.fromkeys(arcs, "statType"))

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == sorted(arcs)
    assert set(group.family) == set(arcs)
    assert group.inconsistent_candidates == ()
    assert group.undismissed_candidates == ()
    # The initial batch, the re-probe, the winners' verification, and one read per twin.
    assert reader.calls["node_arcs_many"] == 3 + 8


def test_forty_stub_twins_settle_with_no_read_in_the_twin_pass_and_a_defined_twin_joins():
    """As dev's rural age-band splits of `Count_Person_Rural` read: no node, every time."""
    stubs = [f"Count_Person_Twin{i:03d}" for i in range(REPROBE_BUDGET + 8)]
    arcs = {"Count_Person": _root(), "Count_Person_Zz": _root(), **dict.fromkeys(stubs, _root())}
    reader = FlakyMemberArcReader(
        arcs=arcs, empty_always=stubs, drop_first_batch={"Count_Person_Zz": "statType"}
    )

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == ["Count_Person", "Count_Person_Zz"]
    assert group.stub_candidates == tuple(stubs)
    assert group.inconsistent_candidates == ()
    assert group.undismissed_candidates == ()
    # The initial batch, the re-probe batch and a single-dcid retry each, the root's verification,
    # and one read of `Count_Person_Zz`.
    assert reader.calls["node_arcs_many"] == REPROBE_BUDGET + 4


def test_twins_with_no_trusted_read_past_the_budget_stay_undismissed():
    """One more twin than `TWIN_PROBE_BUDGET`."""
    twins = [f"Count_Person_Twin{i:03d}" for i in range(TWIN_PROBE_BUDGET + 1)]
    reader = FakeMemberArcReader(arcs={})

    confirmed, unsettled, stubs = read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={},
        arcs_complete=arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=SingleReads(reader, properties=tuple(_root())),
    )

    assert confirmed == ()
    assert stubs == tuple(twins[:TWIN_PROBE_BUDGET])
    assert unsettled == (twins[TWIN_PROBE_BUDGET],)
    assert reader.calls["node_arcs_many"] == TWIN_PROBE_BUDGET


class _InFlightReader(FakeMemberArcReader):
    """The first `hold` reads wait for each other, so serial reads stay at one in flight."""

    def __init__(self, *, hold: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._hold = hold
        self._lock = threading.Lock()
        self._held = threading.Event()
        self._started = 0
        self._in_flight = 0
        self.max_in_flight = 0

    def node_arcs_many(self, dcids, **kwargs):
        with self._lock:
            self._started += 1
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            first = self._started <= self._hold
            if self._started == self._hold:
                self._held.set()
        try:
            if first:
                self._held.wait(timeout=2)
            return super().node_arcs_many(dcids, **kwargs)
        finally:
            with self._lock:
                self._in_flight -= 1


def test_the_twin_pass_reads_twins_alone_eight_at_a_time():
    twins = [f"Count_Person_Twin{i:02d}" for i in range(20)]
    reader = _InFlightReader(hold=SINGLE_READ_CONCURRENCY, arcs={})

    _, _, stubs = read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={},
        arcs_complete=arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=SingleReads(reader, properties=tuple(_root())),
    )

    assert stubs == tuple(twins)
    assert reader.max_in_flight == SINGLE_READ_CONCURRENCY == 8


def test_a_member_that_vanishes_on_its_reread_stays_undismissed():
    """A read showed it a definition arc, so its empty read alone settles nothing."""
    arcs = {"Count_Person_A": _root(), "Count_Person_X": _root()}
    reader = SequencedMemberArcReader(arcs=arcs, reads={"Count_Person_X": [_root(), None]})

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == ["Count_Person_A"]
    assert group.root_confirmed is True
    assert group.stub_candidates == ()
    assert group.undismissed_candidates == ("Count_Person_X",)


def test_the_twin_pass_adds_a_type_read_for_each_unseen_denominator_target():
    """Each read costs one more for its provisional denominator's `typeOf`."""
    ask = FiveTuple(
        population_type="Person",
        measured_property="count",
        stat_type="measuredValue",
        denominator_unresolved=True,
    )
    twins = [f"Count_Person_Twin{i:03d}" for i in range(TWIN_PROBE_BUDGET + 4)]
    arcs: dict[str, dict[str, tuple[str, ...]]] = {}
    for i, twin in enumerate(twins):
        arcs[twin] = {**_root(), "measurementDenominator": (f"Denominator{i:02d}",)}
        arcs[f"Denominator{i:02d}"] = {"typeOf": ("ProvisionalNode",)}
    reader = FakeMemberArcReader(arcs=arcs)

    confirmed, unsettled, _ = read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={twin: arcs[twin] for twin in twins},
        arcs_complete=arcs_unproven,
        confirmer=_confirmer(ask),
        graph=SingleReads(ProvisionalDenominatorReader(reader), properties=tuple(_root())),
    )

    assert [member.stat_var for member in confirmed] == twins[:TWIN_PROBE_BUDGET]
    assert unsettled == tuple(twins[TWIN_PROBE_BUDGET:])
    assert reader.calls["node_arcs_many"] == 2 * TWIN_PROBE_BUDGET


_PER_CAPITA_ASK = FiveTuple(measured_property="amount", denominator_unresolved=True)
_GDP_SLOTS = {
    "activitySource": ("value", "GrossDomesticProduction"),
    "economicSector": ("unbound",),
}


def _amount(**overrides: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    return {
        "typeOf": ("StatisticalVariable",),
        "populationType": (),
        "measuredProperty": ("amount",),
        "statType": (),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": (),
        "observationProperties": (),
        **overrides,
    }


def _gdp_family(bare_total: str) -> dict[str, dict[str, tuple[str, ...]]]:
    """Under an unresolved-denominator ask the total and siblings are all absence suspects, and only
    the total is root-shaped.
    """
    arcs = {
        "Amount_GDP_PerCapita": _amount(
            measurementDenominator=("PerCapita",),
            constraintProperties=("activitySource",),
            activitySource=("GrossDomesticProduction",),
        ),
        "PerCapita": {"typeOf": ("ProvisionalNode",)},
        bare_total: _amount(
            constraintProperties=("activitySource",),
            activitySource=("GrossDomesticProduction",),
        ),
    }
    for i in range(REPROBE_BUDGET + 8):
        arcs[f"Amount_GDP_Sector{i:03d}"] = _amount(
            constraintProperties=("activitySource", "economicSector"),
            activitySource=("GrossDomesticProduction",),
            economicSector=(f"S{i:03d}",),
        )
    return arcs


@pytest.mark.parametrize("bare_total", ["Amount_GDP", "Nominal_Amount_GDP"])
def test_a_root_shaped_suspect_is_reprobed_wherever_its_dcid_sorts(bare_total: str):
    reader = FakeMemberArcReader(arcs=_gdp_family(bare_total))

    group = enumerate_members(five_tuple=_PER_CAPITA_ASK, slots=_GDP_SLOTS, graph=reader)

    assert [member.stat_var for member in group.members] == ["Amount_GDP_PerCapita"]
    assert group.root_confirmed is True
    assert group.inconsistent_candidates == tuple(
        f"Amount_GDP_Sector{i:03d}" for i in range(REPROBE_BUDGET - 1, REPROBE_BUDGET + 8)
    )
    assert group.undismissed_candidates == ()
