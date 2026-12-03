"""Tests how a confirmed root's possible twins are ordered, read, and refused."""

from __future__ import annotations

import threading

import pytest

from statvar_members.enumerate import (
    _REPROBE_BUDGET,
    _SINGLE_READ_CONCURRENCY,
    _TWIN_PROBE_BUDGET,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    _arcs_unproven,
    _Confirmer,
    _ProvisionalDenominatorReader,
    _read_root_twins,
    _SingleReads,
    enumerate_members,
)
from statvar_members.types import UNRESOLVED_NODE, FiveTuple

from .conftest import FakeMemberArcReader, FlakyMemberArcReader, SequencedMemberArcReader

_COUNT = FiveTuple(population_type="Person", measured_property="count", stat_type="measuredValue")
_DESTINATION = ("destination",)
"""The role key every root here covers, `recipient` and `target` each placing it. A root
that covers none confirms nothing, since an unread member that covers would replace it."""


def _confirmer(five_tuple: FiveTuple) -> _Confirmer:
    return _Confirmer(five_tuple=five_tuple, slots={})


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
    """`Count_Person_Z` reads empty every time. It cannot remove A or B, whose roles
    disagree whatever Z declares: each declares the one role that places the destination."""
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


@pytest.mark.parametrize("budget", [_REPROBE_BUDGET, 0], ids=["re-probed", "past-the-reprobe"])
def test_a_walked_twin_whose_read_contradicts_the_reverse_index_stays_undismissed(
    monkeypatch: pytest.MonkeyPatch, budget: int
):
    """Every read of `Count_Person_Z` drops `statType`, which the reverse query filtered
    on. The twin read cannot dismiss a candidate the index lists as a member. Its read alone
    settles it for a later walk too, whether the re-probe read it alone or left it past its
    budget for the twin pass to read."""
    monkeypatch.setattr("statvar_members.enumerate._REPROBE_BUDGET", budget)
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
    """The reverse query vouches for a walked twin's `statType`, so a read without it
    settles nothing. No query vouches for a caller-supplied twin, so the read dismisses it."""
    reader = FlakyMemberArcReader(
        arcs=_CONTRADICTED_TWIN, drop_always={"Count_Person_Z": "statType"}
    )

    confirmed, still_unsettled, _ = _read_root_twins(
        ["Count_Person_Z"],
        walked=walked,
        arcs_by_dcid={},
        arcs_complete=_arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=_SingleReads(reader, properties=tuple(_root())),
    )

    assert confirmed == ()
    assert still_unsettled == unsettled


@pytest.mark.parametrize(
    "type_of", [("StatisticalVariable",), (), ("Topic",)], ids=["stat-var", "no-type", "topic"]
)
def test_a_conflict_first_seen_on_a_twin_read_alone_refuses(
    monkeypatch: pytest.MonkeyPatch, type_of: tuple[str, ...]
):
    """The batch read drops the twin's `gender`, and no re-probe reads it, so the twin is
    unresolved until the root-twin pass reads it alone and finds two genders. A read alone
    whose `typeOf` lacks `StatisticalVariable`, an empty one included, shows it is no StatVar,
    so it drops out."""
    monkeypatch.setattr("statvar_members.enumerate._REPROBE_BUDGET", 0)
    twin = "Count_Person_Female_Twin"
    arcs = {
        "Count_Person_Female": {
            **_root(),
            "constraintProperties": ("gender",),
            "gender": ("Female",),
        },
        twin: {
            **_root(),
            "typeOf": type_of,
            "constraintProperties": ("gender",),
            "gender": ("Female", "Male"),
        },
    }
    reader = FlakyMemberArcReader(arcs=arcs, drop_first_batch={twin: "gender"})

    def walk():
        return enumerate_members(
            five_tuple=_COUNT, slots={"gender": ("value", "Female")}, graph=reader
        )

    if "StatisticalVariable" in type_of:
        with pytest.raises(MultiValuedConstraint) as exc_info:
            walk()
        assert (exc_info.value.stat_var, exc_info.value.property) == (twin, "gender")
        return
    group = walk()
    assert [member.stat_var for member in group.members] == ["Count_Person_Female"]
    assert group.undismissed_candidates == ()
    assert group.multi_valued_candidates == ()


def test_roots_past_the_reprobe_budget_are_read_alone_and_join_the_members():
    """The first batch drops `statType` from eight more roots than the re-probe budget. The
    re-probe recovers `_REPROBE_BUDGET` of them, and the root-twin pass reads the other 8
    alone."""
    arcs = {f"Count_Person_Root{i:02d}": _root() for i in range(_REPROBE_BUDGET + 8)}
    reader = FlakyMemberArcReader(arcs=arcs, drop_first_batch=dict.fromkeys(arcs, "statType"))

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == sorted(arcs)
    assert set(group.family) == set(arcs)
    assert group.inconsistent_candidates == ()
    assert group.undismissed_candidates == ()
    # The initial batch, the re-probe, the winners' verification, and one read per twin.
    assert reader.calls["node_arcs_many"] == 3 + 8


def test_forty_stub_twins_settle_with_no_read_in_the_twin_pass_and_a_defined_twin_joins():
    """Eight more twins than the re-probe budget read no node every time, as dev's rural
    age-band splits of `Count_Person_Rural` read, and the catalogue holds none of them
    complete. The batch read with no probe budget finds no node for each, so the twin pass
    settles them all without a read: the re-probe reads `_REPROBE_BUDGET` of them alone, the
    other 8 cost nothing. `Count_Person_Zz`'s batch read drops `statType`, it sorts past the
    re-probe's budget, and the pass reads it alone and confirms it beside the root."""
    stubs = [f"Count_Person_Twin{i:03d}" for i in range(_REPROBE_BUDGET + 8)]
    arcs = {"Count_Person": _root(), "Count_Person_Zz": _root(), **dict.fromkeys(stubs, _root())}
    reader = FlakyMemberArcReader(
        arcs=arcs, empty_always=stubs, drop_first_batch={"Count_Person_Zz": "statType"}
    )

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == ["Count_Person", "Count_Person_Zz"]
    assert group.stub_candidates == tuple(stubs)
    assert group.inconsistent_candidates == ()
    assert group.undismissed_candidates == ()
    # The initial batch, the re-probe batch and one single-dcid retry each, the root's
    # verification, and one read alone of `Count_Person_Zz`.
    assert reader.calls["node_arcs_many"] == _REPROBE_BUDGET + 4


def test_twins_with_no_trusted_read_past_the_budget_stay_undismissed():
    """No read of the twins reached the pass, one more than its budget, so it reads
    `_TWIN_PROBE_BUDGET` alone, each finding no node, and leaves the last unsettled."""
    twins = [f"Count_Person_Twin{i:03d}" for i in range(_TWIN_PROBE_BUDGET + 1)]
    reader = FakeMemberArcReader(arcs={})

    confirmed, unsettled, stubs = _read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={},
        arcs_complete=_arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=_SingleReads(reader, properties=tuple(_root())),
    )

    assert confirmed == ()
    assert stubs == tuple(twins[:_TWIN_PROBE_BUDGET])
    assert unsettled == (twins[_TWIN_PROBE_BUDGET],)
    assert reader.calls["node_arcs_many"] == _TWIN_PROBE_BUDGET


class _InFlightReader(FakeMemberArcReader):
    """Counts the single-dcid reads in flight at once. The first `hold` wait until that many
    have started, so reads that run one at a time stay at one in flight."""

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
    """Twenty twins have no trusted read, so the pass reads them alone, as many at once as
    `_SINGLE_READ_CONCURRENCY` allows and no more."""
    twins = [f"Count_Person_Twin{i:02d}" for i in range(20)]
    reader = _InFlightReader(hold=_SINGLE_READ_CONCURRENCY, arcs={})

    _, _, stubs = _read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={},
        arcs_complete=_arcs_unproven,
        confirmer=_confirmer(_COUNT),
        graph=_SingleReads(reader, properties=tuple(_root())),
    )

    assert stubs == tuple(twins)
    assert reader.max_in_flight == _SINGLE_READ_CONCURRENCY == 8


def test_a_member_that_vanishes_on_its_reread_stays_undismissed():
    """`Count_Person_X` reads as a root on the first batch and as no node on every read after,
    so the verification of the winners drops it. A read showed it a definition arc, so its
    empty read alone settles nothing and it stays undismissed."""
    arcs = {"Count_Person_A": _root(), "Count_Person_X": _root()}
    reader = SequencedMemberArcReader(arcs=arcs, reads={"Count_Person_X": [_root(), None]})

    group = enumerate_members(five_tuple=_COUNT, slots={}, graph=reader)

    assert [member.stat_var for member in group.members] == ["Count_Person_A"]
    assert group.root_confirmed is True
    assert group.stub_candidates == ()
    assert group.undismissed_candidates == ("Count_Person_X",)


def test_the_twin_pass_adds_a_type_read_for_each_unseen_denominator_target():
    """Four more twins than the twin budget, whose batch read carried definition arcs, each
    name their own provisional denominator. The pass reads `_TWIN_PROBE_BUDGET` of them
    alone, and each read costs one more for its target's `typeOf`."""
    ask = FiveTuple(
        population_type="Person",
        measured_property="count",
        stat_type="measuredValue",
        denominator_unresolved=True,
    )
    twins = [f"Count_Person_Twin{i:03d}" for i in range(_TWIN_PROBE_BUDGET + 4)]
    arcs: dict[str, dict[str, tuple[str, ...]]] = {}
    for i, twin in enumerate(twins):
        arcs[twin] = {**_root(), "measurementDenominator": (f"Denominator{i:02d}",)}
        arcs[f"Denominator{i:02d}"] = {"typeOf": ("ProvisionalNode",)}
    reader = FakeMemberArcReader(arcs=arcs)

    confirmed, unsettled, _ = _read_root_twins(
        twins,
        walked=frozenset(twins),
        arcs_by_dcid={twin: arcs[twin] for twin in twins},
        arcs_complete=_arcs_unproven,
        confirmer=_confirmer(ask),
        graph=_SingleReads(_ProvisionalDenominatorReader(reader), properties=tuple(_root())),
    )

    assert [member.stat_var for member in confirmed] == twins[:_TWIN_PROBE_BUDGET]
    assert unsettled == tuple(twins[_TWIN_PROBE_BUDGET:])
    assert reader.calls["node_arcs_many"] == 2 * _TWIN_PROBE_BUDGET


class _TypeReadsInFlight(FakeMemberArcReader):
    """Counts the `typeOf` reads in flight at once. The first two wait until both have
    started, so reads that run one at a time stay at one in flight."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._lock = threading.Lock()
        self._both = threading.Event()
        self._started = 0
        self._in_flight = 0
        self.max_in_flight = 0
        self.type_reads: list[tuple[str, ...]] = []

    def node_arcs_many(self, dcids, *, properties, **kwargs):
        if tuple(properties) != ("typeOf",):
            return super().node_arcs_many(dcids, properties=properties, **kwargs)
        with self._lock:
            self.type_reads.append(tuple(dcids))
            self._started += 1
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            if self._started == 2:
                self._both.set()
        try:
            self._both.wait(timeout=2)
            return super().node_arcs_many(dcids, properties=properties, **kwargs)
        finally:
            with self._lock:
                self._in_flight -= 1


def test_two_reads_alone_read_the_types_of_distinct_denominator_targets_at_once():
    """Two twins name distinct provisional denominators, and two threads read them alone.
    Each claims its own target and reads its `typeOf` while the other does, and each target
    is read once."""
    arcs: dict[str, dict[str, tuple[str, ...]]] = {}
    for twin, target in (
        ("Count_Person_TwinA", "DenominatorA"),
        ("Count_Person_TwinB", "DenominatorB"),
    ):
        arcs[twin] = {**_root(), "measurementDenominator": (target,)}
        arcs[target] = {"typeOf": ("ProvisionalNode",)}
    reader = _TypeReadsInFlight(arcs=arcs)
    provisional = _ProvisionalDenominatorReader(reader)
    reads: dict[str, dict[str, tuple[str, ...]]] = {}

    def read(twin: str) -> None:
        reads[twin] = provisional.node_arcs_many([twin], properties=tuple(_root()))[twin] or {}

    threads = [
        threading.Thread(target=read, args=(twin,))
        for twin in ("Count_Person_TwinA", "Count_Person_TwinB")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert reader.max_in_flight == 2
    assert sorted(reader.type_reads) == [("DenominatorA",), ("DenominatorB",)]
    assert {twin: arcs_read["measurementDenominator"] for twin, arcs_read in reads.items()} == {
        "Count_Person_TwinA": (UNRESOLVED_NODE,),
        "Count_Person_TwinB": (UNRESOLVED_NODE,),
    }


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
    """A per-capita root, the no-denominator total named `bare_total`, and eight more
    no-denominator sector siblings than the re-probe budget. Under an unresolved-denominator
    ask, the total and the siblings are all absence suspects, and only the total is
    root-shaped."""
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
    for i in range(_REPROBE_BUDGET + 8):
        arcs[f"Amount_GDP_Sector{i:03d}"] = _amount(
            constraintProperties=("activitySource", "economicSector"),
            activitySource=("GrossDomesticProduction",),
            economicSector=(f"S{i:03d}",),
        )
    return arcs


@pytest.mark.parametrize("bare_total", ["Amount_GDP", "Nominal_Amount_GDP"])
def test_a_root_shaped_suspect_is_reprobed_wherever_its_dcid_sorts(bare_total: str):
    """`Amount_GDP` sorts before the sector siblings and `Nominal_Amount_GDP` after them.
    Either takes the first re-probe slot, so the unread excess is nine siblings."""
    reader = FakeMemberArcReader(arcs=_gdp_family(bare_total))

    group = enumerate_members(five_tuple=_PER_CAPITA_ASK, slots=_GDP_SLOTS, graph=reader)

    assert [member.stat_var for member in group.members] == ["Amount_GDP_PerCapita"]
    assert group.root_confirmed is True
    assert group.inconsistent_candidates == tuple(
        f"Amount_GDP_Sector{i:03d}" for i in range(_REPROBE_BUDGET - 1, _REPROBE_BUDGET + 8)
    )
    assert group.undismissed_candidates == ()
