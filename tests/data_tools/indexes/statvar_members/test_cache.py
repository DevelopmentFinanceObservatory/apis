"""`MemberEnumerator`'s shared member-group cache: hits, generation keying and lifetime,
query keying, the one member cap, single flight and the group it hands its waiters, uncached
deadline refusals and unsettled groups, cached settled groups beside dismissed inconsistent
candidates, and the weight bound.

Every DFO family of the recorded release's slice walks the release's graph reader to the group a
walk of the graph finds, a family with a base member walks the graph, a walk refuses with no
release bound, and a swap keys afresh."""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any, cast

import pytest

from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_data_tools.datacommons.graph.wire.arcs import parse_arcs
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import ArcTablesBuilder
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import served_arcs
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator, weight
from dfo_data_tools.indexes.statvar_members.digest import member_digest, member_family_of
from dfo_data_tools.indexes.statvar_members.enumerate import REPROBE_BUDGET
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DEFAULT_MEMBER_CAP,
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberReadDeadline,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.platform.generation.config import (
    GRAPH_CACHE_MAX_AGE_SECONDS,
    GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS,
)
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from dfo_data_tools.release.serving.service import Release, ReleaseService
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue
from tests.data_tools.indexes.origin_catalogue.support import build_labelled
from tests.data_tools.indexes.statvar_members.conftest import (
    KENYA_LIFE_EXPECTANCY_ARCS,
    FakeMemberArcReader,
    FakeSubjectPage,
    FlakyMemberArcReader,
    kenya_reader,
)
from tests.data_tools.release.recorded import recorded_dfo_arcs
from tests.data_tools.release.support import (
    SECOND_VIEW_RELEASES,
    open_view_release,
    origin_release,
    release_at_revision,
)

_KENYA_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)
_UNBOUND = {"gender": ("unbound",)}
_COUNT_FIVE_TUPLE = FiveTuple(
    population_type="Person", measured_property="count", stat_type="measuredValue"
)


def _thirty_bucket_reader() -> FakeMemberArcReader:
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
    return FakeMemberArcReader(arcs=arcs)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _kenya(
    enumerator: MemberEnumerator,
    reader: FakeMemberArcReader,
    *,
    stamp_key: str = "rev1",
    **query: Any,
) -> MemberGroup:
    query.setdefault("slots", _UNBOUND)
    return enumerator.enumerate(
        graph=reader,
        stamp_key=stamp_key,
        five_tuple=_KENYA_FIVE_TUPLE,
        **query,
    )


def test_member_group_cache_hit_skips_every_graph_call():
    reader = kenya_reader()
    enumerator = MemberEnumerator()
    _kenya(enumerator, reader)
    calls_after_first = dict(reader.calls)

    _kenya(enumerator, reader)

    assert reader.calls == calls_after_first


def test_a_new_stamp_key_walks_again_and_the_old_key_still_hits():
    reader = kenya_reader()
    enumerator = MemberEnumerator()
    _kenya(enumerator, reader, stamp_key="rev1")

    _kenya(enumerator, reader, stamp_key="rev2")
    assert reader.calls["node_subjects"] == 2

    _kenya(enumerator, reader, stamp_key="rev1")
    assert reader.calls["node_subjects"] == 2


@pytest.mark.parametrize(
    ("stamp_key", "lifetime"),
    [
        ("rev1", GRAPH_CACHE_MAX_AGE_SECONDS),
        (UNKNOWN_KEY, GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS),
        (f"{UNKNOWN_KEY}@build7", GRAPH_CACHE_UNKNOWN_GENERATION_MAX_AGE_SECONDS),
    ],
)
def test_an_entry_lives_for_its_stamp_keys_lifetime(stamp_key: str, lifetime: int):
    reader = kenya_reader()
    clock = _FakeClock()
    enumerator = MemberEnumerator(timer=clock)
    _kenya(enumerator, reader, stamp_key=stamp_key)

    clock.now = lifetime - 1
    _kenya(enumerator, reader, stamp_key=stamp_key)
    assert reader.calls["node_subjects"] == 1

    clock.now = lifetime + 1
    _kenya(enumerator, reader, stamp_key=stamp_key)
    assert reader.calls["node_subjects"] == 2


@pytest.mark.parametrize(
    "second",
    [
        {"slots": {"gender": ("value", "Male")}},
        {"readings": {"gender": "not_declared"}},
        {"extra_candidates": ("LifeExpectancy_Person_Male",)},
        {"role_keys": ("observationAbout",)},
        {"open_role_keys": ("origin",)},
        {"subject_ceiling": 20_000},
    ],
    ids=[
        "slots",
        "readings",
        "extra_candidates",
        "role_keys",
        "open_role_keys",
        "subject_ceiling",
    ],
)
def test_each_query_field_keys_its_own_entry(second: dict[str, Any]):
    reader = kenya_reader()
    enumerator = MemberEnumerator(max_page_weight=0)
    _kenya(enumerator, reader)

    _kenya(enumerator, reader, **second)

    assert reader.calls["node_subjects"] == 2


class _PageCountingReader(FakeMemberArcReader):
    """A Kenya reader that keeps the dcids of each forward read, to count page reads."""

    def __init__(
        self,
        arcs: Mapping[str, Mapping[str, tuple[str, ...]]] | None = None,
        *,
        source_key: str = "fake",
    ) -> None:
        super().__init__(
            arcs=arcs if arcs is not None else KENYA_LIFE_EXPECTANCY_ARCS, source_key=source_key
        )
        self.forward_reads: list[tuple[str, ...]] = []

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self.forward_reads.append(tuple(dcids))
        return super().node_arcs_many(dcids, properties=properties)

    def page_reads(self) -> int:
        """Reverse reads, and forward reads of all five Kenya subjects at once."""
        return self.calls["node_subjects"] + sum(len(read) == 5 for read in self.forward_reads)


@pytest.mark.parametrize(
    ("second", "page_reads"),
    [
        ({"readings": {"gender": "not_declared"}}, 2),
        ({"extra_candidates": ("LifeExpectancy_Person_Male",)}, 2),
        ({"extra_candidates": ("LifeExpectancy_Person_Female_Off_Page",)}, 2),
        ({"role_keys": ("observationAbout",)}, 2),
        ({"open_role_keys": ("origin",)}, 2),
        ({"subject_ceiling": 20_000}, 2),
        ({"slots": {"gender": ("set", ("Male", "Female"))}}, 2),
        ({"slots": {"gender": ("value", "Male")}}, 3),
        ({"slots": {"gender": ("unbound",), "age": ("unbound",)}}, 4),
        ({"stamp_key": "rev2"}, 4),
        ({"source_key": "other"}, 2),
    ],
    ids=[
        "readings",
        "seed-on-page",
        "seed-off-page",
        "role_keys",
        "open_role_keys",
        "subject_ceiling",
        "set-binding",
        "value-binding",
        "slot-properties",
        "stamp_key",
        "source_key",
    ],
)
def test_a_stored_page_serves_its_family_s_other_queries_without_a_page_read(
    second: dict[str, Any], page_reads: int
):
    """A page read depends on the five-tuple, the `value` filters, the properties read, the
    generation and the reader's backends, so a query differing in anything else walks over the
    stored page: its reverse read and page batch read are not repeated, and its group is the one
    a live walk finds. A reader of other backends (`source_key`) shares neither the page nor
    the group, so it reads its own page."""
    reader = _PageCountingReader()
    enumerator = MemberEnumerator()
    _kenya(enumerator, reader)
    assert reader.page_reads() == 2

    query = dict(second)
    if "source_key" in query:
        reader = _PageCountingReader(source_key=query.pop("source_key"))
    served = _kenya(enumerator, reader, **query)

    assert reader.page_reads() == page_reads
    assert served == _kenya(MemberEnumerator(), kenya_reader(), **query)


def test_the_full_read_deadline_stays_out_of_the_key():
    reader = kenya_reader()
    enumerator = MemberEnumerator()
    _kenya(enumerator, reader, deadline=time.monotonic() + 60)

    _kenya(enumerator, reader, deadline=time.monotonic() + 60, full_read_deadline=1e12)

    assert reader.calls["node_subjects"] == 1


def test_the_enumerator_walks_under_its_one_member_cap():
    assert MemberEnumerator().member_cap == DEFAULT_MEMBER_CAP
    enumerator = MemberEnumerator(member_cap=25)

    with pytest.raises(MemberEnumerationTooLarge) as exc_info:
        enumerator.enumerate(
            graph=_thirty_bucket_reader(), stamp_key="rev1", five_tuple=_COUNT_FIVE_TUPLE, slots={}
        )

    assert (exc_info.value.count, exc_info.value.member_cap) == (30, 25)


def test_a_deadline_refusal_is_not_cached():
    reader = kenya_reader()
    enumerator = MemberEnumerator()

    with pytest.raises(MemberReadDeadline):
        _kenya(enumerator, reader, deadline=time.monotonic() - 1)
    group = _kenya(enumerator, reader)

    assert [member.stat_var for member in group.members] == ["LifeExpectancy_Person"]
    assert reader.calls["node_subjects"] == 1


def _with(dcid: str, **arcs: tuple[str, ...]) -> dict[str, dict[str, tuple[str, ...]]]:
    return {**KENYA_LIFE_EXPECTANCY_ARCS, dcid: {**KENYA_LIFE_EXPECTANCY_ARCS[dcid], **arcs}}


_TWO_GENDERS = _with("LifeExpectancy_Person_Male", gender=("Male", "Female"))

_MALE: dict[str, SlotBinding] = {"gender": ("value", "Male")}
"""A binding under which no root is confirmed, so a `_TWO_GENDERS` walk refuses."""


@pytest.mark.parametrize(
    ("arcs", "slots", "refusal", "cached"),
    [
        (_TWO_GENDERS, _MALE, MultiValuedConstraint, True),
        (_TWO_GENDERS, {"gender": ("set", ("Female", "Male"))}, MultiValuedConstraint, True),
        (_TWO_GENDERS, {"gender": ("set", ("Male",))}, MultiValuedConstraint, True),
        (
            _with(
                "LifeExpectancy_Person_Male",
                observationProperties=("observationAbout", "observationDate"),
            ),
            _UNBOUND,
            DegenerateObservationProperties,
            True,
        ),
        (
            _with("LifeExpectancy_Person_Male", gender=("Male", UNRESOLVED_NODE)),
            _MALE,
            MultiValuedConstraint,
            True,
        ),
    ],
    ids=[
        "multi-valued",
        "multi-valued-each-value-bound",
        "multi-valued-one-value-bound",
        "degenerate-roles",
        "unresolved-value",
    ],
)
def test_a_refusal_resting_on_present_arcs_is_cached(
    arcs: dict[str, dict[str, tuple[str, ...]]],
    slots: dict[str, SlotBinding],
    refusal: type[Exception],
    cached: bool,
):
    """A read can drop an arc but never add one, so a refusal that rests on arcs a read
    showed is a fact of the generation: the next call raises it again without a read. Two
    values under a binding admitting only one refuse whatever their order, so that refusal is
    such a fact too, and so is a value the graph could not resolve: the marker is graph
    content a read under the same generation returns again."""
    reader = FakeMemberArcReader(arcs=arcs)
    enumerator = MemberEnumerator()

    with pytest.raises(refusal) as first:
        _kenya(enumerator, reader, slots=slots)
    with pytest.raises(refusal) as second:
        _kenya(enumerator, reader, slots=slots)

    assert reader.calls["node_subjects"] == (1 if cached else 2)
    assert str(second.value) == str(first.value)
    assert second.value is not first.value


@pytest.mark.parametrize(
    ("missing", "budget", "cached"),
    [
        ({"drop_always": {"LifeExpectancy_Person_Male": "statType"}}, 0, False),
        ({"drop_always": {"LifeExpectancy_Person_Male": "statType"}}, REPROBE_BUDGET, True),
        ({"empty_always": ["LifeExpectancy_Person_Male"]}, REPROBE_BUDGET, True),
    ],
    ids=["dropped-arc-past-the-budget", "dropped-arc-read-alone", "no-node"],
)
def test_a_group_whose_reads_left_a_candidate_undismissed_is_cached_only_when_settled(
    monkeypatch: pytest.MonkeyPatch, missing: dict[str, Any], budget: int, cached: bool
):
    """A forward read that drops a member's arcs leaves it inconsistent, and without a root
    nothing dismisses it. Past the re-probe budget it rests on a batch read, a fact of that
    read, not of the generation, so the next call reads the graph again. A read alone that
    drops the arc too contradicts the reverse index, which named the member under it, and a
    read with no probe budget that finds no node is as trusted as a read alone: a later
    walk reads the same, so those groups are stored."""
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", budget)
    flaky = FlakyMemberArcReader(arcs=KENYA_LIFE_EXPECTANCY_ARCS, **missing)
    healthy = kenya_reader()
    enumerator = MemberEnumerator()
    male = {"gender": ("value", "Male")}

    unsettled = _kenya(enumerator, flaky, slots=male)
    assert unsettled.undismissed_candidates == ("LifeExpectancy_Person_Male",)
    assert unsettled.undismissed_rereadable is not cached
    warm = _kenya(enumerator, healthy, slots=male)

    assert healthy.calls["node_subjects"] == (0 if cached else 1)
    if cached:
        assert warm is unsettled
    else:
        assert [member.stat_var for member in warm.members] == ["LifeExpectancy_Person_Male"]


@pytest.mark.parametrize(
    ("missing", "budget", "cached"),
    [
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, 0, False),
        ({"drop_always": {"LifeExpectancy_Person": "statType"}}, REPROBE_BUDGET, True),
        ({"empty_always": ["LifeExpectancy_Person"]}, REPROBE_BUDGET, True),
    ],
    ids=["root-past-the-reprobe-budget", "root-read-alone-contradicts", "root-read-as-no-node"],
)
def test_a_refusal_resting_on_a_root_a_read_missed_is_cached_only_when_settled(
    monkeypatch: pytest.MonkeyPatch, missing: dict[str, Any], budget: int, cached: bool
):
    """Every forward read of the root `LifeExpectancy_Person` misses it, so no root
    dominates the two-gender breakdown. A batch read that drops the root's `statType` arc
    settles nothing, so past the re-probe budget a fresh read can return the root and set
    the breakdown aside: the walk returns the root among its undismissed candidates, a later
    walk can settle, and neither the group nor its page is stored. A read alone that drops
    the arc too contradicts the reverse index, and a read with no probe budget that finds no
    node is as trusted as a read alone, so the walk refuses the breakdown, a settled refusal
    it stores."""
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", budget)
    arcs = _with("LifeExpectancy_Person_Male", gender=("Male", "Female"))
    missing_root = FlakyMemberArcReader(arcs=arcs, **missing)
    enumerator = MemberEnumerator()

    with pytest.raises(MultiValuedConstraint) if cached else nullcontext():
        first = _kenya(enumerator, missing_root)
    healthy = FakeMemberArcReader(arcs=arcs)
    with pytest.raises(MultiValuedConstraint) if cached else nullcontext():
        warm = _kenya(enumerator, healthy)

    assert healthy.calls["node_subjects"] == (0 if cached else 1)
    if not cached:
        assert "LifeExpectancy_Person" in first.undismissed_candidates
        assert first.undismissed_rereadable
    if not cached:
        assert [member.stat_var for member in warm.members] == ["LifeExpectancy_Person"]
        assert warm.multi_valued_candidates == ("LifeExpectancy_Person_Male",)


_RACE_SPLIT = "Count_Person_Female_RaceA"


def _count_family(
    race: tuple[str, ...], roles: tuple[str, ...] = ()
) -> dict[str, dict[str, tuple[str, ...]]]:
    shared = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("count",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "observationProperties": roles,
    }
    return {
        "Count_Person_Female": {
            **shared,
            "constraintProperties": ("gender",),
            "gender": ("Female",),
        },
        _RACE_SPLIT: {
            **shared,
            "constraintProperties": ("gender", "race"),
            "gender": ("Female",),
            "race": race,
        },
    }


@pytest.mark.parametrize(
    ("roles", "dropped"),
    [((), False), (("destination",), True)],
    ids=["subject-only", "split-roles-dropped"],
)
def test_a_family_resting_on_an_unresolved_value_is_unstated_and_cached(
    roles: tuple[str, ...], dropped: bool
):
    """The root dominates the race split, whose `race` arc holds `RaceA` and a target the
    graph could not resolve. The root answers and the family is unstated. The marker is graph
    content a read under the same generation returns again, so the group is stored and the
    next call reads no graph. A new generation that resolves the target to `RaceA` counts
    the split in the family. A batch read that drops the split's roles shows nothing about
    them, so the elected destination class may cover it and the family stays unstated."""
    slots: dict[str, SlotBinding] = {"gender": ("value", "Female"), "race": ("unbound",)}
    role_keys = roles
    enumerator = MemberEnumerator()

    def walk(reader: FakeMemberArcReader, stamp_key: str) -> MemberGroup:
        return enumerator.enumerate(
            graph=reader,
            stamp_key=stamp_key,
            five_tuple=_COUNT_FIVE_TUPLE,
            slots=slots,
            role_keys=role_keys,
        )

    unresolved_reader = FlakyMemberArcReader(
        arcs=_count_family(("RaceA", UNRESOLVED_NODE), roles),
        drop_always={_RACE_SPLIT: "observationProperties"} if dropped else None,
    )
    unresolved = walk(unresolved_reader, "rev1")
    calls_after_first = dict(unresolved_reader.calls)
    again = walk(unresolved_reader, "rev1")
    resolved = walk(FakeMemberArcReader(arcs=_count_family(("RaceA",), roles)), "rev2")

    assert [member.stat_var for member in unresolved.members] == ["Count_Person_Female"]
    assert unresolved.stated_family is None
    assert again is unresolved
    assert unresolved_reader.calls == calls_after_first
    assert resolved.stated_family == {"Count_Person_Female", _RACE_SPLIT}
    family = member_family_of(resolved.stated_family)
    assert (family.count, family.digest) == (2, member_digest(["Count_Person_Female", _RACE_SPLIT]))


class _VanishingReader(FakeMemberArcReader):
    """Reads `vanish` in a batch, but finds no node for it read alone."""

    def __init__(self, *, vanish: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._vanish = vanish

    def node_arcs_many(self, dcids, **kwargs):
        if list(dcids) == [self._vanish]:
            self.count("node_arcs_many")
            return {self._vanish: None}
        return super().node_arcs_many(dcids, **kwargs)


_MALE_CONFLICT = "LifeExpectancy_Person_Male_Conflicted"


@pytest.mark.parametrize("budget", [0, 16], ids=["past-the-role-budget", "no-node"])
def test_a_root_keyed_conflict_whose_roles_stay_unread_is_left_to_a_later_walk(
    monkeypatch: pytest.MonkeyPatch, budget: int
):
    """Beside the Male root sits a two-gender candidate of the root's keys, whose subject-only
    roles no batch read can show. Past the role budget its roles rest on that batch read,
    and a read alone that finds no node for a candidate a batch read showed settles nothing
    either, so the walk leaves it undismissed for a later walk, which the cache does not
    store, and raises no refusal."""
    monkeypatch.setattr(
        "dfo_data_tools.indexes.statvar_members.enumerate.ROLE_PROBE_BUDGET", budget
    )
    arcs = {
        **KENYA_LIFE_EXPECTANCY_ARCS,
        _MALE_CONFLICT: {
            **KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_Male"],
            "gender": ("Male", "Female"),
        },
    }
    reader = _VanishingReader(vanish=_MALE_CONFLICT, arcs=arcs)
    enumerator = MemberEnumerator()
    male = {"gender": ("value", "Male")}

    for _ in range(2):
        group = _kenya(enumerator, reader, slots=male)
        assert group.undismissed_candidates == (_MALE_CONFLICT,)
        assert group.undismissed_rereadable

    assert reader.calls["node_subjects"] == 2


def _sector_reader() -> FakeMemberArcReader:
    """A GDP root under an unresolved denominator beside one more sector series than
    `REPROBE_BUDGET` re-probes. Each sector series reads no denominator, so it is an
    absence suspect, and the ones past the budget stay inconsistent."""
    shared = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("EconomicActivity",),
        "measuredProperty": ("amount",),
        "statType": ("measuredValue",),
        "measurementQualifier": ("Nominal",),
        "observationProperties": (),
        "activitySource": ("GrossDomesticProduction",),
    }
    arcs = {
        "Amount_Gdp_Nominal_PerCapita": {
            **shared,
            "measurementDenominator": (UNRESOLVED_NODE,),
            "constraintProperties": ("activitySource",),
        },
        **{
            f"Amount_Gdp_Nominal_Sector{i:02d}": {
                **shared,
                "measurementDenominator": (),
                "constraintProperties": ("activitySource", "economicSector"),
                "economicSector": (f"Sector{i:02d}",),
            }
            for i in range(REPROBE_BUDGET + 1)
        },
    }
    return FakeMemberArcReader(arcs=arcs)


def test_a_settled_group_with_inconsistent_candidates_its_root_dismisses_is_cached():
    """Candidates the walk could not re-probe stay inconsistent, and a confirmed root whose
    keys they exceed dismisses each one, so the group is settled and the next call reads it
    from the cache. Unstored, every concurrent walk of the key would run in turn behind the
    single-flight lock."""
    reader = _sector_reader()
    enumerator = MemberEnumerator()

    def walk() -> MemberGroup:
        return enumerator.enumerate(
            graph=reader,
            stamp_key="rev1",
            five_tuple=FiveTuple(
                population_type="EconomicActivity",
                measured_property="amount",
                stat_type="measuredValue",
                measurement_qualifier="Nominal",
                denominator_unresolved=True,
            ),
            slots={"activitySource": ("value", "GrossDomesticProduction")},
        )

    first = walk()
    calls_after_first = dict(reader.calls)
    assert first.inconsistent_candidates
    assert first.undismissed_candidates == ()
    assert [member.stat_var for member in first.members] == ["Amount_Gdp_Nominal_PerCapita"]

    assert walk() is first
    assert reader.calls == calls_after_first


def test_the_weight_bound_evicts_the_least_recently_used_group():
    reader = _thirty_bucket_reader()
    # Each group weighs 31, one plus its 30-dcid family, so the bound holds one.
    enumerator = MemberEnumerator(max_weight=40, max_page_weight=0)

    def walk(stamp_key: str) -> None:
        enumerator.enumerate(
            graph=reader, stamp_key=stamp_key, five_tuple=_COUNT_FIVE_TUPLE, slots={}
        )

    walk("rev1")
    walk("rev2")
    walk("rev2")
    assert reader.calls["node_subjects"] == 2

    walk("rev1")
    assert reader.calls["node_subjects"] == 3


def test_a_group_weighs_its_family_and_both_set_aside_candidate_lists():
    group = MemberGroup(
        five_tuple=_COUNT_FIVE_TUPLE,
        members=(),
        family=("Count_Person",),
        candidates_considered=6,
        candidate_cap=10,
        truncated=False,
        proven_complete=True,
        root_confirmed=True,
        multi_valued_candidates=("Count_Person_A", "Count_Person_B"),
        stub_candidates=("Count_Person_C", "Count_Person_D", "Count_Person_E"),
    )

    assert weight(group) == 1 + 1 + 2 + 3


class _GatedReader(FlakyMemberArcReader):
    """A reader of the Kenya arcs whose reverse reads wait for `release`, so a walk can be
    held in flight. `empty_always` empties those dcids' forward reads, `drop_always` drops
    those arcs from them, and `fail_first` fails
    the first reverse read once released."""

    def __init__(
        self,
        *,
        empty_always: Sequence[str] = (),
        drop_always: Mapping[str, str] | None = None,
        arcs: Mapping[str, Mapping[str, tuple[str, ...]]] = KENYA_LIFE_EXPECTANCY_ARCS,
        fail_first: bool = False,
    ) -> None:
        super().__init__(arcs=arcs, empty_always=empty_always, drop_always=drop_always)
        self.entered = threading.Event()
        self.release = threading.Event()
        self._fail_next = fail_first

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> FakeSubjectPage:
        page = super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results
        )
        self.entered.set()
        assert self.release.wait(timeout=5)
        if self._fail_next:
            self._fail_next = False
            raise ConnectionError("graph read failed")
        return page


def test_two_concurrent_misses_on_one_key_run_one_enumeration():
    """The second call starts while the first is inside its walk. With single flight it waits
    for the first and reads its group; without, it reaches the reader within the 0.2 s the
    test holds the first walk open."""
    reader = _GatedReader()
    enumerator = MemberEnumerator()
    results: list[MemberGroup] = []

    def call() -> None:
        results.append(_kenya(enumerator, reader))

    # Each thread runs in a copy of the test's context, as a request pool's do, so a walk
    # reads the bound release.
    first = threading.Thread(target=contextvars.copy_context().run, args=(call,))
    first.start()
    assert reader.entered.wait(timeout=5)
    second = threading.Thread(target=contextvars.copy_context().run, args=(call,))
    second.start()
    time.sleep(0.2)
    reader.release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert reader.calls["node_subjects"] == 1
    assert len(results) == 2
    assert results[0] is results[1]


def test_a_call_waiting_on_an_uncached_walk_takes_its_group(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """A group with an undismissed candidate the re-probe budget left is not stored, yet the
    call that waited on its walk takes it rather than walking in turn behind the flight
    lock, and logs it taken from the flight."""
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", 0)
    caplog.set_level(logging.INFO, logger="dfo_data_tools.indexes.statvar_members.cache")
    reader = _GatedReader(drop_always={"LifeExpectancy_Person_Male": "statType"})
    enumerator = MemberEnumerator()
    male = {"gender": ("value", "Male")}
    results: list[MemberGroup] = []

    def call() -> None:
        results.append(_kenya(enumerator, reader, slots=male))

    first = threading.Thread(target=contextvars.copy_context().run, args=(call,))
    first.start()
    assert reader.entered.wait(timeout=5)
    second = threading.Thread(target=contextvars.copy_context().run, args=(call,))
    second.start()
    time.sleep(0.2)
    reader.release.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert reader.calls["node_subjects"] == 1
    assert len(results) == 2
    assert results[0] is results[1]
    assert results[0].undismissed_candidates == ("LifeExpectancy_Person_Male",)
    assert [walk["cache"] for walk in _logged_walks(caplog)] == ["miss", "flight"]


def _concurrently(first: Callable[[], object], second: Callable[[], object], reader) -> list:
    """Run `first` until its reverse read is held, start `second`, give it 0.2 s to reach the
    reader, then let both finish. Returns each call's group or exception, in order."""
    results: list[object] = [None, None]

    def call(index: int, walk: Callable[[], object]) -> None:
        try:
            results[index] = walk()
        except Exception as exc:
            results[index] = exc

    # Each thread runs in a copy of the test's context, as a request pool's do, so a walk
    # reads the bound release.
    threads = [
        threading.Thread(target=contextvars.copy_context().run, args=(call, index, walk))
        for index, walk in enumerate((first, second))
    ]
    threads[0].start()
    assert reader.entered.wait(timeout=5)
    threads[1].start()
    time.sleep(0.2)
    reader.release.set()
    for thread in threads:
        thread.join(timeout=5)
    return results


def test_a_call_waiting_on_a_refusing_walk_raises_its_refusal_without_walking():
    reader = _GatedReader(arcs=_TWO_GENDERS)
    enumerator = MemberEnumerator()

    first, second = _concurrently(
        lambda: _kenya(enumerator, reader, slots=_MALE),
        lambda: _kenya(enumerator, reader, slots=_MALE),
        reader,
    )

    assert reader.calls["node_subjects"] == 1
    assert isinstance(first, MultiValuedConstraint)
    assert isinstance(second, MultiValuedConstraint)
    assert str(second) == str(first)


@pytest.mark.parametrize(
    ("fail_first", "page_reads"), [(False, 1), (True, 2)], ids=["recorded", "read-failed"]
)
def test_a_call_waiting_on_a_page_read_walks_over_that_page(fail_first: bool, page_reads: int):
    """A query of the same family with other seeds waits on the walk reading the page it
    needs, then walks over that page without reading it again. When that walk fails before
    recording the page, the waiting call reads the page itself."""
    reader = _GatedReader(fail_first=fail_first)
    enumerator = MemberEnumerator()
    seeds = ("LifeExpectancy_Person_Male",)

    first, second = _concurrently(
        lambda: _kenya(enumerator, reader),
        lambda: _kenya(enumerator, reader, extra_candidates=seeds),
        reader,
    )

    assert reader.calls["node_subjects"] == page_reads
    if fail_first:
        assert isinstance(first, ConnectionError)
    else:
        assert first == _kenya(MemberEnumerator(), kenya_reader())
    assert second == _kenya(MemberEnumerator(), kenya_reader(), extra_candidates=seeds)


class _GatedAfterPageReader(FakeMemberArcReader):
    """A Kenya reader whose first single-dcid forward read, which the walk makes after its
    page read, waits for `release`, so a walk can be held in flight past its page read."""

    def __init__(self) -> None:
        super().__init__(arcs=KENYA_LIFE_EXPECTANCY_ARCS)
        self.entered = threading.Event()
        self.release = threading.Event()

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        if len(dcids) == 1 and not self.entered.is_set():
            self.entered.set()
            assert self.release.wait(timeout=5)
        return super().node_arcs_many(dcids, properties=properties)


def test_a_call_waiting_on_a_page_read_returns_while_the_reading_walk_runs_on():
    """The waiting call needs only the page, so it walks over it once recorded, within its
    own deadline, while the walk that read it is still held after its page read."""
    reader = _GatedAfterPageReader()
    enumerator = MemberEnumerator()
    seeds = ("LifeExpectancy_Person_Male",)
    first = threading.Thread(
        target=contextvars.copy_context().run, args=(lambda: _kenya(enumerator, reader),)
    )
    first.start()
    assert reader.entered.wait(timeout=5)

    try:
        second = _kenya(enumerator, reader, extra_candidates=seeds, deadline=time.monotonic() + 0.5)
        assert first.is_alive()
    finally:
        reader.release.set()
        first.join(timeout=5)
    assert reader.calls["node_subjects"] == 1
    assert second == _kenya(MemberEnumerator(), kenya_reader(), extra_candidates=seeds)


@pytest.mark.parametrize(
    ("deadline_in_s", "request_in_s", "full_read_in_s", "seeds"),
    [
        (0.05, None, None, ()),
        (8.0, 0.05, None, ()),
        (None, 0.05, None, ()),
        (0.05, None, 8.0, ("LifeExpectancy_Person_Male",)),
    ],
    ids=["own-deadline", "request-nearer", "request-only", "page-read-past-the-first-page"],
)
def test_a_waiting_call_refuses_at_the_nearer_of_its_deadline_and_the_request_s(
    deadline_in_s: float | None,
    request_in_s: float | None,
    full_read_in_s: float | None,
    seeds: tuple[str, ...],
):
    """A call joining a walk in flight stops waiting at its own deadline or the bound request
    deadline (`bounded_deadline`), whichever comes first, so a fail-open budget bounds it
    whatever deadline it passes. A call with other seeds waits on the page read alone, and
    stops at its first-page deadline however late its full read may run, since its walk over
    a page recorded past that deadline would refuse at its first read."""
    reader = _GatedReader()
    enumerator = MemberEnumerator()
    first = threading.Thread(
        target=contextvars.copy_context().run, args=(lambda: _kenya(enumerator, reader),)
    )
    first.start()
    assert reader.entered.wait(timeout=5)

    started = time.monotonic()
    deadline = None if deadline_in_s is None else started + deadline_in_s
    full_read_deadline = None if full_read_in_s is None else started + full_read_in_s
    bound = nullcontext() if request_in_s is None else request_deadline(started + request_in_s)
    try:
        with bound, pytest.raises(MemberReadDeadline) as exc_info:
            _kenya(
                enumerator,
                reader,
                deadline=deadline,
                full_read_deadline=full_read_deadline,
                extra_candidates=seeds,
            )
        waited = time.monotonic() - started
    finally:
        reader.release.set()
        first.join(timeout=5)
    assert waited < 1.0
    assert (exc_info.value.candidates_considered, exc_info.value.candidate_cap) == (0, 4_000)
    assert reader.calls["node_subjects"] == 1


def test_a_call_joining_a_walk_in_a_fail_open_scope_returns_within_its_budget():
    """Search's nearest-real walks join the shared walk under an 8 s bound of their own
    inside a fail-open scope of a fraction of that. The join ends at the scope's budget, which
    has run out, so the scope drops it and notes no lost read."""
    reader = _GatedReader()
    enumerator = MemberEnumerator()
    first = threading.Thread(
        target=contextvars.copy_context().run, args=(lambda: _kenya(enumerator, reader),)
    )
    first.start()
    assert reader.entered.wait(timeout=5)

    started = time.monotonic()
    try:
        with (
            request_deadline(started + 60),
            recording_degraded_reads() as lost,
            fail_open_reads("member walk", budget_s=0.05),
        ):
            _kenya(enumerator, reader, deadline=started + 8)
        waited = time.monotonic() - started
    finally:
        reader.release.set()
        first.join(timeout=5)
    assert waited < 1.0
    assert lost.reads == []


def _logged_walks(caplog: pytest.LogCaptureFixture) -> list[dict[str, str]]:
    """The fields of each `statvar_members.walk` line, by name."""
    return _logged(caplog, "statvar_members.walk")


def _logged(caplog: pytest.LogCaptureFixture, event: str) -> list[dict[str, str]]:
    """The fields of each INFO line of `dfo_data_tools.indexes.statvar_members.cache` that opens with `event`."""
    return [
        dict(field.split("=", 1) for field in words[1:])
        for record in caplog.records
        if record.name == "dfo_data_tools.indexes.statvar_members.cache"
        and record.levelno == logging.INFO
        and (words := record.getMessage().split())[0] == event
    ]


def test_each_walk_logs_one_info_line_naming_how_the_cache_served_it(
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO, logger="dfo_data_tools.indexes.statvar_members.cache")
    enumerator = MemberEnumerator()
    reader = kenya_reader()
    refusing = FakeMemberArcReader(arcs=_TWO_GENDERS)
    seeds = ("LifeExpectancy_Person_Male",)

    _kenya(enumerator, reader, spec_id="sp_kenya")
    _kenya(enumerator, reader, spec_id="sp_kenya")
    _kenya(enumerator, reader, spec_id="sp_kenya", extra_candidates=seeds)
    for _ in range(2):
        with pytest.raises(MultiValuedConstraint):
            _kenya(enumerator, refusing, stamp_key="rev2", slots=_MALE)
    _kenya(MemberEnumerator(max_page_weight=1), reader, spec_id="sp_kenya")

    assert [
        (page["action"], page["reason"]) for page in _logged(caplog, "statvar_members.page")
    ] == [("skipped", "over-cap")]
    walks = _logged_walks(caplog)[:5]
    assert [walk["cache"] for walk in walks] == ["miss", "hit", "page-hit", "miss", "refusal-hit"]
    assert {
        name: walks[0][name]
        for name in (
            "spec_id",
            "five_tuple",
            "truncated",
            "proven_complete",
            "full_read",
            "multi_valued",
            "multi_valued_examples",
        )
    } == {
        "spec_id": "sp_kenya",
        # The index holds no life expectancy variable and none of people.
        "five_tuple": "unindexed/unindexed/measuredValue/-/-",
        "truncated": "False",
        "proven_complete": "True",
        "full_read": "False",
        "multi_valued": "0",
        "multi_valued_examples": "-",
    }
    assert {walk["outcome"] for walk in walks[:3]} == {"settled"}
    assert [(walk["outcome"], walk["stat_var"], walk["property"]) for walk in walks[3:]] == [
        ("MultiValuedConstraint", "LifeExpectancy_Person_Male", "gender")
    ] * 2


_POSITIONS = FiveTuple(
    population_type="FinancialPosition",
    measured_property="amount",
    stat_type="measuredValue",
    measurement_qualifier="Nominal",
    measurement_denominator="Count_Person",
)
_REFUSALS = (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
"""The refusals a walk raises for its family, which the release's walk must raise alike."""
_BASE_POSITION = "Amount_FinancialPosition_Base_Nominal_AsAFractionOf_Count_Person"
"""A base variable of `_POSITIONS`, a family the recorded release otherwise holds whole."""


@pytest.fixture(scope="module")
def recorded_slice() -> tuple[dict[str, dict[str, tuple[str, ...]]], CatalogueSnapshot]:
    """The recorded slice's DFO variables and `_BASE_POSITION` as our graph answers them, and a
    catalogue holding the DFO variables and that base variable as the catalogue job reads them."""
    builder = ArcTablesBuilder()
    read = recorded_dfo_arcs(builder)
    # The nodes the catalogue job holds for the DFO variables' denominators.
    for denominator in sorted(
        {
            arc.dcid
            for rows in builder.table("dfo").values()
            for arc in rows
            if arc.property == "measurementDenominator"
            and arc.dcid is not None
            and arc.dcid not in read.variables
        }
        - {"Count_Person"}
    ):
        builder.add("schema", denominator, None)
    builder.add("base", "Count_Person", {"typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]}})
    builder.add(
        "base",
        _BASE_POSITION,
        {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "populationType": {"nodes": [{"dcid": "FinancialPosition"}]},
            "measuredProperty": {"nodes": [{"dcid": "amount"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
            "measurementDenominator": {"nodes": [{"dcid": "Count_Person"}]},
            "observationProperties": {"nodes": [{"dcid": "financingRecipient"}]},
        },
    )
    variables = {
        dcid: rows
        for table in ("dfo", "base")
        for dcid, rows in builder.table(table).items()
        if dcid != "Count_Person"
    }
    properties = sorted({arc.property for rows in variables.values() for arc in rows})
    graph = {
        dcid: parse_arcs(served_arcs(rows), properties, mark_unresolved=True)
        for dcid, rows in variables.items()
    }
    return graph, restrictive_catalogue(dfo_variables=read.variables, arcs=build_labelled(builder))


def _five_tuple(key: FamilyKey) -> FiveTuple:
    return FiveTuple(
        population_type=key.population_type or None,
        measured_property=key.measured_property or None,
        stat_type=key.stat_type or None,
        measurement_qualifier=key.measurement_qualifier,
        measurement_denominator=key.measurement_denominator,
        denominator_unresolved=key.denominator_unresolved,
    )


def test_every_dfo_family_walks_the_release_to_the_group_the_graph_gives(
    recorded_slice, tmp_path: Path
) -> None:
    """Each family's walk with every slot unbound and with each property bound to each of its
    values, members, family and order included, reads the graph for none of them. The graph's
    group is the one a walk finds under a release holding no DFO variable."""
    variables, catalogue = recorded_slice
    release = open_view_release(tmp_path)
    queries = []
    for key, summary in release.origin.families.items():
        if key.population_type == "FinancialPosition":
            continue
        unbound: dict[str, SlotBinding] = dict.fromkeys(summary.values, ("unbound",))
        queries.append((_five_tuple(key), unbound))
        queries += [
            (_five_tuple(key), {**unbound, prop: ("value", value)})
            for prop, values in summary.values.items()
            for value in values
        ]
    assert len({five_tuple for five_tuple, _ in queries}) == 5
    graph = FakeMemberArcReader(arcs=variables)

    def walk(enumerator: MemberEnumerator, five_tuple: FiveTuple, slots) -> object:
        try:
            return enumerator.enumerate(
                graph=graph, stamp_key="rev1", five_tuple=five_tuple, slots=slots
            )
        except _REFUSALS as exc:
            return type(exc), str(exc)

    def walks() -> list[object]:
        enumerator = MemberEnumerator()
        with bound_catalogue(catalogue):
            return [walk(enumerator, five_tuple, slots) for five_tuple, slots in queries]

    with bound_release(origin_release({})):
        live = walks()
    walked = dict(graph.calls)
    with bound_release(release):
        served = walks()

    assert served == live
    assert graph.calls == walked
    groups = [group for group in live if isinstance(group, MemberGroup)]
    assert len(groups) > len(queries) / 2
    assert sum(len(group.members) for group in groups) > len(groups)


def test_a_family_with_a_base_member_walks_the_graph(recorded_slice, tmp_path: Path) -> None:
    variables, catalogue = recorded_slice
    release = open_view_release(tmp_path)
    graph = FakeMemberArcReader(arcs=variables)

    with bound_release(release), bound_catalogue(catalogue):
        group = MemberEnumerator().enumerate(
            graph=graph, stamp_key="rev1", five_tuple=_POSITIONS, slots={}
        )

    assert graph.calls["node_subjects"] == 1
    assert _BASE_POSITION in group.family


@pytest.mark.unbound_release
def test_a_walk_refuses_with_no_release_bound() -> None:
    reader = kenya_reader()

    with pytest.raises(ReleaseNotBound):
        _kenya(MemberEnumerator(), reader)

    assert reader.calls["node_subjects"] == 0


@pytest.mark.parametrize(
    ("second_release", "shared"), SECOND_VIEW_RELEASES.values(), ids=SECOND_VIEW_RELEASES
)
def test_a_release_swap_keys_the_walk_by_the_views_it_serves(
    recorded_slice, tmp_path: Path, second_release: dict[str, str], shared: bool
) -> None:
    """A family the release does not hold, read from the graph under one stamp key, walks
    again under a release whose views differ and hits again under the first, and hits under a
    release serving the same views."""
    variables, catalogue = recorded_slice
    first = open_view_release(tmp_path / "a", revision="rev-a")
    second = open_view_release(tmp_path / "b", **second_release)
    assert first.release_id != second.release_id
    graph = FakeMemberArcReader(arcs=variables)
    enumerator = MemberEnumerator()

    def walk(release: Release) -> None:
        with bound_release(release), bound_catalogue(catalogue):
            enumerator.enumerate(graph=graph, stamp_key="rev1", five_tuple=_POSITIONS, slots={})

    walk(first)
    walk(second)
    assert graph.calls["node_subjects"] == (1 if shared else 2)
    walk(first)
    assert graph.calls["node_subjects"] == (1 if shared else 2)


class _SwappingService:
    """The two calls `MemberEnumerator.follow_swaps` makes on a `ReleaseService`, with `swap`
    standing for a recheck that serves a new release."""

    def __init__(self, release: Release) -> None:
        self.release = release
        self.callbacks: list[Callable[[Release], None]] = []

    def snapshot(self) -> Release:
        return self.release

    def on_swap(self, callback: Callable[[Release], None]) -> Callable[[], None]:
        self.callbacks.append(callback)
        return lambda: self.callbacks.remove(callback)

    def swap(self, release: Release) -> None:
        self.release = release
        for callback in self.callbacks:
            callback(release)


@pytest.mark.parametrize(
    ("arcs", "slots", "later"),
    [
        (KENYA_LIFE_EXPECTANCY_ARCS, _UNBOUND, {}),
        (
            KENYA_LIFE_EXPECTANCY_ARCS,
            _UNBOUND,
            {"extra_candidates": ("LifeExpectancy_Person_Male",)},
        ),
        (_TWO_GENDERS, _MALE, {}),
    ],
    ids=["group", "page", "refusal"],
)
def test_a_swap_drops_the_replaced_release_s_pages_and_refusals(
    arcs: dict[str, dict[str, tuple[str, ...]]],
    slots: dict[str, SlotBinding],
    later: dict[str, Any],
) -> None:
    """A group, a page and a refusal stored under one release serve that release's next query
    until a swap replaces it, and none after."""
    first, second = release_at_revision("rev-a"), release_at_revision("rev-b")
    reader = FakeMemberArcReader(arcs=arcs)
    service = _SwappingService(first)
    enumerator = MemberEnumerator()
    enumerator.follow_swaps(cast("ReleaseService", service))

    def walk(**query: Any) -> int:
        with bound_release(first), suppress(MultiValuedConstraint):
            _kenya(enumerator, reader, slots=slots, **query)
        return reader.calls["node_subjects"]

    assert [walk(), walk(**later)] == [1, 1]
    service.swap(second)
    assert walk(**later) == 2


@pytest.mark.parametrize(
    ("second_release", "shared"), SECOND_VIEW_RELEASES.values(), ids=SECOND_VIEW_RELEASES
)
def test_a_swap_drops_the_replaced_release_s_groups(
    recorded_slice, tmp_path: Path, second_release: dict[str, str], shared: bool
) -> None:
    """Following the service, a swap to a release whose views differ drops the groups keyed on
    the replaced release, a walk still bound to it stores nothing, and the new release's groups
    are stored. A swap to a release serving the same views keeps every group. `unfollow` stops
    following that service and no other."""
    variables, catalogue = recorded_slice
    first = open_view_release(tmp_path / "a", revision="rev-a")
    second = open_view_release(tmp_path / "b", **second_release)
    graph = FakeMemberArcReader(arcs=variables)
    service = _SwappingService(first)
    enumerator = MemberEnumerator()
    enumerator.follow_swaps(cast("ReleaseService", service))

    def walks(release: Release) -> int:
        with bound_release(release), bound_catalogue(catalogue):
            enumerator.enumerate(graph=graph, stamp_key="rev1", five_tuple=_POSITIONS, slots={})
        return graph.calls["node_subjects"]

    assert [walks(first), walks(first)] == [1, 1]
    service.swap(second)
    if shared:
        assert [walks(first), walks(second)] == [1, 1]
    else:
        assert [walks(first), walks(first)] == [2, 3]
        assert [walks(second), walks(second)] == [4, 4]

    enumerator.unfollow(cast("ReleaseService", _SwappingService(second)))
    assert service.callbacks == [enumerator._swapped]
    enumerator.unfollow(cast("ReleaseService", service))
    assert service.callbacks == []
