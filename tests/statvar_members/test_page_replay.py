"""A walk over a stored page returns what the current walk returns over the same read.

`MemberEnumerator` serves a family's page read to a later query with other seeds, readings or
role keys (`statvar_members.cache._Page`). Each case records every read a walk makes through a
tape, runs `_enumerate_resolved` over the tape for each seed tuple, then runs the enumerator
for the same tuple after a walk with other seeds stored the page, over the same tape. Every
`MemberGroup` field matches, an exception matches by type and message, and the replay makes
no page read and no read the walk over the tape did not make."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from statvar_members.cache import MemberEnumerator
from statvar_members.enumerate import (
    CANDIDATE_CAP,
    DEFAULT_MEMBER_CAP,
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
    SlotBinding,
    _enumerate_resolved,
)
from statvar_members.types import (
    EMPTY_READINGS,
    UNRESOLVED_NODE,
    FiveTuple,
    MemberArcReader,
    SubjectPage,
)

from .conftest import (
    _KENYA_LIFE_EXPECTANCY_ARCS,
    FakeMemberArcReader,
    FakeSubjectPage,
    FlakyMemberArcReader,
)

_RECORDED = Path(__file__).parents[1] / "fixtures" / "member_walk_unemployment_rate.json"
"""The dev graph's reads for the walk behind "unemployment rate in South Africa": a 47-subject
page under three unbound slots, its recalled seeds, and every forward read the walk made."""


class _Tape:
    """Serve each read from `tape`, reading `graph` for a request the tape lacks only while
    `recording`, and count the requests made through this reader."""

    def __init__(self, graph: MemberArcReader | None, tape: dict[tuple, Any]) -> None:
        self._graph = graph
        self.tape = tape
        self.asked: dict[tuple, int] = {}

    def _serve(self, key: tuple, read: Callable[[MemberArcReader], Any]) -> Any:
        self.asked[key] = self.asked.get(key, 0) + 1
        if key not in self.tape:
            assert self._graph is not None, f"read the walk over the tape did not make: {key}"
            self.tape[key] = read(self._graph)
        served = self.tape[key]
        return served if key[0] == "subjects" else dict(served)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        key = ("subjects", dcid, property, tuple(sorted((filters or {}).items())), max_results)
        return self._serve(
            key,
            lambda graph: graph.node_subjects(
                dcid, property=property, filters=filters, max_results=max_results
            ),
        )

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        key = ("arcs", tuple(dcids), tuple(properties), individual_probe_budget)
        return self._serve(
            key,
            lambda graph: graph.node_arcs_many(
                dcids, properties=properties, individual_probe_budget=individual_probe_budget
            ),
        )


def _recorded_tape() -> tuple[dict[tuple, Any], dict[str, Any]]:
    recorded = json.loads(_RECORDED.read_text())
    tape: dict[tuple, Any] = {}
    for read in recorded["reads"]:
        if read["kind"] == "subjects":
            key = (
                "subjects",
                read["dcid"],
                read["property"],
                tuple(sorted(read["filters"].items())),
                read["max_results"],
            )
            tape[key] = FakeSubjectPage(dcids=tuple(read["dcids"]), truncated=read["truncated"])
        else:
            key = (
                "arcs",
                tuple(read["dcids"]),
                tuple(read["properties"]),
                read["individual_probe_budget"],
            )
            tape[key] = {
                dcid: None if arcs is None else {p: tuple(v) for p, v in arcs.items()}
                for dcid, arcs in read["arcs"].items()
            }
    query = {
        "five_tuple": FiveTuple(**recorded["five_tuple"]),
        "slots": {name: tuple(binding) for name, binding in recorded["slots"].items()},
        "readings": recorded["readings"],
        "role_keys": frozenset(recorded["role_keys"]),
        "open_role_keys": frozenset(recorded["open_role_keys"]),
    }
    return tape, {**query, "seeds": tuple(recorded["extra_candidates"])}


class _BeyondThePage(FlakyMemberArcReader):
    """A reader whose reverse reads leave out `beyond`, as a truncated page leaves out the
    subjects past it, and mark every page `truncated`. Its second forward read, the first
    after the page read, sets `entered` and waits for `release`."""

    def __init__(self, *, beyond: frozenset[str], truncated: bool = True, **flaky: Any) -> None:
        super().__init__(**flaky)
        self._beyond = beyond
        self._truncated = truncated
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self._forward_reads = 0

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> dict[str, dict[str, tuple[str, ...]] | None]:
        self._forward_reads += 1
        if self._forward_reads == 2:
            self.entered.set()
            assert self.release.wait(timeout=5)
        return super().node_arcs_many(
            dcids, properties=properties, individual_probe_budget=individual_probe_budget
        )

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
        return FakeSubjectPage(
            dcids=tuple(d for d in page.dcids if d not in self._beyond), truncated=self._truncated
        )


_KENYA = FiveTuple(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)
_KENYA_SLOTS: dict[str, SlotBinding] = {"gender": ("unbound",), "age": ("unbound",)}


def _case(name: str) -> tuple[MemberArcReader | None, dict[tuple, Any], dict[str, Any], list]:
    """The graph a case records from (`None` when recorded already), its tape, its query and
    its seed tuples: as recalled, none, and one holding a root past the page. Under a ceiling,
    the truncated page sends the walk to the whole-set read (`_read_whole_set`)."""
    if name == "recorded":
        tape, query = _recorded_tape()
        seeds = query.pop("seeds")
        return None, tape, query, [seeds, (), tuple(reversed(seeds))]
    query: dict[str, Any] = {
        "five_tuple": _KENYA,
        "slots": _KENYA_SLOTS,
        "readings": EMPTY_READINGS,
    }
    if name.startswith("root-beyond-the-page"):
        if name.endswith("under-a-ceiling"):
            query["subject_ceiling"] = 10
        graph = _BeyondThePage(
            beyond=frozenset({"LifeExpectancy_Person"}),
            arcs=_KENYA_LIFE_EXPECTANCY_ARCS,
            drop_first_batch={"LifeExpectancy_Person_0Years": "age"},
        )
        seeds = ("LifeExpectancy_Person_Male", "LifeExpectancy_Person")
        return graph, {}, query, [seeds, (), ("LifeExpectancy_Person",)]
    arcs = {
        **_KENYA_LIFE_EXPECTANCY_ARCS,
        "LifeExpectancy_Person_0Years_Male": {
            **_KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_0Years_Male"],
            "gender": ("Male", "Female"),
        },
    }
    # No root is confirmed under a bound `gender`, so the conflicted member refuses the walk.
    query["slots"] = {**_KENYA_SLOTS, "gender": ("set", ("Male",))}
    graph = FakeMemberArcReader(arcs=arcs)
    return graph, {}, query, [("LifeExpectancy_Person_Male",), (), ("LifeExpectancy_Person",)]


_REFUSALS = (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)


def _outcome(run: Callable[[], MemberGroup]) -> MemberGroup | tuple[str, str]:
    try:
        return run()
    except _REFUSALS as exc:
        return type(exc).__name__, str(exc)


@pytest.mark.parametrize(
    "case",
    ["recorded", "root-beyond-the-page", "root-beyond-the-page-under-a-ceiling", "refusal"],
)
def test_a_walk_over_a_stored_page_returns_the_walk_over_that_read(case: str):
    graph, tape, query, seed_tuples = _case(case)
    walked = []
    for seeds in seed_tuples:
        reads = _Tape(graph, tape)
        group = _outcome(
            lambda reads=reads, seeds=seeds: _enumerate_resolved(
                graph=reads, member_cap=DEFAULT_MEMBER_CAP, extra_candidates=seeds, **query
            )
        )
        walked.append((group, reads.asked))
    if case == "refusal":
        assert all(isinstance(group, tuple) for group, _ in walked)
    [(subjects_key, subjects)] = [
        (k, v) for k, v in tape.items() if k[0] == "subjects" and k[4] == CANDIDATE_CAP
    ]
    [page_arcs_key] = [
        k for k in tape if k[0] == "arcs" and k[1] == subjects.dcids and k[3] is None
    ]

    for index, seeds in enumerate(seed_tuples):
        enumerator = MemberEnumerator()
        _outcome(
            lambda enumerator=enumerator, primer=seed_tuples[index - 1]: enumerator.enumerate(
                graph=_Tape(None, tape), stamp_key="rev1", extra_candidates=primer, **query
            )
        )
        replay_reads = _Tape(None, tape)

        served = _outcome(
            lambda enumerator=enumerator, replay_reads=replay_reads, seeds=seeds: (
                enumerator.enumerate(
                    graph=replay_reads, stamp_key="rev1", extra_candidates=seeds, **query
                )
            )
        )

        group, asked = walked[index]
        assert served == group
        expected_reads = {**asked, subjects_key: 0, page_arcs_key: asked[page_arcs_key] - 1}
        assert replay_reads.asked == {k: n for k, n in expected_reads.items() if n}


_MALE_UNRESOLVED = {
    **_KENYA_LIFE_EXPECTANCY_ARCS,
    "LifeExpectancy_Person_Male": {
        **_KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_Male"],
        "gender": ("Male", UNRESOLVED_NODE),
    },
}
"""The Kenya arcs with a member whose `gender` arc holds `Male` and a value the graph could
not resolve."""


def _other_query(outcome: str) -> tuple[_BeyondThePage, dict, dict, tuple[str, ...]]:
    """The reader, the first query's slots, and the other query's slots and seeds, for
    another query over the first's page that ends in `outcome`."""
    if outcome == "too-large":
        reader = _BeyondThePage(
            beyond=frozenset(
                {
                    "LifeExpectancy_Person",
                    "LifeExpectancy_Person_0Years",
                    "LifeExpectancy_Person_0Years_Male",
                }
            ),
            arcs=_KENYA_LIFE_EXPECTANCY_ARCS,
        )
        return reader, _KENYA_SLOTS, _KENYA_SLOTS, ("LifeExpectancy_Person_0Years",)
    if outcome == "unresolved-value-refusal":
        reader = _BeyondThePage(beyond=frozenset(), truncated=False, arcs=_MALE_UNRESOLVED)
        return (
            reader,
            {**_KENYA_SLOTS, "gender": ("set", ("Female",))},
            {**_KENYA_SLOTS, "gender": ("set", ("Male",))},
            (),
        )
    missing = (
        {"empty_always": ["LifeExpectancy_Person_Male"]}
        if outcome == "absent-page-subject"
        else {"drop_always": {"LifeExpectancy_Person_Male": "statType"}}
    )
    reader = _BeyondThePage(beyond=frozenset(), arcs=_KENYA_LIFE_EXPECTANCY_ARCS, **missing)
    return reader, _KENYA_SLOTS, {**_KENYA_SLOTS, "gender": ("set", ("Male",))}, ()


@pytest.mark.parametrize("concurrent", [False, True], ids=["after-the-store", "before-the-store"])
@pytest.mark.parametrize(
    ("outcome", "dropped"),
    [
        ("too-large", None),
        ("unresolved-value-refusal", None),
        ("absent-page-subject", None),
        ("undismissed-read-alone", None),
        ("undismissed-past-the-budget", "undismissed"),
    ],
)
def test_a_walk_over_a_page_drops_it_only_for_an_outcome_a_fresh_read_could_change(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    concurrent: bool,
    outcome: str,
    dropped: str | None,
):
    """A walk over a page that ends unsettled for its own inputs leaves the page stored. A
    seed past the page that takes the family over the member cap rests on the seed and the
    cap, which the page key leaves out. A refusal resting on a constraint value the graph
    could not resolve leaves it stored too: the marker is graph content a read under the same
    generation returns again, and so does a page subject left undismissed because a read
    with no probe budget found no node for it, or whose read alone dropped an arc the reverse
    index named it under. An outcome resting on the page's own read, a page subject whose
    page read dropped an arc and which the re-probe budget left unread alone, drops the page,
    so the next query of the family reads the graph again. Ending so while the walk reading
    the page still runs keeps that walk from storing it. Each drop or skipped store logs one
    line."""
    if outcome == "undismissed-past-the-budget":
        monkeypatch.setattr("statvar_members.enumerate._REPROBE_BUDGET", 0)
    caplog.set_level(logging.INFO, logger="statvar_members.cache")
    reader, first_slots, other_slots, other_seeds = _other_query(outcome)
    enumerator = MemberEnumerator(member_cap=2)

    def walk(slots: Mapping[str, SlotBinding], *seeds: str) -> MemberGroup:
        return enumerator.enumerate(
            graph=reader, stamp_key="rev1", five_tuple=_KENYA, slots=slots, extra_candidates=seeds
        )

    groups: list[MemberGroup] = []
    if concurrent:
        reader.release.clear()
        first = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: groups.append(walk(first_slots)),),
        )
        first.start()
        assert reader.entered.wait(timeout=5)
    else:
        groups.append(walk(first_slots))
    try:
        other = _outcome(lambda: walk(other_slots, *other_seeds))
    finally:
        reader.release.set()
        if concurrent:
            first.join(timeout=5)
    assert not groups[0].undismissed_candidates
    match outcome:
        case "too-large" | "unresolved-value-refusal":
            assert isinstance(other, tuple)
            assert (
                other[0]
                == {
                    "too-large": "MemberEnumerationTooLarge",
                    "unresolved-value-refusal": "MultiValuedConstraint",
                }[outcome]
            )
        case "undismissed-past-the-budget":
            # The spent budget leaves the absence suspects unread too.
            assert isinstance(other, MemberGroup)
            assert "LifeExpectancy_Person_Male" in other.undismissed_candidates
        case _:
            assert isinstance(other, MemberGroup)
            assert other.undismissed_candidates == ("LifeExpectancy_Person_Male",)
    assert reader.calls["node_subjects"] == 1
    walk(first_slots, "LifeExpectancy_Person_Female")

    assert reader.calls["node_subjects"] == (1 if dropped is None else 2)
    pages = [
        (words[3], words[4])
        for record in caplog.records
        if (words := record.getMessage().split())[0] == "statvar_members.page"
    ]
    expected = [] if dropped is None else [("action=dropped", f"reason={dropped}")]
    if dropped is not None and concurrent:
        expected.append(("action=skipped", "reason=dropped"))
    assert pages == expected


def test_a_conflict_past_the_role_budget_drops_the_page(monkeypatch: pytest.MonkeyPatch):
    """Beside the Male root sits a two-gender candidate of the root's keys whose subject-only
    roles no batch read shows. The first walk reads it alone, a subject-only twin of the
    root, and refuses it, storing the page. A walk over the page with the role budget spent
    leaves it undismissed on the page's batch read, which a fresh read could change, so the
    page is dropped and the next walk reads the graph again."""
    conflicted = "LifeExpectancy_Person_Male_Conflicted"
    reader = _BeyondThePage(
        beyond=frozenset(),
        truncated=False,
        arcs={
            **_KENYA_LIFE_EXPECTANCY_ARCS,
            conflicted: {
                **_KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_Male"],
                "gender": ("Male", "Female"),
            },
        },
    )
    enumerator = MemberEnumerator()

    def walk(*seeds: str) -> MemberGroup:
        return enumerator.enumerate(
            graph=reader,
            stamp_key="rev1",
            five_tuple=_KENYA,
            slots={**_KENYA_SLOTS, "gender": ("value", "Male")},
            extra_candidates=seeds,
        )

    with pytest.raises(MultiValuedConstraint) as excinfo:
        walk()
    assert excinfo.value.stat_var == conflicted
    monkeypatch.setattr("statvar_members.enumerate._ROLE_PROBE_BUDGET", 0)
    over_the_page = walk("Seed_A")
    assert reader.calls["node_subjects"] == 1
    walk("Seed_B")

    assert over_the_page.undismissed_candidates == (conflicted,)
    assert over_the_page.undismissed_rereadable
    assert reader.calls["node_subjects"] == 2
