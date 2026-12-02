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
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from statvar_members.cache import MemberEnumerator
from statvar_members.enumerate import (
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
from statvar_members.types import EMPTY_READINGS, FiveTuple, MemberArcReader, SubjectPage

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
    subjects past it, and mark every page truncated. Its second forward read, the first after
    the page read, sets `entered` and waits for `release`."""

    def __init__(self, *, beyond: frozenset[str], **flaky: Any) -> None:
        super().__init__(**flaky)
        self._beyond = beyond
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
            dcids=tuple(d for d in page.dcids if d not in self._beyond), truncated=True
        )


_KENYA = FiveTuple(
    population_type="Person", measured_property="lifeExpectancy", stat_type="measuredValue"
)
_KENYA_SLOTS: dict[str, SlotBinding] = {"gender": ("unbound",), "age": ("unbound",)}


def _case(name: str) -> tuple[MemberArcReader | None, dict[tuple, Any], dict[str, Any], list]:
    """The graph a case records from (`None` when recorded already), its tape, its query and
    its seed tuples: as recalled, none, and one holding a root past the page."""
    if name == "recorded":
        tape, query = _recorded_tape()
        seeds = query.pop("seeds")
        return None, tape, query, [seeds, (), tuple(reversed(seeds))]
    query = {"five_tuple": _KENYA, "slots": _KENYA_SLOTS, "readings": EMPTY_READINGS}
    if name == "root-beyond-the-page":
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


@pytest.mark.parametrize("case", ["recorded", "root-beyond-the-page", "refusal"])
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
    [(subjects_key, subjects)] = [(k, v) for k, v in tape.items() if k[0] == "subjects"]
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


@pytest.mark.parametrize("concurrent", [False, True], ids=["after-the-store", "before-the-store"])
def test_a_walk_over_a_page_that_ends_unsettled_drops_the_page(concurrent: bool):
    """A page stays stored only while the walks over it end in an outcome the cache stores. A
    seed past the page that takes the family over the member cap refuses, a refusal that can
    rest on a dropped arc, so the page is dropped and the next query of the family reads the
    graph again. A walk over the page that refuses while the walk reading it still runs keeps
    that walk from storing it."""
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
    enumerator = MemberEnumerator(member_cap=2)

    def walk(*seeds: str) -> MemberGroup:
        return enumerator.enumerate(
            graph=reader,
            stamp_key="rev1",
            five_tuple=_KENYA,
            slots=_KENYA_SLOTS,
            extra_candidates=seeds,
        )

    groups: list[MemberGroup] = []
    if concurrent:
        reader.release.clear()
        first = threading.Thread(
            target=contextvars.copy_context().run, args=(lambda: groups.append(walk()),)
        )
        first.start()
        assert reader.entered.wait(timeout=5)
    else:
        groups.append(walk())
    try:
        with pytest.raises(MemberEnumerationTooLarge):
            walk("LifeExpectancy_Person_0Years")
    finally:
        reader.release.set()
        if concurrent:
            first.join(timeout=5)
    assert len(groups[0].members) == 2
    assert reader.calls["node_subjects"] == 1
    walk("LifeExpectancy_Person_Female")

    assert reader.calls["node_subjects"] == 2
