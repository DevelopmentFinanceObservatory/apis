"""A walk over a stored page returns what the current walk returns over the same read.

`MemberEnumerator` serves a family's page read to a later query with other seeds, readings or
role keys (`dfo_data_tools.indexes.statvar_members.cache._Page`). Each case records every read a walk makes through a
tape, runs `enumerate_resolved` over the tape for each seed tuple, then runs the enumerator
for the same tuple after a walk with other seeds stored the page, over the same tape. Every
`MemberGroup` field matches, an exception matches by type and message, and the replay makes
no page read and no read the walk over the tape did not make.

A walk through `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient` over a catalogue whose walk table
holds the tape's page and the arcs its forward reads returned (`dfo_data_tools.indexes.origin_catalogue.build.walk_table`)
returns what the walk over the tape returns, and sends the mixer nothing."""

from __future__ import annotations

import contextvars
import dataclasses
import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import pytest

from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, current_release
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import UnGeneration
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import WalkPage, WalkPages
from dfo_data_tools.indexes.origin_catalogue.tables.schema import WalkRequest
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.enumerate import enumerate_resolved
from dfo_data_tools.indexes.statvar_members.member_groups import (
    CANDIDATE_CAP,
    DEFAULT_MEMBER_CAP,
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.types import (
    EMPTY_READINGS,
    FiveTuple,
    MemberArcReader,
    SubjectPage,
)
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.publication.jobs import Ingestion
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import restrictive_catalogue
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.data_tools.indexes.statvar_members.conftest import (
    KENYA_LIFE_EXPECTANCY_ARCS,
    FakeMemberArcReader,
    FakeSubjectPage,
    FlakyMemberArcReader,
)
from tests.data_tools.release.support import release_keyed_alike, release_of_import

_RECORDED = Path(__file__).parents[3] / "fixtures" / "member_walk_unemployment_rate.json"
"""The dev graph's reads for the walk behind "unemployment rate in South Africa": a 47-subject
page under three unbound slots, its recalled seeds, and every forward read the walk made."""


class _Tape:
    """Serve each read from `tape`, reading `graph` for a request the tape lacks only while
    `recording`, and count the requests made through this reader."""

    def __init__(self, graph: MemberArcReader | None, tape: dict[tuple, Any]) -> None:
        self._graph = graph
        self.tape = tape
        self.asked: dict[tuple, int] = {}

    def source_key(self) -> str:
        return "tape"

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
            arcs=KENYA_LIFE_EXPECTANCY_ARCS,
            drop_first_batch={"LifeExpectancy_Person_0Years": "age"},
        )
        seeds = ("LifeExpectancy_Person_Male", "LifeExpectancy_Person")
        return graph, {}, query, [seeds, (), ("LifeExpectancy_Person",)]
    arcs = {
        **KENYA_LIFE_EXPECTANCY_ARCS,
        "LifeExpectancy_Person_0Years_Male": {
            **KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_0Years_Male"],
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
            lambda reads=reads, seeds=seeds: enumerate_resolved(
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


def _walk_table_of(
    tape: Mapping[tuple, Any], *, build_id: str = "walk-replay"
) -> CatalogueSnapshot:
    """A catalogue build `build_id` whose walk table stores the tape's first page, under the
    bound release's ingestion, and holds every node the tape's forward reads answered, with the
    arcs they answered, as the catalogue job stores the walk's reads."""
    pages: dict[WalkRequest, WalkPage] = {}
    read: dict[str, dict[str, tuple[str, ...]] | None] = {}
    for key, answer in tape.items():
        if key[0] == "subjects":
            _, dcid, prop, filters, cap = key
            assert cap == CANDIDATE_CAP, "a walk table stores only the first page"
            pages[WalkRequest(dcid, prop, filters)] = WalkPage(
                subjects=tuple(answer.dcids), truncated=answer.truncated, cap=cap
            )
            continue
        for dcid, arcs in answer.items():
            held = read.setdefault(dcid, None if arcs is None else {})
            assert (held is None) == (arcs is None), f"two reads disagree on {dcid}"
            for prop, values in (arcs or {}).items():
                assert held is not None and held.setdefault(prop, values) == values
    walk: dict[str, dict | None] = {
        dcid: None
        if arcs is None
        else {
            prop: {"nodes": [{"dcid": value} for value in values]}
            for prop, values in arcs.items()
            if values
        }
        for dcid, arcs in read.items()
    }
    for arcs in list(read.values()):
        for denominator in (arcs or {}).get("measurementDenominator", ()):
            walk.setdefault(denominator, None)
    catalogue = restrictive_catalogue(
        arcs=build_arc_tables(dfo={}, base={}, schema={}, walk=walk), build_id=build_id
    )
    ingestion = Ingestion(
        workflow_execution_id=current_release().manifest.import_execution_id,
        creation_timestamp="2026-12-02",
    )
    return dataclasses.replace(catalogue, walk_pages=WalkPages(pages=pages, ingestion=ingestion))


def _mixer_client(
    requests: list[httpx.Request], *, mixer: str = "https://graph.example.org/core/api"
) -> OriginGraphClient:
    """An origin client whose mixer, at `mixer`, and UN deployment record every request in
    `requests` and answer nothing."""

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": {}})

    transport = httpx.MockTransport(record)
    return OriginGraphClient(
        ours=GraphClient(
            base_url=mixer,
            transport=transport,
            generation=FakeGeneration(token="rev-1"),
        ),
        un=GraphClient(
            base_url="https://un.example.org/core/api",
            transport=transport,
            generation=UnGeneration(),
        ),
    )


@pytest.mark.parametrize("case", ["recorded", "refusal"])
def test_a_walk_served_from_the_walk_table_returns_the_walk_over_the_graphs_read(case: str):
    graph, tape, query, seed_tuples = _case(case)
    walked = [
        _outcome(
            lambda seeds=seeds: enumerate_resolved(
                graph=_Tape(graph, tape),
                member_cap=DEFAULT_MEMBER_CAP,
                extra_candidates=seeds,
                **query,
            )
        )
        for seeds in seed_tuples
    ]
    requests: list[httpx.Request] = []

    with bound_catalogue(_walk_table_of(tape)), _mixer_client(requests) as client:
        served = [
            _outcome(
                lambda seeds=seeds: enumerate_resolved(
                    graph=client,
                    member_cap=DEFAULT_MEMBER_CAP,
                    extra_candidates=seeds,
                    **query,
                )
            )
            for seeds in seed_tuples
        ]

    assert served == walked
    assert requests == []


@pytest.mark.parametrize(
    ("entry", "warm"), [("group", "hit"), ("page", "page-hit")], ids=["group", "page"]
)
@pytest.mark.parametrize("change", ["none", "import", "generation", "catalogue", "source"])
def test_a_warm_entry_serves_only_under_the_read_identity_it_was_built_under(
    caplog: pytest.LogCaptureFixture, entry: str, warm: str, change: str
):
    """A group or page a walk built from the catalogue's walk table serves a later walk under
    the same release views only while every input of the read identity stays equal: a release
    of another import turns the walk table off, and a new generation, catalogue build or
    backend reads afresh. A page serves a query with other seeds; a group serves the same
    query."""
    _, tape, query, seed_tuples = _case("recorded")
    catalogue = _walk_table_of(tape)
    first = release_keyed_alike("rev-1")
    enumerator = MemberEnumerator()
    requests: list[httpx.Request] = []
    with bound_release(first), bound_catalogue(catalogue), _mixer_client(requests) as client:
        enumerator.enumerate(
            graph=client, stamp_key="rev1", extra_candidates=seed_tuples[0], **query
        )
    assert requests == []

    release, stamp_key, mixer = first, "rev1", "https://graph.example.org/core/api"
    match change:
        case "import":
            release = release_of_import("import-next")
            assert release.content_key == first.content_key
        case "generation":
            stamp_key = "rev2"
        case "catalogue":
            catalogue = _walk_table_of(tape, build_id="walk-replay-next")
        case "source":
            mixer = "https://other-graph.example.org/core/api"
    seeds = seed_tuples[0] if entry == "group" else seed_tuples[1]
    caplog.set_level(logging.INFO, logger="dfo_data_tools.indexes.statvar_members.cache")
    with (
        bound_release(release),
        bound_catalogue(catalogue),
        _mixer_client(requests, mixer=mixer) as client,
        # The mixer answers nothing, so a walk that reads it fails.
        suppress(GraphReadError),
    ):
        _outcome(
            lambda: enumerator.enumerate(
                graph=client, stamp_key=stamp_key, extra_candidates=seeds, **query
            )
        )

    [served] = [
        word.removeprefix("cache=")
        for record in caplog.records
        if (words := record.getMessage().split())[0] == "statvar_members.walk"
        for word in words
        if word.startswith("cache=")
    ]
    assert served == (warm if change == "none" else "miss")
    assert bool(requests) is (change == "import")


_MALE_UNRESOLVED = {
    **KENYA_LIFE_EXPECTANCY_ARCS,
    "LifeExpectancy_Person_Male": {
        **KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_Male"],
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
            arcs=KENYA_LIFE_EXPECTANCY_ARCS,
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
    reader = _BeyondThePage(beyond=frozenset(), arcs=KENYA_LIFE_EXPECTANCY_ARCS, **missing)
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
        monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.REPROBE_BUDGET", 0)
    caplog.set_level(logging.INFO, logger="dfo_data_tools.indexes.statvar_members.cache")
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
            **KENYA_LIFE_EXPECTANCY_ARCS,
            conflicted: {
                **KENYA_LIFE_EXPECTANCY_ARCS["LifeExpectancy_Person_Male"],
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
    monkeypatch.setattr("dfo_data_tools.indexes.statvar_members.enumerate.ROLE_PROBE_BUDGET", 0)
    over_the_page = walk("Seed_A")
    assert reader.calls["node_subjects"] == 1
    walk("Seed_B")

    assert over_the_page.undismissed_candidates == (conflicted,)
    assert over_the_page.undismissed_rereadable
    assert reader.calls["node_subjects"] == 2
