"""An answer over a dataset whose current stored version is withdrawn states what was asked
and nothing read from the data (`search.engine.withheld_figures`)."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncGenerator, Iterable
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from dfo_apis.search.models.doors.request import ResolveOptions
from dfo_apis.search.models.doors.response import (
    DefinitePart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.resolved_facts import DownloadFacts, DownloadLicence
from dfo_apis.search.models.terms.vocab import DepartureCode
from dfo_apis.search.runtime.response_cache import ResponseCache
from search.engine.app import search_documents
from search.engine.deps import SEARCH_DEPS_SLOT, SearchDeps, search_deps
from search.engine.envelope import now_ms
from search.engine.events import (
    DoneEvent,
    DoneTelemetry,
    Event,
    FacetOptionsEvent,
    ObservationsEvent,
    ResponseEvent,
    SentenceEvent,
)
from search.engine.response_cache_keys import from_entry, to_entry
from search.engine.withheld_figures import DEPARTURES, withhold, withholding
from tests.apis.search import test_dac2a_destination_populations as dac2a
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    offline_events,
    offline_resolve,
    parse_sse,
)
from tests.apis.search.support._search_app import search_app
from tests.apis.v2.answer.test_projection import PANEL
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_DONORS_TO_ETHIOPIA = {
    (dac2a.DAC2A_MEMBER, dac2a.FRA, dac2a.ETH): 100,
    (dac2a.DAC2A_MEMBER, dac2a.DEU, dac2a.ETH): 200,
}
# Each question names a group, so its answer counts the group's members.
_GROUP_QUESTIONS = {
    "every-donor": (
        lambda: dac2a.fresh_request(
            [("to", "Ethiopia")],
            message="official development assistance from every donor to Ethiopia",
            open_role="donor",
            time_text="latest",
        ),
        _DONORS_TO_ETHIOPIA,
    ),
    "every-recipient": (dac2a.SCENARIOS["H1"], dac2a.HELD),
    "every-recipient-latest": (dac2a.SCENARIOS["H1-latest"], dac2a.HELD),
}


_LICENCE = DownloadLicence(label="an open licence")


def _group_answer(monkeypatch: pytest.MonkeyPatch, question: str) -> Resolution:
    request, held = _GROUP_QUESTIONS[question]
    dac2a.patched_coverage(monkeypatch, held)
    response = offline_resolve(
        request(),
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(held),
    )
    assert isinstance(response, Resolution)
    # The offline catalogue names no licence.
    (part,) = response.parts
    assert isinstance(part, DefinitePart) and part.spec.resolved.download is not None
    download = part.spec.resolved.download.model_copy(update={"licence": _LICENCE})
    resolved = part.spec.resolved.model_copy(update={"download": download})
    spec = part.spec.model_copy(update={"resolved": resolved})
    return response.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})


def _stated(part: Part) -> str:
    """What a reader sees of `part`: its sentence, departures and coverage line."""
    lines = [part.rendered_sentence or "", *(departure.text for departure in part.departures)]
    if isinstance(part, DefinitePart):
        lines += [
            part.spec.resolved.rendered_sentence or "",
            json.dumps(part.spec.resolved.coverage.model_dump(mode="json")),
        ]
    return "\n".join(lines)


def _digits(text: str) -> set[str]:
    """The numbers in `text`, without the digit of a table's name such as DAC2a."""
    return set(re.findall(r"(?<![A-Za-z\d])\d+", text))


@pytest.mark.parametrize("code", ["observations_withdrawn", "withdrawal_check_failed"])
@pytest.mark.parametrize("cached", [False, True], ids=["computed", "from-the-cache"])
@pytest.mark.parametrize("question", _GROUP_QUESTIONS)
def test_a_withheld_group_answer_holds_no_digit_the_question_lacks(
    monkeypatch: pytest.MonkeyPatch, question: str, cached: bool, code: str
) -> None:
    """The question's own years may stand. An answer stored before the takedown is worded as
    one computed after it. A dataset that could not be checked is worded as a withdrawn one,
    and `code` is both the omission's reason and the part's warning."""
    response: ResolveResponse = _group_answer(monkeypatch, question)
    computed = response
    if cached:
        response = from_entry(
            to_entry(response)[0],
            query=response.query_echo.raw_query,
            extract_skipped=False,
            start_ms=now_ms(),
            llm_usage=None,
        )
    asked = {"2019", "2021"} if question == "every-recipient" else set()
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    assert _digits(_stated(part)) - asked

    known = frozenset({part.spec.spec_id}) if code == "observations_withdrawn" else None
    answer = withhold(response, known)

    (shown,) = answer.shown.parts
    assert isinstance(shown, DefinitePart)
    assert _digits(_stated(shown)) - asked == set()
    assert _digits(answer.shown.rendered_sentence or "") - asked == set()
    resolved = shown.spec.resolved
    assert (resolved.headline, resolved.scope) == (None, None)
    # Of the file's facts only the licence, which is the source's, stays.
    assert resolved.download == DownloadFacts(rows_exact=False, licence=_LICENCE)
    assert (resolved.stat_vars.member_count, resolved.stat_vars.member_count_exact) == (0, False)
    assert resolved.observations is not None and resolved.observations.omitted is not None
    assert resolved.observations.omitted.reason == code
    assert (resolved.observations.series, resolved.observations.total_obs) == ([], 0)
    assert [w.spec_id for w in shown.warnings if w.code == code] == [part.spec.spec_id]
    assert {(row.years, row.series) for row in shown.sources} <= {(None, None)}
    fresh = withhold(computed, known).shown.parts[0]
    assert _stated(shown) == _stated(fresh)
    # The definition and the names it bound are the question's.
    assert shown.spec.definition == part.spec.definition


@pytest.mark.parametrize(("case", "response"), PANEL, ids=[case for case, _ in PANEL])
def test_a_recorded_answer_goes_out_without_figures_when_nothing_could_be_checked(
    case: str, response: Resolution
) -> None:
    """Each recorded answer, which lost the facts its renderer read, is worded again and says
    why each of its Specs has no figure."""
    answer = withhold(response, None)

    assert isinstance(answer.shown, Resolution)
    assert [part.status for part in answer.shown.parts] == [p.status for p in response.parts]
    warned = {
        w.spec_id
        for part in answer.shown.parts
        for w in part.warnings
        if w.code == "withdrawal_check_failed"
    }
    assert warned == answer.reasons.keys()
    for part in answer.shown.parts:
        if isinstance(part, DefinitePart):
            assert part.spec.resolved.headline is None
            assert part.spec.resolved.rendered_sentence
    assert withhold(response, frozenset({"spec_" + "0" * 32})).shown is response


def test_every_departure_code_says_whether_a_withheld_part_keeps_it() -> None:
    assert DEPARTURES.keys() == set(get_args(DepartureCode))


class _Reader:
    """The set of withdrawn datasets, counting its lookups."""

    def __init__(self, ids: Iterable[str] | None) -> None:
        self.ids = None if ids is None else frozenset(ids)
        self.begun = self.looked_up = 0

    def begin(self) -> None:
        self.begun += 1

    async def current(self) -> frozenset[str] | None:
        self.looked_up += 1
        return self.ids


async def _replay(events: list[Event]) -> AsyncGenerator[Event]:
    for event in events:
        yield event


def test_a_stream_states_a_withdrawn_part_without_figures_in_every_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dac2a.patched_coverage(monkeypatch, dac2a.HELD)
    graph, sdmx = dac2a.materialise()
    request = dac2a.SCENARIOS["H1"]()
    request = request.model_copy(
        update={"response_options": ResolveOptions(include_observations=True)}
    )
    events = offline_events(
        request,
        graph=dac2a.graph_with_parties(),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(),
        materialise_graph=graph,
        materialise_sdmx=sdmx,
        stream_slot_options=True,
    )
    (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    spec_id = part.spec.spec_id
    assert any(isinstance(e, ObservationsEvent) and e.observations.series for e in events)
    reader = _Reader({spec_id})

    async def through() -> list[Event]:
        return [event async for event in withholding(_replay(events), reader)]

    sent = asyncio.run(through())

    assert (reader.begun, reader.looked_up) == (1, 1)
    assert [e.kind for e in sent] == [e.kind for e in events]
    asked = {"2019", "2021"}
    for event in sent:
        if isinstance(event, SentenceEvent) and event.spec_id == spec_id:
            assert _digits("".join(token.text for token in event.sentence_plan)) <= asked
        elif isinstance(event, ResponseEvent):
            (shown,) = event.response.parts
            assert "observations_withdrawn" in {w.code for w in shown.warnings}
            assert _digits(_stated(shown)) <= asked
        elif isinstance(event, ObservationsEvent) and event.spec_id == spec_id:
            assert (event.observations.series, event.headline) == ([], None)
            assert event.observations.omitted is not None
            assert event.observations.omitted.reason == "observations_withdrawn"
        elif isinstance(event, FacetOptionsEvent):
            rows = [row for entry in event.sources or () for row in entry.sources]
            assert {(row.years, row.series) for row in rows} <= {(None, None)}


def test_a_stream_that_names_no_withdrawn_dataset_passes_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _group_answer(monkeypatch, "every-recipient")
    events: list[Event] = [
        ResponseEvent(response=response),
        DoneEvent(
            elapsed_ms=5,
            timed_out=False,
            degraded_leg=False,
            trace_id="t",
            telemetry=DoneTelemetry(),
        ),
    ]

    async def through() -> list[Event]:
        return [event async for event in withholding(_replay(events), _Reader(()))]

    assert [a is b for a, b in zip(asyncio.run(through()), events, strict=True)] == [True, True]


def two_part_request() -> dict[str, Any]:
    """France's ODA to every recipient, then every donor's to Ethiopia."""
    france, ethiopia = dac2a.SCENARIOS["H1"](), _GROUP_QUESTIONS["every-donor"][0]()
    parts = [*france.input.parts, *ethiopia.input.parts]  # ty: ignore[unresolved-attribute]
    both = france.input.model_copy(update={"parts": parts})
    return france.model_copy(update={"input": both}).model_dump(mode="json", exclude_none=True)


def two_part_deps(monkeypatch: pytest.MonkeyPatch, reader: _Reader) -> SearchDeps:
    """The offline engine over both parts' rows, with a response cache and `reader`."""
    held = {**dac2a.HELD, **_DONORS_TO_ETHIOPIA}
    dac2a.patched_coverage(monkeypatch, held)
    graph = dac2a.graph_with_parties()
    return search_deps(
        graph=graph,
        resolver=make_resolver(graph),
        llm=dac2a.ScriptedLLM(dac2a.VARIABLE),
        sdmx=dac2a.fake_sdmx(held),
        documents=search_documents(),
        response_cache=ResponseCache(),
        withdrawn_datasets=reader,
    )


@pytest.mark.parametrize("streamed", [False, True], ids=["buffered", "sse"])
def test_a_repeated_question_follows_a_takedown_of_one_of_its_datasets(
    monkeypatch: pytest.MonkeyPatch, streamed: bool
) -> None:
    """The answer follows each change of the set, and no cache, the reader's own included,
    keeps the one before: figures left out while the set could not be read come back."""
    reader = _Reader(())
    app = search_app(graph=FakeGraph(), resolver=None, llm=None, sdmx=EMPTY_SDMX)
    SEARCH_DEPS_SLOT.set(app, two_part_deps(monkeypatch, reader))
    client = TestClient(app, raise_server_exceptions=False)
    headers = {"Accept": "text/event-stream"} if streamed else {}

    def ask() -> dict[str, Any]:
        served = client.post("/api/search/resolve", json=two_part_request(), headers=headers)
        assert served.status_code == 200, served.text
        assert served.headers["cache-control"] in {"no-store", "no-cache, no-transform"}
        if not streamed:
            return served.json()
        (response,) = [data for kind, data in parse_sse(served.text) if kind == "response"]
        return response["response"]

    before = ask()["parts"]
    ids = [part["spec"]["spec_id"] for part in before]
    assert len(set(ids)) == 2
    reader.ids = frozenset({ids[0]})
    after = ask()["parts"]

    codes = [{w["code"] for w in part["warnings"]} for part in after]
    assert ["observations_withdrawn" in found for found in codes] == [True, False]
    assert after[1]["spec"]["resolved"] == before[1]["spec"]["resolved"]
    assert after[0]["spec"]["resolved"].get("headline") is None

    reader.ids = None
    unchecked = ask()["parts"]
    assert all(
        "withdrawal_check_failed" in {w["code"] for w in part["warnings"]} for part in unchecked
    )
    reader.ids = frozenset()
    assert [part["spec"]["resolved"] for part in ask()["parts"]] == [
        part["spec"]["resolved"] for part in before
    ]
