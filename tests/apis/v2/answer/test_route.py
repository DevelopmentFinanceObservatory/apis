"""Route 4, `POST /v2/search/resolve`, buffered and streamed, over recorded engine answers and
the offline engine.

Requests go to the `/v2` app as raw ASGI calls, so a test can disconnect mid-stream and then
wait for the run it left. The engine is either the offline pipeline over the shared fakes or
`route.resolve_async` replaced by recorded answers. Definition rows and the spend ledger are
doubles here; their stores are tested live in
`tests/apis/stores/database/test_definition_rows_live.py` and
`tests/apis/v2/limits/test_ledger_live.py`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext, suppress
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pg8000.exceptions
import pytest
from pydantic import ValidationError

from dfo_apis import contract
from dfo_apis.datasets.admission.classes import WorkClass, current_classes
from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.search.models.request import ParsedInput, ResolveRequest
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.coverage import Headline, HeadlineYear
from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    SeriesEntityRef,
    SeriesStatVarRef,
    SpecObservations,
)
from dfo_apis.search.models.spec.resolved_facts import RoleAxisFact
from dfo_apis.search.runtime.answer_profile import API, current
from dfo_apis.search.runtime.clients.spend import active_scope
from dfo_apis.search.runtime.errors import GraphInfraError, LLMInfraError, QuestionUnread
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError
from dfo_apis.stores.database.withheld_rows import WithheldRows
from dfo_apis.stores.specs.errors import SpecRegistryStoreError
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from dfo_apis.v2 import edit_checks
from dfo_apis.v2.answer import route
from dfo_apis.v2.answer.restore import Edit, warn_dropped_edits
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.limits.ledger import (
    LedgerUnavailable,
    Share,
    SpendExhausted,
    Window,
)
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.datacommons.graph import read_tally
from dfo_data_tools.datacommons.sdmx import request_tally
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR, JsonFormatter
from search.engine import core
from search.engine.core import RequestBudget, ResolveRecord
from search.engine.deps import SearchDepsCell, search_deps
from search.engine.withheld_figures import WithdrawnReader
from tests.apis.search.scope import test_basis as basis
from tests.apis.search.support._harness import EMPTY_SDMX, member_walk_reader
from tests.apis.search.test_response_cache_e2e import QUERY_A, PinnedReader
from tests.apis.v2.answer.conftest import RELEASE
from tests.apis.v2.answer.doubles import Definitions, Ledger
from tests.apis.v2.answer.recorded import engine_answer
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS, QuestionLLM
from tests.apis.v2.answer.test_projection import PANEL, _offline
from tests.apis.v2.support import fake_graph_checks
from tests.class_admission import every_seat_taken
from tests.fixtures import PINNED_DATE, FakeGraph, PinnedDatetime
from tests.service_accounts import granting, service_headers

pytestmark = pytest.mark.usefixtures("_related_reads_inline")

PUBLISH = "publish"
REFRESH = "refresh"
PIN = "pin"
SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")
_PANEL = dict(PANEL)
_CARRIED = {
    "axis": "measure_basis",
    "option_id": "measure_basis:net",
    "provenance": "carried",
    "origin": {"kind": "text", "text": "net", "start": 0, "end": 3},
}


def _validator(schema: str):
    import jsonschema

    root = {
        "$ref": f"#/components/schemas/{schema}",
        "components": contract.document()["components"],
    }
    return jsonschema.Draft202012Validator(root)


_EVENT_SCHEMAS = {
    kind: _validator(ref["$ref"].rsplit("/", 1)[1])
    for kind, ref in contract.document()["paths"][route.PATH]["post"]["x-sse-events"].items()
    if isinstance(ref, dict)
}


# ---------------------------------------------------------------- doubles


class SpendingLLM:
    """The recorded bank behind a model client that reserves before each call, as
    `LLM._fetch_text` does under a spend scope."""

    def __init__(self, inner: object) -> None:
        self.inner = inner

    async def generate_structured(self, *, prompt: str, system: str, schema):
        scope = active_scope()
        if scope is not None:
            await scope.reserve(
                model="gemini-3.5-flash-lite", input_tokens=len(prompt), capped=True
            )
        return await self.inner.generate_structured(prompt=prompt, system=system, schema=schema)


def _services(definitions: Definitions, ledger: Ledger, **kwargs: Any) -> AnswerServices:
    """Route 4's services over the doubles."""
    principals = granting({PUBLISH: Grant.publish, REFRESH: Grant.refresh, PIN: Grant.pin})
    # A frozen clock: no bucket refills mid-test, so a refusal comes at the contract's limit.
    kwargs.setdefault("buckets", MinuteBuckets(clock=lambda: 1_000 * 10**9))
    return AnswerServices(
        callers=AnswerCallers(principals=principals, caller=CallerSettings()),
        ledger=lambda: ledger,  # type: ignore[arg-type,return-value]
        definitions=lambda: definitions,
        release_id=lambda: RELEASE,
        **kwargs,
    )


_SKILLS = SkillsIndex(skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False)
"""A built skills index that matches no skill, so every answer that asks for skills reads one
and stays storable."""


def _cell(
    *,
    llm: object | None = None,
    cache: ResponseCache | None = None,
    withdrawn: WithdrawnReader | None = None,
    graph: FakeGraph | None = None,
) -> SearchDepsCell:
    graph = graph or FakeGraph()
    if llm is None:
        llm = PinnedReader()
    deps = search_deps(
        graph=graph,
        resolver=None,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        sdmx=EMPTY_SDMX,
        materialise_graph=member_walk_reader(graph),
        generation=FakeGeneration(token="gen-a"),
        skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
        response_cache=cache,
        withdrawn_datasets=withdrawn,
    )
    cell = SearchDepsCell()
    cell.set(deps, request_scope=nullcontext)
    return cell


def _app(services: AnswerServices, cell: SearchDepsCell | None = None):
    return build_v2_app(
        [RouteGroup.SEARCH],
        search_deps=cell or _cell(),
        search_answers=services,
        edit_checks=fake_graph_checks(),
    )


@contextmanager
def _recorded(answers: Mapping[str, ResolveResponse], *, gate: asyncio.Event | None = None):
    """`route.resolve_async` answering from `answers`: the main request by the key `main`,
    a reading's parsed request by its first part's `variable_text`."""

    async def fake(request: ResolveRequest, **_: object) -> ResolveResponse:
        if gate is not None:
            await gate.wait()
        if isinstance(request.input, ParsedInput):
            key = request.input.parts[0].variable_text or ""
            if key in answers:
                return answers[key]
        return answers["main"]

    with patch.object(route, "resolve_async", fake):
        yield


@contextmanager
def _pinned_date() -> Iterator[None]:
    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        yield


# ---------------------------------------------------------------- the ASGI client


class Reply:
    def __init__(self, status: int, headers: dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = headers
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body)

    def events(self) -> list[tuple[str, Any]]:
        out = []
        for frame in self.body.decode().split("\n\n"):
            if not frame or frame.startswith(":"):
                continue
            kind, data = frame.split("\n", 1)
            out.append((kind.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
        return out

    def frames(self) -> list[str]:
        """Each event's data line, as sent."""
        return [
            frame.split("\n", 1)[1].removeprefix("data: ")
            for frame in self.body.decode().split("\n\n")
            if frame and not frame.startswith(":")
        ]


async def call(
    app,
    body: object,
    *,
    sse: bool = False,
    path: str = route.PATH,
    headers: Mapping[str, str] | None = None,
    leave_after: str | None = None,
    gone: bool = False,
    on_body: Callable[[bytes], Awaitable[None]] | None = None,
) -> Reply:
    """POST `body` to route 4. `leave_after` disconnects once the named event has arrived, and
    `gone` once the body has been read, after which every send raises as a server's does for
    a client that has gone. As uvicorn's `receive` does, a completed response reads as a
    disconnect. `on_body` is awaited with each body chunk the app sends."""
    raw = json.dumps(body).encode()
    sent = [(b"content-type", b"application/json")]
    if sse:
        sent.append((b"accept", b"text/event-stream"))
    sent += [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": sent,
        "client": ("203.0.113.7", 50000),
        "server": ("testserver", 80),
    }
    delivered = False
    left = asyncio.Event()
    if gone:
        left.set()
    status = 0
    reply_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": raw, "more_body": False}
        await left.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status
        if gone:
            raise OSError("the client has gone")
        if message["type"] == "http.response.start":
            status = message["status"]
            reply_headers.update({k.decode(): v.decode() for k, v in message["headers"]})
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            chunks.append(chunk)
            if leave_after is not None and f"event: {leave_after}\n".encode() in b"".join(chunks):
                left.set()
            if not message.get("more_body", False):
                left.set()
            if on_body is not None:
                await on_body(chunk)

    try:
        await app(scope, receive, send)
    except OSError:
        if not gone:
            raise
    return Reply(status, reply_headers, b"".join(chunks))


async def _drained() -> None:
    """Wait for every run a test left."""
    loop = asyncio.get_running_loop()
    pending = [run for run in route._RUNS if run.get_loop() is loop and not run.done()]
    await asyncio.gather(*pending, return_exceptions=True)


class _PinnedClock(datetime):
    """The request budget's clock stopped at noon UTC on `PINNED_DATE`."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return datetime(
            PINNED_DATE.year, PINNED_DATE.month, PINNED_DATE.day, 12, tzinfo=UTC
        ).astimezone(tz)


def _both(app, body: object, **kwargs: Any) -> tuple[Reply, Reply]:
    """The buffered reply, then the streamed one, both read on one UTC day.

    `as_of` is the UTC day each request reads, so two requests either side of midnight
    differ there by design; the stopped clock keeps the pair on one day.
    """

    async def run() -> tuple[Reply, Reply]:
        buffered = await call(app, body, **kwargs)
        streamed = await call(app, body, sse=True, **kwargs)
        await _drained()
        return buffered, streamed

    with patch.object(core, "datetime", _PinnedClock):
        return asyncio.run(run())


def _assert_contract(streamed: Reply) -> None:
    for kind, data in streamed.events():
        errors = [e.message for e in _EVENT_SCHEMAS[kind].iter_errors(data)]
        assert errors == [], (kind, errors)


def _assert_stream_equals_buffer(buffered: Reply, streamed: Reply) -> None:
    """`result` is the buffered body byte for byte, and part i is `result.parts[i]`."""
    frames = streamed.frames()
    kinds = [kind for kind, _ in streamed.events()]
    assert kinds[:2] == ["accepted", "interpretation"]
    assert kinds[-1] == "result"
    assert frames[-1].encode() == buffered.body
    result = buffered.json()
    parts = [
        frame for (kind, _), frame in zip(streamed.events(), frames, strict=True) if kind == "part"
    ]
    assert parts == [route.dumps(part) for part in result["parts"]]


# ---------------------------------------------------------------- tests


@pytest.mark.parametrize("case", ["crs-001", "crs-040", "weo-044", "ids-006"])
def test_the_stream_equals_the_buffered_body_on_recorded_answers(case):
    definitions = Definitions()
    with _recorded({"main": _PANEL[case]}):
        buffered, streamed = _both(_app(_services(definitions, Ledger())), {"question": "q"})
    assert (buffered.status, streamed.status) == (200, 200)
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    assert buffered.headers["cache-control"] == "no-store"
    assert buffered.headers["x-ratelimit-limit"] == "20"
    assert "X-RateLimit-Remaining" in buffered.headers["access-control-expose-headers"]


_ROW = WithheldRows(version_id="cv_other", stat_var="SV", first_period="2021")


class Withdrawn:
    """The datasets whose current stored version is withdrawn, None when it cannot be read."""

    def __init__(
        self, *ids: str, known: bool = True, rows: frozenset[WithheldRows] = frozenset()
    ) -> None:
        self.ids = frozenset(ids) if known else None
        self._rows = rows

    def begin(self) -> None: ...

    async def current(self) -> frozenset[str] | None:
        return self.ids

    def rows(self) -> frozenset[WithheldRows]:
        return self._rows


def _counted(part: DefinitePart) -> DefinitePart:
    """`part` with its provider side left open and 55 providers counted in 2025."""
    headline = Headline(
        year=2025,
        year_named=False,
        observations=55,
        series=55,
        role_counts={"financingProvider": 55},
        recent_years=[HeadlineYear(year=2025, observations=55, series=55, role_counts={})],
        recent_parties={2025: {"origin": 55}},
    )
    facts = [RoleAxisFact(role="origin", member_count=81, members_available=True)]
    resolved = part.spec.resolved.model_copy(
        update={
            "headline": headline,
            "role_axis_facts": facts,
            "entities": [e for e in part.spec.resolved.entities if e.role != "origin"],
        }
    )
    return part.model_copy(update={"spec": part.spec.model_copy(update={"resolved": resolved})})


@pytest.mark.parametrize("held", ["dataset", "row", "unchecked"])
def test_a_part_of_a_withdrawn_dataset_shows_no_figure_beside_one_that_shows_its_own(held):
    """The withheld part keeps its status and dataset and warns once, and so does one whose
    dataset is not withdrawn and can have a row that is. With no set of withdrawn datasets every
    part is withheld."""
    known = held != "unchecked"
    response, first, second = _two_definite_parts()
    response = _previewing(response, 1)
    (own, beside) = response.parts
    assert isinstance(own, DefinitePart)
    resolved = own.spec.resolved.stating_served_variables(frozenset({"another"}))
    own = own.model_copy(update={"spec": own.spec.model_copy(update={"resolved": resolved})})
    response = response.model_copy(update={"parts": [_counted(own), _counted(beside)]})
    rows = frozenset({_ROW}) if held == "row" else frozenset()
    services = lambda: _services(Definitions(), Ledger())  # noqa: E731
    with _recorded({"main": response}):
        plain = _both(_app(services()), {"question": "q"})[0].json()
        withdrawn = Withdrawn(*(() if rows else (second,)), known=known, rows=rows)
        buffered, streamed = _both(_app(services(), _cell(withdrawn=withdrawn)), {"question": "q"})

    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    # A stored copy would outlive a takedown, or a check that failed.
    assert {r.headers["cache-control"] for r in (buffered, streamed)} == {"no-store"}
    code = "observations_withdrawn" if known else "withdrawal_check_failed"
    parts = buffered.json()["parts"]
    withheld = [part for part in parts if code in {w["code"] for w in part.get("warnings", [])}]
    assert [p["dataset"]["id"] for p in withheld] == ([second] if known else [first, second])
    if known:
        assert parts[0] == plain["parts"][0]
    for part in withheld:
        before = plain["parts"][part["index"]]
        assert (part["status"], part["dataset"]) == ("definite", before["dataset"])
        # How many members hold data is read from the data.
        assert "members" in before and "members" not in part
        # So is how many had data in the years beside it.
        assert before["coverage"]["recent_years"] == [{"year": 2025, "providers": 55}]
        assert "recent_years" not in part.get("coverage", {})
        assert part["sentence"] != before["sentence"] or not re.search(r"\d", before["sentence"])


@pytest.mark.parametrize("known", [True, False], ids=["withdrawn", "unchecked"])
@pytest.mark.parametrize("elected", [True, False], ids=["elected", "near"])
def test_a_refusal_whose_near_match_is_withheld_is_answered(known, elected):
    """A part names the reading Search elected, and its warning that dataset, without how many
    series it has. It does not show a match that was only near, so no warning names that one,
    whose definition row the answer does not store."""
    stored = Path(__file__).parents[3] / "fixtures" / "consumer_surface_recordings"
    recorded = json.loads((stored / "elected-reading-refused.json").read_bytes())["v1"]
    response = Resolution.model_validate(
        {key: value for key, value in engine_answer(recorded).items() if key != "status"}
    )
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    assert part.no_data.elected_count
    if not elected:
        part.no_data.elected_count = None
    near = [
        part.no_data.flagged_match,
        part.no_data.alternate_match,
        *(part.no_data.nearest_real or ()),
    ]
    ids = [spec.spec_id for spec in near if spec is not None]
    assert ids
    definitions = Definitions()
    with _recorded({"main": response}):
        cell = _cell(withdrawn=Withdrawn(*ids, known=known))
        buffered, streamed = _both(_app(_services(definitions, Ledger()), cell), {"question": "q"})
    assert (buffered.status, streamed.status) == (200, 200)
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    (shown,) = buffered.json()["parts"]
    assert shown["status"] == "no_data"
    code = "observations_withdrawn" if known else "withdrawal_check_failed"
    named = {w["dataset"]["id"] for w in shown.get("warnings", []) if w["code"] == code}
    assert named == ({shown["dataset"]["id"]} if elected else set())
    assert ("dataset" in shown) == elected
    assert "elected_count" not in shown["refusal"].get("params", {})
    assert "DFO elected" not in shown["refusal"]["detail"]


@pytest.mark.parametrize("case", ["crs-001", "crs-040", "weo-044", "ids-006", "weo-008"])
def test_every_id_the_answer_names_has_its_row_written_before_its_part(case):
    definitions = Definitions()
    with _recorded({"main": _PANEL[case]}):
        _, streamed = _both(_app(_services(definitions, Ledger())), {"question": "q"})
    result = streamed.events()[-1][1]
    named = set(SPEC_ID.findall(json.dumps(result)))
    assert named
    assert definitions.written == named
    # The streamed run wrote its rows after the buffered run's.
    streamed_calls = definitions.calls[len(definitions.calls) // 2 :]
    sent: set[str] = set()
    for kind, data in streamed.events():
        if kind == "part":
            ids = set(SPEC_ID.findall(json.dumps(data)))
            assert ids <= {i for call in streamed_calls for i in call}
            sent |= ids
    assert sent == named


@pytest.mark.parametrize("case", ["crs-001", "weo-044"])
def test_a_quarantined_id_appears_in_no_event_buffered_or_streamed(case):
    with _recorded({"main": _PANEL[case]}):
        _, fresh = _both(_app(_services(Definitions(), Ledger())), {"question": "q"})
    ids = sorted(set(SPEC_ID.findall(json.dumps(fresh.events()[-1][1]))))
    assert ids
    held = ids[0]
    definitions = Definitions(quarantined=[held])
    with _recorded({"main": _PANEL[case]}):
        buffered, streamed = _both(_app(_services(definitions, Ledger())), {"question": "q"})
    for kind, data in streamed.events():
        assert held not in json.dumps(data), kind
    assert held not in buffered.body.decode()
    assert held not in definitions.written
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    refusals = [
        part["refusal"] for part in buffered.json()["parts"] if part["status"] == "unsupported"
    ]
    assert refusals
    assert {r["code"] for r in refusals} == {"identity_quarantined"}
    listed = contract.document()["paths"]["/v2/search/resolve"]["post"]["x-refusal-codes"]
    assert "identity_quarantined" in listed
    assert {r["action"] for r in refusals} == {contract.code_rules()["identity_quarantined"].action}


def test_a_mixed_answer_streams_both_parts_and_ends_with_result():
    response = _PANEL["weo-008"]
    with _recorded({"main": response}):
        buffered, streamed = _both(_app(_services(Definitions(), Ledger())), {"question": "q"})
    kinds = [kind for kind, _ in streamed.events()]
    assert kinds == ["accepted", "interpretation", "part", "part", "result"]
    result = buffered.json()
    assert result["status"] == "mixed"
    assert [p["status"] for p in result["parts"]] == ["no_data", "definite"]
    assert "refusal" in result["parts"][0]
    _assert_stream_equals_buffer(buffered, streamed)


def test_a_question_runs_the_engine_leaving_party_totals_out_and_settling_base_years():
    """Route 4 takes a base year the currency has a rate for where the question names none
    (`AnswerProfile.base_years_settled`), which a version 1 run does not. It mints every definition with an open party role leaving party totals out, so its
    engine run previews without them (`AnswerProfile.party_totals_left_out`), and a version
    1 run outside it keeps them."""
    seen: list[bool] = []

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        seen.append(current().party_totals_left_out and current().base_years_settled)
        return _PANEL["weo-008"]

    with patch.object(route, "resolve_async", engine):
        buffered, _streamed = _both(_app(_services(Definitions(), Ledger())), {"question": "q"})
    assert buffered.status == 200
    assert seen
    assert all(seen)
    assert current() == API


@pytest.mark.parametrize(
    ("body", "warns"),
    [({"parts": [{"text": "aid to Kenya"}]}, True), ({"question": "aid to Kenya"}, False)],
    ids=["parts", "question"],
)
def test_route_4_warns_of_an_unread_posted_base_on_a_parts_body_only(body: dict, warns: bool):
    """A parts body's engine run warns of a posted base no base is read from
    (`AnswerProfile.unread_base_warned`). A question body's run does not, since its base is the
    engine's own reading, and a version 1 run outside the route does not either."""
    seen: list[bool] = []

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        seen.append(current().unread_base_warned)
        return _PANEL["crs-001"]

    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(call(_app(_services(Definitions(), Ledger())), body))
    assert reply.status == 200
    assert seen
    assert all(seen) if warns else not any(seen)
    assert not current().unread_base_warned


def test_a_declined_question_is_a_200_answer_that_ends_with_result():
    with _pinned_date():
        buffered, streamed = _both(
            _app(_services(Definitions(), Ledger()), _cell(llm=_SpendingBank())),
            {"question": RECORDED_QUESTIONS["oos-temperature-guatemala-city"]},
        )
    assert buffered.status == 200
    assert buffered.json()["status"] == "declined"
    assert [kind for kind, _ in streamed.events()] == ["accepted", "interpretation", "result"]
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)


def _SpendingBank() -> SpendingLLM:
    return SpendingLLM(QuestionLLM())


def test_the_offline_engine_answers_the_same_on_both_transports():
    """The whole path: the engine runs with its observations, the readings, the projection."""
    ledger = Ledger()
    with _pinned_date():
        buffered, streamed = _both(
            _app(_services(Definitions(), ledger), _cell(llm=_SpendingBank())),
            {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]},
        )
    assert buffered.status == 200
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    assert ledger.reserved > 0
    # Each transport's answer counts its one part with its first reservation, and no more.
    assert ledger.reserved_parts == [1, 1]
    assert ledger.counted == []


def test_each_answers_request_line_states_its_model_use(caplog):
    """Each transport's line has its own answer's calls and cost, and only a stream times its
    first part."""
    caplog.set_level("INFO", logger="dfo_apis.v2.mount")
    with _pinned_date():
        _both(
            _app(_services(Definitions(), Ledger()), _cell(llm=_SpendingBank())),
            {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]},
        )
    buffered, streamed = (
        getattr(r, JSON_FIELDS_ATTR) for r in caplog.records if r.getMessage() == "v2_request"
    )
    assert buffered["model_calls"] == streamed["model_calls"] > 0
    assert buffered["model_cost_micros"] == streamed["model_cost_micros"] > 0
    assert buffered["cache"] == "inactive"
    assert buffered["corrections"] == streamed["corrections"] == []
    assert buffered["reader"].startswith("fallback:")
    assert buffered["fallback_reason"] == "no_url"
    assert buffered["first_part_ms"] is None
    assert 0 <= streamed["first_part_ms"] <= streamed["duration_ms"]
    assert 0 < buffered["first_byte_ms"] <= buffered["duration_ms"]


def _two_parts_apart() -> tuple[Resolution, set[str], set[str]]:
    """A recorded answer whose second part names an id its first does not, the ids of its
    first part, and the ids only its second part names."""
    from dfo_apis.v2.answer.projection import project_named
    from tests.apis.v2.answer.conftest import CONTEXT

    for _, response in PANEL:
        if len(response.parts) < 2:
            continue
        with edit_checks.unchecked():
            projected = project_named(response, context=CONTEXT)
        first, second = (set(projected.named.rows_of(p)) for p in projected.answer["parts"][:2])
        if second - first:
            return response, first, second - first
    raise AssertionError("no recorded answer has a second part with ids of its own")


def _previewing(response: Resolution, index: int) -> Resolution:
    """`response` with a point of `_ROW` in the preview of part `index`."""
    part = response.parts[index]
    assert isinstance(part, DefinitePart)
    series = ObservationSeries(
        stat_var=SeriesStatVarRef(ref=_ROW.stat_var),
        entities=[SeriesEntityRef(role="observationAbout", ref="country/KEN")],
        points=[ObservationPoint(date="2021", value=1.0)],
        total_obs=1,
    )
    preview = SpecObservations(series=[series], total_obs=1, truncated=False)
    resolved = part.spec.resolved.model_copy(update={"observations": preview})
    spec = part.spec.model_copy(update={"resolved": resolved})
    parts = list(response.parts)
    parts[index] = part.model_copy(update={"spec": spec})
    return response.model_copy(update={"parts": parts})


def _two_definite_parts() -> tuple[Resolution, str, str]:
    """A recorded answer whose first two parts are definite over two datasets, and their ids."""
    for _, response in PANEL:
        ids = [part.spec.spec_id for part in response.parts if isinstance(part, DefinitePart)]
        if len(ids) == len(response.parts) == 2 and ids[0] != ids[1]:
            return response, ids[0], ids[1]
    raise AssertionError("no recorded answer has two definite parts")


def test_an_answers_rows_are_one_write_and_its_failure_sends_no_part():
    response, first, second_only = _two_parts_apart()
    stored, failed = Definitions(), (Definitions(fail_on=0), Definitions(fail_on=0))
    streamed_ledger, buffered_ledger = Ledger(), Ledger()
    with _recorded({"main": response}):

        async def run() -> tuple[Reply, Reply, Reply]:
            whole = await call(_app(_services(stored, Ledger())), {"question": "q"})
            streamed = await call(
                _app(_services(failed[0], streamed_ledger)), {"question": "q"}, sse=True
            )
            buffered = await call(_app(_services(failed[1], buffered_ledger)), {"question": "q"})
            await _drained()
            return whole, streamed, buffered

        whole, streamed, buffered = asyncio.run(run())
    assert whole.status == 200
    (written,) = stored.calls
    assert first | second_only <= set(written)
    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "interpretation", "error"]
    assert (streamed_ledger.charged, buffered_ledger.charged) == (0, 0)
    error = events[-1][1]
    assert (error["code"], error["status"], error["action"]) == (
        "upstream_unavailable",
        503,
        "retry",
    )
    assert not (first | second_only) & set(SPEC_ID.findall(streamed.body.decode()))
    _assert_contract(streamed)
    assert buffered.status == 503
    assert buffered.json()["code"] == "upstream_unavailable"
    assert buffered.headers["retry-after"] == str(error["retry_after"])


@contextmanager
def _reserving(response: ResolveResponse) -> Iterator[None]:
    """`route.resolve_async` answering `response` after one model call's reservation, which
    counts the parts the body asks."""

    async def fake(request: ResolveRequest, **_: object) -> ResolveResponse:
        scope = active_scope()
        assert scope is not None
        await scope.reserve(model="gemini-3.5-flash-lite", input_tokens=1, capped=True)
        return response

    with patch.object(route, "resolve_async", fake):
        yield


@pytest.mark.parametrize(
    ("ending", "charged"),
    [
        ("answered", ("all", "all")),
        ("write-fault", (0, 0)),
        ("cut", (0, 0)),
    ],
)
def test_an_answer_that_called_a_model_is_charged_the_parts_it_delivered(
    monkeypatch, ending, charged
):
    """The first reservation counts the asked part and the stream or the `result` counts the
    rest; every exit settles the count to the parts the caller received: each `part` event
    of a stream, and every part or none of a buffered answer."""
    response, _, _ = _two_parts_apart()
    gate = threading.Event()
    if ending == "cut":
        short_budget(monkeypatch, soft=0.2, hard=0.5)
    ledgers = {"stream": Ledger(), "buffered": Ledger()}

    def definitions() -> Definitions:
        if ending == "cut":
            return Definitions(read_gate=gate)
        return Definitions(fail_on=0 if ending == "write-fault" else None)

    async def run() -> dict[str, Reply]:
        stream = await call(
            _app(_services(definitions(), ledgers["stream"])), {"question": "q"}, sse=True
        )
        buffered = await call(
            _app(_services(definitions(), ledgers["buffered"])), {"question": "q"}
        )
        gate.set()
        await _drained()
        return {"stream": stream, "buffered": buffered}

    with _reserving(response):
        replies = asyncio.run(run())
    from dfo_apis.v2.answer.projection import project_named
    from tests.apis.v2.answer.conftest import CONTEXT

    parts = len(project_named(response, context=CONTEXT).answer["parts"])
    expected = tuple(parts if c == "all" else c for c in charged)
    assert (ledgers["stream"].reserved_parts, ledgers["buffered"].reserved_parts) == ([1], [1])
    assert (ledgers["stream"].charged, ledgers["buffered"].charged) == expected
    assert (replies["buffered"].status == 200) is (ending == "answered")


def test_the_resolve_line_records_each_stage_after_the_engine_in_order(caplog):
    """One write stores the rows, then each part is counted before it leaves."""
    response, _, _ = _two_parts_apart()
    caplog.set_level("INFO", logger="search.engine.core")
    with _recorded({"main": response}):

        async def run() -> None:
            await call(_app(_services(Definitions(), Ledger())), {"question": "q"}, sse=True)
            await _drained()

        asyncio.run(run())
    [line] = [
        json.loads(r.getMessage().removeprefix("resolve "))
        for r in caplog.records
        if r.getMessage().startswith("resolve {")
    ]
    stages = [stage["stage"] for stage in line["stages"]]
    parts = stages.count("count_to")
    assert parts >= 2
    assert stages.index("first_part_emitted") < stages.index("first_part_sent")
    # The first part is sent while the run counts the rest, so its mark has no fixed place.
    assert [stage for stage in stages if stage != "first_part_sent"] == [
        "engine",
        "project_checked",
        "withhold_quarantined",
        "stored_rows",
        "count_to",
        "first_part_emitted",
        *["count_to"] * (parts - 1),
        "settled",
    ]
    ms = [stage["ms"] for stage in line["stages"]]
    assert ms == sorted(ms)


def test_a_failed_row_write_on_a_candidate_id_is_an_error_on_both_transports():
    response = _offline("cand-r3")
    assert isinstance(response, Resolution)
    rows = (Definitions(), Definitions(fail_on=0), Definitions(fail_on=0))
    ledgers = (Ledger(), Ledger(), Ledger())
    with _recorded({"main": response}):

        async def run() -> tuple[Reply, Reply, Reply]:
            whole = await call(_app(_services(rows[0], ledgers[0])), {"question": "q"})
            streamed = await call(_app(_services(rows[1], ledgers[1])), {"question": "q"}, sse=True)
            buffered = await call(_app(_services(rows[2], ledgers[2])), {"question": "q"})
            await _drained()
            return whole, streamed, buffered

        whole, streamed, buffered = asyncio.run(run())
    (part,) = whole.json()["parts"]
    candidates = {c["dataset"]["id"] for c in part["candidates"]}
    assert candidates
    assert set(rows[0].calls[0]) >= candidates

    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "interpretation", "error"]
    assert (events[-1][1]["status"], events[-1][1]["code"]) == (503, "upstream_unavailable")
    assert not SPEC_ID.search(streamed.body.decode())
    assert (buffered.status, buffered.json()["code"]) == (503, "upstream_unavailable")
    assert rows[1].rows == rows[2].rows == {}
    assert ledgers[0].counted == [1]
    assert ledgers[1].counted == ledgers[2].counted == []


def test_a_client_that_leaves_mid_run_still_gets_its_rows_written_and_its_answer_cached():
    """The real engine over a response cache: the run finishes after the client has gone,
    writes every row the answer names, and stores the answer in the cache."""
    cache = ResponseCache()
    definitions = Definitions()
    ledger = Ledger()

    async def run() -> Reply:
        reply = await call(
            _app(_services(definitions, ledger), _cell(cache=cache)),
            {"question": QUERY_A},
            sse=True,
            leave_after="accepted",
        )
        assert any(not run.done() for run in route._RUNS)
        await _drained()
        return reply

    with _pinned_date():
        reply = asyncio.run(run())
    assert [kind for kind, _ in reply.events()] == ["accepted"]
    assert definitions.written
    assert cache.stats().entries
    # Each part was counted before its event left, and no `part` frame was sent.
    assert ledger.counted
    assert ledger.charged == 0


def test_a_buffered_client_gone_before_the_body_is_charged_no_part():
    """The server's send of the body raises for a client that has gone, so no part is
    delivered and the parts counted are taken back."""
    ledger = Ledger()
    with _recorded({"main": _PANEL["weo-044"]}):

        async def run() -> Reply:
            reply = await call(_app(_services(Definitions(), ledger)), {"question": "q"}, gone=True)
            await _drained()
            return reply

        reply = asyncio.run(run())
    assert reply.body == b""
    assert ledger.counted == [1, 1, 1]
    assert ledger.charged == 0


def _stalling_first_part(seconds: float) -> Callable[[bytes], Awaitable[None]]:
    """A client that holds the send of the first `part` frame for `seconds`."""
    stalled = False

    async def on_body(chunk: bytes) -> None:
        nonlocal stalled
        if chunk.startswith(b"event: part\n") and not stalled:
            stalled = True
            await asyncio.sleep(seconds)

    return on_body


def test_a_slow_steady_stream_gets_every_part_and_gives_its_permit_back_first(monkeypatch):
    """Each frame's send takes longer than the delivery wait would allow the whole stream, but
    the stream keeps taking frames, so it gets every part and `result`, is charged them all,
    and the answer's permit is free before the last frame leaves."""
    monkeypatch.setattr(route, "DELIVERY_WAIT_S", 0.1)
    services = _services(Definitions(), Ledger())
    ledger = services.ledger()
    active_at_result: list[int] = []

    async def slow(chunk: bytes) -> None:
        if chunk.startswith(b"event: result\n"):
            active_at_result.append(current_classes().busy(WorkClass.answer))
        await asyncio.sleep(0.06)

    with _recorded({"main": _PANEL["weo-044"]}):

        async def run() -> Reply:
            reply = await call(_app(services), {"question": "q"}, sse=True, on_body=slow)
            await _drained()
            return reply

        reply = asyncio.run(run())
    kinds = [kind for kind, _ in reply.events()]
    assert kinds == ["accepted", "interpretation", "part", "part", "part", "result"]
    assert ledger.charged == 3
    assert active_at_result == [0]


def test_a_stream_past_the_delivery_wait_ends_and_is_charged_the_parts_it_sent(monkeypatch, caplog):
    """The first `part` frame's send outlasts the wait: the run settles counting that part in
    flight, logs the cut, and the stream ends with `service_unavailable` before the next."""
    monkeypatch.setattr(route, "DELIVERY_WAIT_S", 0.01)
    caplog.set_level("WARNING", logger=route.__name__)
    ledger = Ledger()
    with _recorded({"main": _PANEL["weo-044"]}):

        async def run() -> Reply:
            reply = await call(
                _app(_services(Definitions(), ledger)),
                {"question": "q"},
                sse=True,
                on_body=_stalling_first_part(0.3),
            )
            await _drained()
            return reply

        reply = asyncio.run(run())
    events = reply.events()
    assert [kind for kind, _ in events] == ["accepted", "interpretation", "part", "error"]
    assert events[-1][1]["code"] == "service_unavailable"
    assert ledger.counted == [1, 1, 1]
    assert ledger.charged == 1
    [cut] = [r for r in caplog.records if r.getMessage() == "route4_delivery_cut"]
    fields = cut.__dict__[JSON_FIELDS_ATTR]
    assert (fields["sent"], fields["sending"]) == (0, 1)


def test_a_buffered_answer_that_starts_past_the_delivery_wait_answers_503_uncharged(
    monkeypatch,
):
    monkeypatch.setattr(route, "DELIVERY_WAIT_S", 0.01)
    start = route._BufferedAnswer.__call__

    async def late(self, scope, receive, send) -> None:
        await asyncio.sleep(0.2)
        await start(self, scope, receive, send)

    monkeypatch.setattr(route._BufferedAnswer, "__call__", late)
    ledger = Ledger()
    with _recorded({"main": _PANEL["weo-044"]}):

        async def run() -> Reply:
            reply = await call(_app(_services(Definitions(), ledger)), {"question": "q"})
            await _drained()
            return reply

        reply = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert ledger.counted == [1, 1, 1]
    assert ledger.charged == 0


@pytest.mark.parametrize(
    ("refusal", "retry_after"),
    [
        (
            SpendExhausted(
                share=Share.ANONYMOUS,
                hourly=False,
                window=Window(limit=1, used=1, reset_seconds=60),
            ),
            "60",
        ),
        (LedgerUnavailable(), "1"),
    ],
    ids=["share-spent", "ledger-fault"],
)
def test_a_refused_reservation_answers_model_unavailable(refusal, retry_after):
    """A reservation the ledger refuses, or a store fault, writes no count: the answer's count
    goes with its first reservation, so neither is written without the other."""
    definitions = Definitions()
    ledger = Ledger(refusal=refusal)
    with _pinned_date():
        buffered, streamed = _both(
            _app(_services(definitions, ledger), _cell(llm=_SpendingBank())),
            {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]},
        )
    assert (ledger.reserved_parts, ledger.counted) == ([], [])
    assert buffered.status == 503
    assert buffered.json()["code"] == "model_unavailable"
    assert buffered.headers["retry-after"] == retry_after
    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "error"]
    assert events[-1][1]["code"] == "model_unavailable"
    assert definitions.calls == []


def test_a_cache_hit_is_answered_while_the_anonymous_share_is_spent():
    """A question the response cache holds makes no model call, so it reserves nothing and is
    answered with the anonymous share spent; the same question with an empty cache is
    refused."""
    spent = Ledger(
        refusal=SpendExhausted(
            share=Share.ANONYMOUS, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
        )
    )
    held = ResponseCache()

    def cell(cache: ResponseCache) -> SearchDepsCell:
        llm = PinnedReader()
        return _cell(llm=SpendingLLM(llm), cache=cache)

    async def run() -> tuple[Reply, Reply, Reply]:
        stored = await call(
            _app(_services(Definitions(), Ledger()), cell(held)), {"question": QUERY_A}
        )
        await _drained()
        hit = await call(_app(_services(Definitions(), spent), cell(held)), {"question": QUERY_A})
        miss = await call(
            _app(_services(Definitions(), spent), cell(ResponseCache())), {"question": QUERY_A}
        )
        await _drained()
        return stored, hit, miss

    with _pinned_date():
        stored, hit, miss = asyncio.run(run())
    assert stored.status == 200
    assert held.stats().entries
    assert hit.status == 200
    assert hit.json()["parts"] == stored.json()["parts"]
    assert miss.status == 503
    assert miss.json()["code"] == "model_unavailable"


def test_a_refusal_that_a_reading_of_an_ambiguous_name_swallows_still_answers_503():
    """The readings of an ambiguous name catch every failure of a run and mark the part
    partial (`expand._read_one`), as the fan-out turns a part's failure into a no_data part.
    The route answers the ledger's refusal all the same."""
    refusal = SpendExhausted(
        share=Share.ANONYMOUS, hourly=True, window=Window(limit=1, used=1, reset_seconds=30)
    )
    congo = _offline("ent-congo-ambiguous")
    assert congo is not None

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        if isinstance(request.input, ParsedInput):
            scope = active_scope()
            assert scope is not None
            await scope.reserve(model="gemini-3.5-flash-lite", input_tokens=10, capped=True)
        return congo

    definitions = Definitions()
    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(
            call(
                _app(_services(definitions, Ledger(refusal=refusal))), {"question": "aid to Congo"}
            )
        )
    assert reply.status == 503
    assert reply.json()["code"] == "model_unavailable"
    assert reply.headers["retry-after"] == "30"
    assert definitions.calls == []


def test_skip_cache_from_a_caller_that_is_not_first_party_is_forbidden_before_any_work():
    ledger = Ledger()
    with _recorded({}):
        app = _app(_services(Definitions(), ledger))
        reply = asyncio.run(call(app, {"question": "q", "skip_cache": True}))
        allowed = asyncio.run(
            call(app, {"question": "q", "skip_cache": True}, headers=service_headers("nope"))
        )
    assert reply.status == allowed.status == 403
    assert reply.json()["code"] == "forbidden"
    assert ledger.counted == []
    assert "x-ratelimit-limit" in reply.headers


def test_skip_cache_from_the_publish_principal_runs_uncached():
    with _recorded({"main": _PANEL["crs-001"]}):
        reply = asyncio.run(
            call(
                _app(_services(Definitions(), Ledger())),
                {"question": "q", "skip_cache": True},
                headers=service_headers(PUBLISH),
            )
        )
    assert reply.status == 200


@pytest.mark.parametrize(
    ("body", "pointer"),
    [
        ({"parts": [{"text": "aid"}], "route": True}, "/route"),
        ({"question": "q", "parts": [{"text": "aid"}]}, ""),
        ({"question": "x" * 2001}, "/question"),
        ({"parts": []}, "/parts"),
        ({"parts": [{"text": "aid", "steps": [{}]}]}, "/parts/0/steps/0/verb"),
        ({"base": "spec_" + "a" * 32, "text": "only Kenya"}, "/text"),
        (
            {"parts": [{"text": "aid", "steps": [{"verb": "rank", "phrase": "x" * 201}]}]},
            "/parts/0/steps/0/phrase",
        ),
        (
            {"parts": [{"text": "aid", "open_roles": ["provider", "recipient", "provider"]}]},
            "/parts/0/open_roles",
        ),
        (
            {"parts": [{"text": "aid"}], "context": {"user_message": "x" * 4001}},
            "/context/user_message",
        ),
        (
            {"parts": [{"text": "aid"}], "context": {"carried_entries": [_CARRIED] * 17}},
            "/context/carried_entries",
        ),
        (
            {"question": "q", "context": {"user_message": "aid"}},
            "/context",
        ),
        (
            {
                "parts": [
                    {"text": "aid per person", "quantity": {"form": "per_person", "base": "GDP"}}
                ]
            },
            "/parts/0/quantity/form",
        ),
        (
            {"parts": [{"text": "aid as a share", "quantity": {"form": "share", "scale": 1000}}]},
            "/parts/0/quantity/form",
        ),
        ({"parts": [{"text": "aid", "code": f"C{i}"} for i in range(33)]}, "/parts"),
        ({"parts": [{"text": "aid", "code": "C"}] * 6 + [{"text": "aid"}]}, "/parts"),
    ],
    ids=[
        "route-on-parts",
        "two-kinds",
        "long-question",
        "no-parts",
        "empty-step",
        "base-text",
        "long-step-phrase",
        "three-open-roles",
        "long-user-message",
        "seventeen-carried-entries",
        "context-on-question",
        "base-off-a-ratio",
        "scale-off-per-head-base",
        "thirty-three-codes",
        "seventh-part-without-a-code",
    ],
)
@pytest.mark.parametrize("sse", [False, True], ids=["buffered", "stream"])
def test_a_body_outside_the_schema_answers_request_invalid_before_any_count(body, pointer, sse):
    ledger = Ledger()
    with _recorded({}):
        reply = asyncio.run(call(_app(_services(Definitions(), ledger)), body, sse=sse))
    assert reply.status == 400
    assert (reply.json()["code"], reply.json()["pointer"]) == ("request_invalid", pointer)
    assert ledger.counted == []
    assert ledger.daily == {}


def _entry(**changed: object) -> dict:
    """A carried entry at every length limit of v1's scope `Entry`, with `changed` set."""
    return {
        "axis": "sector",
        "option_id": "sector:" + "1" * 121,
        "provenance": "carried",
        "concept": "c" * 64,
        "origin": {"kind": "choice", "choice_id": "x" * 256},
    } | changed


_TEXT_ORIGIN = {"kind": "text", "text": "w" * 256, "start": 0, "end": 256}


@pytest.mark.parametrize(
    ("context", "accepted"),
    [
        ({"user_message": "m" * 4000, "carried_entries": [_entry()] * 16}, True),
        ({"carried_entries": [_entry(origin=_TEXT_ORIGIN, concept="")]}, True),
        ({"user_message": "m" * 4001}, False),
        ({"user_message": ""}, False),
        ({"carried_entries": [_entry()] * 17}, False),
        ({"carried_entries": [_entry(option_id="sector:" + "1" * 122)]}, False),
        ({"carried_entries": [_entry(concept="c" * 65)]}, False),
        ({"carried_entries": [_entry(origin={"kind": "choice", "choice_id": "x" * 257})]}, False),
        ({"carried_entries": [_entry(origin=_TEXT_ORIGIN | {"text": "w" * 257})]}, False),
        ({"carried_entries": [_entry(origin=_TEXT_ORIGIN | {"start": -1})]}, False),
        ({"carried_entries": [_entry(provenance="explicit")]}, False),
        ({"carried_entries": [_entry(axis="region")]}, False),
    ],
    ids=[
        "at-every-limit",
        "text-origin-empty-concept",
        "long-message",
        "empty-message",
        "seventeen-entries",
        "long-option",
        "long-concept",
        "long-choice",
        "long-origin-text",
        "negative-offset",
        "explicit",
        "option-off-its-axis",
    ],
)
def test_route_4_takes_the_context_the_v1_parsed_door_takes(context: dict, accepted: bool):
    """A parts body's context passes route 4's schema and request mapping exactly when the
    v1 parsed door takes the same members."""
    v1 = {"kind": "parsed", "parts": [{"variable_text": "aid"}], **context}
    try:
        ParsedInput.model_validate(v1)
    except ValidationError:
        assert not accepted
    else:
        assert accepted
    body = {"parts": [{"text": "aid"}], "context": context}
    try:
        route.mapped_request(route._check_schema(body))
    except ProblemError as refused:
        assert not accepted, refused.detail
    else:
        assert accepted


def test_a_parts_body_context_reaches_the_engine_as_v1_states_it():
    context = {"user_message": "bilateral aid to Kenya", "carried_entries": [_CARRIED]}
    seen: list[ResolveRequest] = []

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        seen.append(request)
        return _PANEL["crs-001"]

    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(
            call(
                _app(_services(Definitions(), Ledger())),
                {"parts": [{"text": "aid to Kenya"}], "context": context},
            )
        )
    assert reply.status == 200
    v1 = ResolveRequest.model_validate(
        {"input": {"kind": "parsed", "parts": [{"variable_text": "aid to Kenya"}], **context}}
    )
    assert isinstance(v1.input, ParsedInput)
    main = seen[0].input
    assert isinstance(main, ParsedInput)
    assert (main.user_message, main.carried_entries) == (
        v1.input.user_message,
        v1.input.carried_entries,
    )


@pytest.mark.parametrize(
    ("recipient", "status"), [(False, "definite"), (True, "no_data")], ids=["donor", "recipient"]
)
def test_headline_oda_answers_a_donors_total_and_refuses_a_recipients_receipts(
    monkeypatch, recipient: bool, status: str
):
    basis._cover(monkeypatch, basis._DAC1_MEMBERS)
    entities = [{"text": "United States", "role": "provider"}]
    if recipient:
        entities.append({"text": "Kenya", "role": "recipient"})
    cell = _cell(llm=basis._PickingLLM(), graph=basis._graph("headline ODA", basis._ALL_MEMBERS))
    body = {"parts": [{"text": "headline ODA", "entities": entities, "time": "2022"}]}
    reply = asyncio.run(call(_app(_services(Definitions(), Ledger()), cell), body))
    assert reply.status == 200, reply.json()
    (part,) = reply.json()["parts"]
    assert part["status"] == status
    unread = [
        d["asked"] for d in part.get("departures", []) if d["code"] == "measure_not_recognised"
    ]
    assert unread == (["headline"] if recipient else [])


def test_a_parts_body_with_no_model_call_counts_its_parts_when_emitted():
    ledger = Ledger()
    response = _PANEL["crs-040"]
    body = {"parts": [{"text": "aid to Kenya"}, {"text": "aid to Ghana"}]}
    with _recorded({"main": response}):
        reply = asyncio.run(call(_app(_services(Definitions(), ledger)), body))
    assert reply.status == 200
    assert ledger.counted == [1, 1]
    assert reply.json()["question"] == "aid to Kenya; aid to Ghana"


def test_a_question_with_no_model_call_counts_every_part_of_its_answer_once():
    """A client that stays connected is charged every part once its run has settled."""
    ledger = Ledger()

    async def run() -> None:
        await call(_app(_services(Definitions(), ledger)), {"question": "q"})
        await _drained()

    with _recorded({"main": _PANEL["weo-044"]}):
        asyncio.run(run())
    assert ledger.reserved_parts == []
    assert ledger.counted == [1, 1, 1]
    assert ledger.charged == 3


def test_the_minute_bucket_refuses_rate_limited_with_its_headers():
    with _recorded({"main": _PANEL["crs-001"]}):
        app = _app(_services(Definitions(), Ledger()))

        async def run() -> list[Reply]:
            replies = [await call(app, {"question": "q"}) for _ in range(21)]
            await _drained()
            return replies

        replies = asyncio.run(run())
    assert [r.status for r in replies[:20]] == [200] * 20
    last = replies[-1]
    assert last.status == 429
    assert last.json()["code"] == "rate_limited"
    assert last.headers["x-ratelimit-remaining"] == "0"
    assert int(last.headers["retry-after"]) >= 1


@pytest.mark.parametrize("sse", [False, True])
def test_an_invalid_principal_and_an_empty_bucket_are_refused_before_capacity(sse):
    """At capacity a caller still learns it is unauthenticated (401) or over its per-minute
    allowance (429, with its headers); capacity is checked before the token is taken."""
    ledger = Ledger()
    services = _services(Definitions(), ledger)

    async def run() -> tuple[Reply, Reply]:
        app = _app(services)
        for _ in range(20):
            assert (await call(app, {"question": "q"})).status == 200
        await _drained()
        full = [
            every_seat_taken(current_classes(), work)
            for work in (WorkClass.answer, WorkClass.stream)
        ]
        with full[0], full[1]:
            invalid = await call(
                app, {"question": "q"}, sse=sse, headers={"x-dfo-caller-principal": "wrong"}
            )
            over = await call(app, {"question": "q"}, sse=sse)
        return invalid, over

    with _recorded({"main": _PANEL["crs-001"]}):
        invalid, over = asyncio.run(run())
    assert (invalid.status, invalid.json()["code"]) == (401, "unauthenticated")
    assert (over.status, over.json()["code"]) == (429, "rate_limited")
    assert over.headers["x-ratelimit-remaining"] == "0"


def test_a_full_instance_refuses_a_stream_with_capacity_exhausted():
    services = _services(Definitions(), Ledger())
    full = every_seat_taken(current_classes(), WorkClass.stream)
    with full, _recorded({"main": _PANEL["crs-001"]}):
        reply = asyncio.run(call(_app(services), {"question": "q"}, sse=True))
    assert reply.status == 503
    assert reply.json()["code"] == "capacity_exhausted"


def test_an_unregistered_base_answers_dataset_unknown_before_any_read():
    from tests.apis.v2.options_support import StoredDatasets

    body = {"base": "spec_" + "a" * 32}
    app = build_v2_app(
        [RouteGroup.SEARCH],
        datasets=StoredDatasets({}).runtime(),
        search_deps=_cell(),
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(),
    )
    with _recorded({}):
        reply = asyncio.run(call(app, body))
    assert reply.status == 404
    assert reply.json()["code"] == "dataset_unknown"


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (DatasetStoreConnectionError("dead"), 503, "service_unavailable"),
        (pg8000.exceptions.InterfaceError("network error"), 503, "service_unavailable"),
        (pg8000.exceptions.DatabaseError({"C": "57014"}), 503, "service_unavailable"),
        (SpecRegistryStoreError("down", transient=True), 503, "service_unavailable"),
        (pg8000.exceptions.DatabaseError({"C": "42601"}), 500, "internal_error"),
        (SpecRegistryStoreError("a fault"), 500, "internal_error"),
    ],
    ids=["dial", "transport", "cut", "registry", "bad-statement", "registry-fault"],
)
def test_a_base_whose_store_does_not_answer_is_retryable(monkeypatch, failure, status, code):
    """A statement the store refuses for good stays a fault of the service."""
    from dfo_apis.v2.answer import base
    from tests.apis.v2.options_support import StoredDatasets

    def stored(*_: object) -> None:
        raise failure

    monkeypatch.setattr(base, "stored_dataset", stored)
    app = build_v2_app(
        [RouteGroup.SEARCH],
        datasets=StoredDatasets({}).runtime(),
        search_deps=_cell(),
        search_answers=_services(Definitions(), Ledger()),
        edit_checks=fake_graph_checks(),
    )
    reply = asyncio.run(call(app, {"base": "spec_" + "a" * 32}))
    assert (reply.status, reply.json()["code"]) == (status, code)


def test_route_4_is_absent_without_the_search_group():
    app = build_v2_app([RouteGroup.SERVICE], release_id=lambda: RELEASE)
    reply = asyncio.run(call(app, {"question": "q"}))
    assert reply.status == 404
    assert reply.json()["code"] == "not_found"


def test_a_definite_offline_answer_names_no_id_without_a_row():
    """`project_named` over the offline candidates answer names exactly the ids it minted."""
    from dfo_apis.v2.answer.projection import project_named
    from dfo_apis.v2.naming import named_ids
    from tests.apis.v2.answer.conftest import CONTEXT

    response = _offline("cand-r3")
    assert isinstance(response, Resolution)
    with edit_checks.unchecked():
        projected = project_named(response, context=CONTEXT)
    written = set(projected.named.rows_of(projected.answer))
    assert written == set(SPEC_ID.findall(json.dumps(projected.answer)))
    assert written == named_ids(projected.answer)
    assert written


def test_an_answer_naming_an_id_outside_its_definitions_sends_no_part_naming_it(
    monkeypatch, caplog
):
    """A step after the projection that adds an id fails at the emit, on both transports,
    and no event names the id."""
    from dfo_apis.v2.answer import projection
    from dfo_apis.v2.answer.named import dataset_ref

    stray = "spec_" + "f" * 32
    real = projection.project

    def leaky(response: ResolveResponse, *, context):
        answer = real(response, context=context)
        answer["parts"][0]["dataset"] = dataset_ref(stray)
        return answer

    monkeypatch.setattr(projection, "project", leaky)
    definitions = Definitions()
    with _recorded({"main": _PANEL["crs-001"]}):
        buffered, streamed = _both(_app(_services(definitions, Ledger())), {"question": "q"})

    assert (buffered.status, buffered.json()["code"]) == (500, "internal_error")
    events = streamed.events()
    assert [kind for kind, _ in events] == ["accepted", "interpretation", "error"]
    assert (events[-1][1]["status"], events[-1][1]["code"]) == (500, "internal_error")
    assert stray not in streamed.body.decode()
    assert stray not in definitions.written
    assert any(stray in record.getMessage() for record in caplog.records)


def test_an_id_in_the_words_of_a_question_names_no_dataset():
    from dfo_apis.v2.answer import projection
    from tests.apis.v2.answer.conftest import CONTEXT

    words = "spec_" + "f" * 32
    response = _PANEL["crs-001"].model_copy(
        update={"query_echo": _PANEL["crs-001"].query_echo.model_copy(update={"raw_query": words})}
    )
    with edit_checks.unchecked():
        projected = projection.project_named(response, context=CONTEXT)
    assert projected.answer["question"] == words
    assert words not in projected.named.rows_of(projected.answer)


# ---------------------------------------------------------------- one deadline


def short_budget(monkeypatch, *, soft: float, hard: float) -> list[RequestBudget]:
    """Make route 4's budget `soft` and `hard` seconds from when it is built; the list has
    each budget built."""
    built: list[RequestBudget] = []

    def budget(*, kind: str) -> RequestBudget:
        now = time.monotonic()
        built.append(
            RequestBudget(
                start_ms=int(now * 1000),
                soft=now + soft,
                hard=now + hard,
                day=datetime.now(UTC).date(),
            )
        )
        return built[-1]

    monkeypatch.setattr(route, "request_budget", budget)
    return built


def test_readings_past_the_soft_deadline_are_cut_inside_the_requests_one_budget(monkeypatch):
    """The run and the readings of its ambiguous name share the route's one budget: readings
    still going at its soft deadline are cancelled, and the part stays `no_data`."""
    built = short_budget(monkeypatch, soft=0.3, hard=20.0)
    congo = _offline("ent-congo-ambiguous")
    assert congo is not None
    budgets: list[object] = []
    cancelled: list[str] = []

    async def engine(request: ResolveRequest, **kwargs: object) -> ResolveResponse:
        if isinstance(request.input, ParsedInput):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.append(request.input.parts[0].variable_text or "")
                raise
        budgets.append(kwargs.get("budget"))
        return congo

    async def run() -> tuple[Reply, float]:
        started = time.monotonic()
        reply = await call(_app(_services(Definitions(), Ledger())), {"question": "aid to Congo"})
        return reply, time.monotonic() - started

    with patch.object(route, "resolve_async", engine):
        reply, took = asyncio.run(run())
    assert reply.status == 200
    (part,) = reply.json()["parts"]
    assert part["status"] == "no_data"
    assert cancelled
    assert budgets == built
    assert len(built) == 1
    assert 0.3 <= took < 20.0, "the readings ran to the hard deadline, not the soft one"


def test_a_question_running_across_midnight_reads_one_day_in_every_run_and_in_as_of(
    monkeypatch,
):
    """The run, the readings of its ambiguous name and `as_of` read the day of the request's
    one budget, so a question running across midnight UTC reads one day throughout."""
    reads: list[None] = []

    class Rolling(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            reads.append(None)
            return datetime(2026, 12, 17, 23, 59, 59, tzinfo=UTC) + timedelta(seconds=len(reads))

    monkeypatch.setattr(core, "datetime", Rolling)
    congo = _offline("ent-congo-ambiguous")
    assert congo is not None
    days: list[date] = []

    async def engine(request: ResolveRequest, **kwargs: Any) -> ResolveResponse:
        days.append(kwargs["budget"].day)
        return congo

    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(
            call(_app(_services(Definitions(), Ledger())), {"question": "aid to Congo"})
        )
    assert reply.status == 200
    assert len(days) > 1
    assert set(days) == {date.fromisoformat(reply.json()["as_of"])}


def test_an_answer_no_family_holds_is_a_typed_problem():
    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        raise FamilyUnplaced("Ambiguous family")

    with patch.object(route, "resolve_async", engine):
        buffered, streamed = _both(_app(_services(Definitions(), Ledger())), {"question": "q"})
    assert (buffered.status, buffered.json()["code"]) == (422, "facet_not_available")
    assert buffered.json()["detail"] == FamilyUnplaced.detail
    kind, problem = streamed.events()[-1]
    assert (kind, problem["code"]) == ("error", "facet_not_available")


@pytest.mark.parametrize(
    ("failure", "event"),
    [
        pytest.param(LLMInfraError("zebra: key rejected"), True, id="model"),
        pytest.param(GraphInfraError("zebra: 500", upstream_status=500), True, id="graph"),
        pytest.param(QuestionUnread(), True, id="unread"),
        pytest.param(PoolTimeoutError("zebra"), False, id="store"),
    ],
)
def test_an_answer_a_service_fails_logs_the_cause_without_the_question(failure, event):
    """The alert on searches counts the event, once for each answer on either transport."""

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        raise failure

    formatted: list[dict[str, Any]] = []
    formatter = JsonFormatter(project=None)

    class Lines(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.ERROR:
                formatted.append(json.loads(formatter.format(record)))

    handler = Lines()
    route.logger.addHandler(handler)
    try:
        with patch.object(route, "resolve_async", engine):
            replies = _both(_app(_services(Definitions(), Ledger())), {"question": "zebra"})
    finally:
        route.logger.removeHandler(handler)

    assert replies[0].status == 503
    assert len(formatted) == 2
    for line in formatted:
        assert line.get("event") == ("search_engine_infra_error" if event else None)
        assert type(failure).__name__ in line["message"]
        assert "zebra" not in json.dumps(line)


@pytest.mark.parametrize("phase", ["engine", "projection"])
def test_a_phase_past_the_hard_deadline_ends_the_answer_there(monkeypatch, caplog, phase):
    """The phase sleeps 30 s, so an answer that waits it out takes at least 30 s; the 15 s bound
    tells the two apart however loaded the runner is. The log names the phase the deadline
    ended and holds no word of the question."""
    short_budget(monkeypatch, soft=0.2, hard=0.5)

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        if phase == "engine":
            await asyncio.sleep(30)
        return _PANEL["crs-001"]

    async def expand(response: ResolveResponse, **_: object) -> ResolveResponse:
        return response

    async def project(*_: object, **__: object):
        await asyncio.sleep(30)
        raise AssertionError("the projection outlived its deadline")

    monkeypatch.setattr(route, "expand_candidates", expand)
    monkeypatch.setattr(route, "project_checked", project)

    async def run() -> tuple[Reply, float]:
        started = time.monotonic()
        reply = await call(_app(_services(Definitions(), Ledger())), {"question": "zebra finance"})
        await _drained()
        return reply, time.monotonic() - started

    with patch.object(route, "resolve_async", engine):
        reply, took = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert took < 15
    [line] = [r.getMessage() for r in caplog.records if "ran out of time" in r.getMessage()]
    assert f"in its {phase} phase" in line
    assert ("engine at" in line) is (phase == "projection")
    assert "zebra" not in line


def test_an_answer_whose_engine_run_ends_past_the_hard_deadline_is_not_projected(monkeypatch):
    """An engine run that returns after the hard deadline without yielding to the loop gets
    past the run's timeout; the projection is not started, and the answer fails there."""
    short_budget(monkeypatch, soft=0.05, hard=0.1)
    projected: list[object] = []

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        time.sleep(0.2)
        return _PANEL["crs-001"]

    async def expand(response: ResolveResponse, **_: object) -> ResolveResponse:
        return response

    async def project(*args: object, **kwargs: object):
        projected.append(args)
        raise AssertionError("projected past the deadline")

    monkeypatch.setattr(route, "expand_candidates", expand)
    monkeypatch.setattr(route, "project_checked", project)
    services = _services(Definitions(), Ledger())

    async def run() -> Reply:
        reply = await call(_app(services), {"question": "q"})
        await _drained()
        return reply

    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert projected == []
    assert current_classes().busy(WorkClass.answer) == 0


def test_the_projections_graph_reads_run_under_the_hard_deadline(monkeypatch):
    """The projection's edit checks read the graph, so they read under the request's hard
    deadline (`request_deadline`), as the engine run does."""
    from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

    seen: list[float | None] = []

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        return _PANEL["crs-001"]

    async def expand(response: ResolveResponse, **_: object) -> ResolveResponse:
        return response

    async def project(*args: object, **kwargs: object):
        seen.append(bounded_deadline(None))
        raise ProblemError("service_unavailable")

    monkeypatch.setattr(route, "expand_candidates", expand)
    monkeypatch.setattr(route, "project_checked", project)
    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(call(_app(_services(Definitions(), Ledger())), {"question": "q"}))
    assert reply.status == 503
    (deadline,) = seen
    assert deadline is not None


@pytest.mark.parametrize("body", [{"question": "q"}, {"base": "spec_" + "a" * 32}])
def test_a_worker_thread_cut_at_the_hard_deadline_keeps_the_answers_permit(monkeypatch, body):
    """A worker thread the answer starts, the engine's or the base describe's, that the hard
    deadline cuts goes on running, and the answer's permit stays taken until it returns. The
    loop's default executor is the platform's, as the app's lifespan installs it."""
    from dfo_apis.v2.answer import base
    from dfo_data_tools.platform.runtime.executor import SaturationTrackingExecutor
    from tests.apis.v2.options_support import StoredDatasets

    short_budget(monkeypatch, soft=0.1, hard=0.3)
    release = threading.Event()

    async def engine(request: ResolveRequest, **_: object) -> ResolveResponse:
        await asyncio.to_thread(release.wait)
        return _PANEL["crs-001"]

    def stored(*_: object) -> None:
        release.wait()

    monkeypatch.setattr(route, "resolve_async", engine)
    monkeypatch.setattr(base, "stored_dataset", stored)
    services = _services(Definitions(), Ledger())
    app = build_v2_app(
        [RouteGroup.SEARCH],
        datasets=StoredDatasets({}).runtime(),
        search_deps=_cell(),
        search_answers=services,
        edit_checks=fake_graph_checks(),
    )

    async def run() -> tuple[Reply, int]:
        asyncio.get_running_loop().set_default_executor(
            SaturationTrackingExecutor(max_workers=4, thread_name_prefix="answer-test")
        )
        reply = await call(app, body)
        await _drained()
        # A finished run's done callbacks, which give back what it held, run on a later turn.
        await asyncio.sleep(0.05)
        held = current_classes().busy(WorkClass.answer)
        release.set()
        async with asyncio.timeout(5):
            while current_classes().busy(WorkClass.answer):
                await asyncio.sleep(0.01)
        return reply, held

    reply, held = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert held == 1
    assert current_classes().busy(WorkClass.answer) == 0


def test_each_definition_row_write_runs_under_the_time_the_deadline_leaves(monkeypatch):
    short_budget(monkeypatch, soft=5.0, hard=10.0)
    definitions = Definitions()
    with _recorded({"main": _PANEL["crs-001"]}):
        reply = asyncio.run(call(_app(_services(definitions, Ledger())), {"question": "q"}))
    assert reply.status == 200
    assert definitions.calls
    assert len(definitions.timeouts) == len(definitions.calls)
    assert all(0 < timeout <= 10_000 for timeout in definitions.timeouts)


@pytest.mark.parametrize("timer_late_s", [0.0, 3.0], ids=["timer-at-the-cut", "thread-first"])
def test_an_answer_waiting_on_an_exhausted_pool_gives_its_permit_back_at_the_cut(
    monkeypatch, timer_late_s
):
    """With the pool's one connection borrowed elsewhere, the quarantine read's borrow waits
    no longer than the hard deadline, well inside the store's 30 s borrow timeout, so the
    answer's worker thread ends and its permit is given back at the cut. The answer is the same
    when the thread's refusal reaches the loop before the answer's own timer. The loop's default
    executor is the platform's, as the app's lifespan installs it."""
    from dfo_apis.stores.database.pool import ConnectionPool
    from dfo_apis.stores.database.store import LiveDatasetStore
    from dfo_data_tools.platform.runtime.executor import SaturationTrackingExecutor
    from tests.apis.stores.database.conftest import RecordingConnection

    short_budget(monkeypatch, soft=0.2, hard=0.5)
    pool = ConnectionPool(connect=RecordingConnection, size=1)
    store = LiveDatasetStore(connections=pool, borrow_timeout=30.0)
    services = _services(store, Ledger())  # type: ignore[arg-type]
    timeout = asyncio.timeout
    monkeypatch.setattr(
        asyncio, "timeout", lambda delay: timeout(None if delay is None else delay + timer_late_s)
    )

    async def run() -> tuple[Reply, float]:
        asyncio.get_running_loop().set_default_executor(
            SaturationTrackingExecutor(max_workers=4, thread_name_prefix="answer-test")
        )
        reply = await call(_app(services), {"question": "q"})
        await _drained()
        started = time.monotonic()
        async with asyncio.timeout(5):
            while current_classes().busy(WorkClass.answer):
                await asyncio.sleep(0.01)
        return reply, time.monotonic() - started

    with pool.borrow(), _recorded({"main": _PANEL["crs-001"]}):
        reply, held_past_reply = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert held_past_reply < 0.5


def deadlines_on_demand(monkeypatch) -> Callable[[], None]:
    """A call that expires every `asyncio.timeout` and `asyncio.wait_for` open when it runs, on the loop that runs
    it. A test reaches a deadline at the step it means to cut, however slow the steps before
    it, and on any loop: uvloop times a set timer on its own clock, whatever `loop.time` says."""
    opened: list[asyncio.Timeout] = []
    real = asyncio.timeout

    def timeout(delay: float | None) -> asyncio.Timeout:
        opened.append(real(delay))
        return opened[-1]

    def expire() -> None:
        now = asyncio.get_running_loop().time()
        for one in opened:
            # A timeout already left takes no new time.
            with suppress(RuntimeError):
                if one.when() is not None:
                    one.reschedule(now)

    monkeypatch.setattr(asyncio, "timeout", timeout)
    # The name `asyncio.wait_for` calls.
    monkeypatch.setattr(asyncio.timeouts, "timeout", timeout)
    return expire


class _HeldRead(threading.Event):
    """A gate that calls `on_wait` when a read reaches it, and notes in `returned` that the
    read stopped waiting."""

    def __init__(self) -> None:
        super().__init__()
        self.on_wait: Callable[[], object] = lambda: None
        self.returned = False

    def wait(self, timeout: float | None = None) -> bool:
        self.on_wait()
        try:
            return super().wait(timeout)
        finally:
            self.returned = True


def test_a_quarantine_read_past_the_hard_deadline_ends_the_answer_there(monkeypatch):
    """The quarantine read runs under the time the hard deadline leaves and is awaited no
    longer than it, so a read held on the store ends the answer at the deadline, with the
    read still held."""
    short_budget(monkeypatch, soft=30, hard=60)
    expire_deadlines = deadlines_on_demand(monkeypatch)
    gate = _HeldRead()
    definitions = Definitions(read_gate=gate)

    async def run() -> tuple[Reply, bool]:
        loop = asyncio.get_running_loop()
        gate.on_wait = lambda: loop.call_soon_threadsafe(expire_deadlines)
        reply = await call(_app(_services(definitions, Ledger())), {"question": "q"})
        held = not gate.returned
        gate.set()
        await _drained()
        return reply, held

    with _recorded({"main": _PANEL["crs-001"]}):
        reply, held = asyncio.run(run())
    assert (reply.status, reply.json()["code"]) == (503, "service_unavailable")
    assert held
    assert len(definitions.read_timeouts) == 1
    assert 0 < definitions.read_timeouts[0] <= 60_000


@pytest.mark.parametrize("sse", [False, True])
def test_a_request_refused_at_capacity_is_charged_nothing(sse):
    """A capacity refusal takes neither the daily count nor the per-minute token, so a caller
    retrying at capacity past its per-minute allowance (20) is never `rate_limited`."""
    ledger = Ledger()
    full = every_seat_taken(current_classes(), WorkClass.stream if sse else WorkClass.answer)
    services = _services(Definitions(), ledger)

    async def run() -> list[Reply]:
        app = _app(services)
        return [await call(app, {"question": "q"}, sse=sse) for _ in range(21)]

    with full, _recorded({"main": _PANEL["crs-001"]}):
        replies = asyncio.run(run())
    assert {(r.status, r.json()["code"]) for r in replies} == {(503, "capacity_exhausted")}
    assert (ledger.daily, ledger.counted, ledger.reserved) == ({}, [], 0)
    assert current_classes().busy(WorkClass.answer) == 0


def test_the_early_interpretation_states_each_part_as_the_result_states_it():
    """The engine's reading may add qualifier phrases to a part's words; the early
    `interpretation` states each part by the text the part answers, as `result` does."""
    from search.engine.events import InterpretationEvent

    answered = _PANEL["crs-001"]
    texts = [part.variable_text or "" for part in answered.parts]

    async def engine(request: ResolveRequest, **kwargs: Any) -> ResolveResponse:
        reading = InterpretationEvent(
            variables=[f"{text} with a qualifier" for text in texts],
            part_texts=texts,
            entities=[],
            dates=[],
            expected_results=len(texts),
        )
        kwargs["on_interpretation"](reading, None)
        return answered

    async def run() -> Reply:
        reply = await call(_app(_services(Definitions(), Ledger())), {"question": "q"}, sse=True)
        await _drained()
        return reply

    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(run())
    events = dict(reply.events())
    result = events["result"]
    assert [p["question"] for p in events["interpretation"]["parts"]] == [
        p.get("question", result["question"]) for p in result["parts"]
    ]


# ---------------------------------------------------------------- the early offer


def test_an_offer_sends_interpretation_with_its_route_before_the_run_ends(monkeypatch):
    """The real engine offers the question to Studio once its reading says analysis helps. With the run's
    response, its observations and frames, withheld, the stream has already sent
    `interpretation` with the route; the finished stream sends it once."""
    from search.engine import core
    from search.engine.events import ResponseEvent
    from tests.apis.search.support._reading import ReadingLLM, target

    reading = target(measures=["fertility rate"], entities=["Kenya"], analysis="helpful")
    real = core.resolve_events
    held = asyncio.Event()

    async def withheld(*args: Any, **kwargs: Any):
        async for event in real(*args, **kwargs):
            if isinstance(event, ResponseEvent):
                await held.wait()
            yield event

    monkeypatch.setattr(core, "resolve_events", withheld)
    body = {"question": "fertility rate in Kenya", "route": True}

    async def run() -> tuple[Reply, Reply]:
        app = _app(_services(Definitions(), Ledger()), _cell(llm=ReadingLLM(reading)))
        early = await asyncio.wait_for(
            call(app, body, sse=True, leave_after="interpretation"), timeout=30
        )
        assert any(not task.done() for task in route._RUNS)
        held.set()
        await _drained()
        whole = await call(app, body, sse=True)
        await _drained()
        return early, whole

    with _pinned_date():
        early, whole = asyncio.run(run())

    kinds = [kind for kind, _ in early.events()]
    assert kinds == ["accepted", "interpretation"]
    interpretation = early.events()[1][1]
    assert interpretation["route"] == {"mode": "offer"}
    assert interpretation["parts"]
    _assert_contract(early)
    events = whole.events()
    assert [kind for kind, _ in events].count("interpretation") == 1
    assert events[-1][0] == "result"
    assert events[-1][1]["route"] == interpretation["route"]


def test_an_ordinary_question_sends_the_engines_interpretation_before_the_run_ends(monkeypatch):
    """With no Studio offer, the stream still sends `interpretation` from the engine's reading
    while the run's response is withheld, with no route, and sends it once."""
    from search.engine import core
    from search.engine.events import ResponseEvent

    real = core.resolve_events
    held = asyncio.Event()

    async def withheld(*args: Any, **kwargs: Any):
        async for event in real(*args, **kwargs):
            if isinstance(event, ResponseEvent):
                await held.wait()
            yield event

    monkeypatch.setattr(core, "resolve_events", withheld)
    body = {"question": RECORDED_QUESTIONS["agricultural-land-kenya"]}

    async def run() -> tuple[Reply, Reply]:
        app = _app(_services(Definitions(), Ledger()), _cell(llm=_SpendingBank()))
        early = await asyncio.wait_for(
            call(app, body, sse=True, leave_after="interpretation"), timeout=30
        )
        assert any(not task.done() for task in route._RUNS)
        held.set()
        await _drained()
        whole = await call(app, body, sse=True)
        await _drained()
        return early, whole

    with _pinned_date():
        early, whole = asyncio.run(run())

    assert [kind for kind, _ in early.events()] == ["accepted", "interpretation"]
    interpretation = early.events()[1][1]
    assert "route" not in interpretation
    _assert_contract(early)
    events = whole.events()
    assert [kind for kind, _ in events].count("interpretation") == 1
    result = events[-1][1]
    assert [p["question"] for p in interpretation["parts"]] == [
        p.get("question", result["question"]) for p in result["parts"]
    ]


@pytest.mark.parametrize(
    ("method", "path", "allow"),
    [
        ("GET", route.PATH, "POST"),
        ("POST", f"/v2/datasets/spec_{'0' * 32}/options", "GET, HEAD"),
    ],
)
def test_a_method_route_4_or_7_does_not_offer_answers_405_with_its_allow(method, path, allow):
    """Routes 4 and 7 sit in routers the search group's router includes, and the 405 lists
    their methods all the same."""
    from fastapi.testclient import TestClient

    response = TestClient(_app(_services(Definitions(), Ledger()))).request(method, path)
    assert response.status_code == 405
    assert response.json()["code"] == "method_not_allowed"
    assert response.headers["allow"] == allow


def test_the_resolve_line_counts_every_engine_run_of_one_answer_as_one_search(caplog):
    """An ambiguous name runs the engine once more per reading. The line has the requests of
    every run, and none of them counts as another search."""
    congo = _offline("ent-congo-ambiguous")
    assert congo is not None
    runs: list[str] = []

    async def engine(
        request: ResolveRequest, *, record: ResolveRecord | None = None, **_: object
    ) -> ResolveResponse:
        with (record or ResolveRecord()).measuring():
            runs.append(request.input.kind)
            request_tally.note_sent()
            read_tally.note_sent()
            await asyncio.sleep(0)
        return congo

    caplog.set_level("INFO", logger="search.engine.core")
    with patch.object(route, "resolve_async", engine):
        reply = asyncio.run(
            call(_app(_services(Definitions(), Ledger())), {"question": "aid to Congo"})
        )
    assert reply.status == 200
    assert runs.count("parsed") >= 2
    [line] = [
        json.loads(r.getMessage().removeprefix("resolve "))
        for r in caplog.records
        if r.getMessage().startswith("resolve {")
    ]
    assert (line["sdmx_requests"], line["graph_requests"]) == (len(runs), len(runs))
    assert line["other_searches"] == 0


def _saved_edit(index, phrase=None, entry=None):
    return {"part": index, "variableText": phrase, "entry": {} if entry is None else entry}


def _restore(app, body, *, headers=None, both=False):
    headers = service_headers(REFRESH) if headers is None else headers
    path = "/internal/search/restore"
    if both:
        return _both(app, body, path=path, headers=headers)
    return asyncio.run(call(app, body, path=path, headers=headers))


def _dropped(holder):
    """The part index of each `saved_edit_stale` warning on an answer or a part."""
    return [
        warning["params"]["part_index"]
        for warning in holder.get("warnings", [])
        if warning["code"] == "saved_edit_stale"
    ]


def test_restore_checks_the_grant_and_the_link_before_the_one_run():
    app = _app(_services(Definitions(), Ledger()))
    recorded = next(
        r for r in _PANEL.values() if len(r.parts) == 1 and isinstance(r.parts[0], DefinitePart)
    )
    edit = _saved_edit(0)
    body = {"query": "q", "edits": [edit]}
    calls = []

    async def engine(request, *, identity_version, **_):
        calls.append((request.input, identity_version))
        return recorded

    with patch.object(route, "resolve_async", engine):
        denied = _restore(app, body, headers={})
        assert (denied.status, denied.json()["code"]) == (401, "unauthenticated")
        for proof in (PUBLISH, PIN):
            refused = _restore(app, body, headers=service_headers(proof))
            assert (refused.status, refused.json()["code"]) == (403, "forbidden")
        public = asyncio.run(call(app, body, headers=service_headers(REFRESH)))
        assert (public.status, public.json()["code"]) == (400, "request_invalid")
        malformed = [
            {**body, "query": ""},
            {**body, "query": "q" * 2001},
            {**body, "question": "q"},
            {"query": "q"},
            *(
                {**body, "edits": edits}
                for edits in (
                    [],
                    [edit, edit],
                    [_saved_edit(index) for index in range(33)],
                    [_saved_edit(-1)],
                    [_saved_edit(32)],
                    [_saved_edit("0")],
                    [{**edit, "variableText": 1}],
                    [{**edit, "entry": "parsed"}],
                    [{**edit, "other": 1}],
                    [{"part": 0, "entry": {}}],
                )
            ),
        ]
        for posted in malformed:
            invalid = _restore(app, posted)
            assert (invalid.status, invalid.json()["code"]) == (400, "request_invalid"), posted
        assert not calls
        opened = _restore(app, body)
    assert opened.status == 200, opened.body
    [(read, identity_version)] = calls
    assert (read.kind, read.query, identity_version) == ("raw_text", "q", 2)


@pytest.mark.parametrize(
    "entry", [{}, {"entry_kind": "parsed"}, {"entry_kind": "identity", "identity": {"shape": 1}}]
)
def test_restore_reads_no_entry(entry):
    recorded = _PANEL["weo-008"]

    async def engine(request, **_):
        return recorded

    with patch.object(route, "resolve_async", engine):
        reply = _restore(
            _app(_services(Definitions(), Ledger())),
            {"query": "q", "edits": [_saved_edit(0, None, entry)]},
        )
    assert reply.status == 200, reply.body
    assert _dropped(reply.json()["parts"][0]) == [0]


@pytest.mark.parametrize(
    ("part", "words", "warned"),
    [
        (0, "first", 0),
        (0, "second", 1),
        (9, "second", 1),
        (3, "same", 3),
        (0, "same", 2),
        (1, "", 1),
        (1, None, 1),
        (9, "", None),
        (0, "gone", None),
    ],
)
def test_a_dropped_edit_warns_on_the_part_that_asks_its_words(part, words, warned):
    parts = [{"question": words} for words in ("first", "second", "same", "same")]
    answer = {"parts": parts}
    warn_dropped_edits(answer, [Edit.model_validate(_saved_edit(part, words))])

    assert [at for at, held in enumerate(parts) if _dropped(held)] == [
        at for at in (warned,) if at is not None
    ]
    assert _dropped(answer if warned is None else parts[warned]) == [
        part if warned is None else warned
    ]


def test_restore_answers_the_question_as_the_public_route_does():
    query = RECORDED_QUESTIONS["agricultural-land-kenya"]
    ledger = Ledger()
    with _pinned_date():
        app = _app(_services(Definitions(), ledger), _cell(llm=_SpendingBank()))
        asked, _ = _both(app, {"question": query})
        assert asked.status == 200
        buffered, streamed = _restore(app, {"query": query, "edits": [_saved_edit(0)]}, both=True)
    assert buffered.status == 200, buffered.body
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    answer = buffered.json()
    [warning] = [w for w in answer["parts"][0]["warnings"] if w["code"] == "saved_edit_stale"]
    assert warning == {
        "code": "saved_edit_stale",
        "severity": "warn",
        "detail": "The saved change to part 1 was dropped. The part answers the question as written.",
        "params": {"part_index": 0},
    }
    answer["parts"][0]["warnings"].remove(warning)
    if not answer["parts"][0]["warnings"] and "warnings" not in asked.json()["parts"][0]:
        del answer["parts"][0]["warnings"]
    assert answer == asked.json()
    assert ledger.reserved_parts == [1, 1, 1, 1]


def test_restore_sends_the_engines_reading_as_the_interpretation():
    """The texts differ from the answer's, so the event is the reading sent during the run."""
    from search.engine.events import InterpretationEvent

    recorded = _PANEL["weo-008"]
    texts = ["the first", "the second"]
    reading = InterpretationEvent(
        variables=texts, part_texts=texts, entities=[], dates=[], expected_results=2
    )

    async def engine(request, *, on_interpretation=None, **_):
        if on_interpretation is not None:
            on_interpretation(reading, None)
            await asyncio.sleep(0)
        return recorded

    with patch.object(route, "resolve_async", engine):
        _, streamed = _restore(
            _app(_services(Definitions(), Ledger())),
            {"query": "q", "edits": [_saved_edit(0)]},
            both=True,
        )
    kinds = [kind for kind, _ in streamed.events()]
    assert kinds[:2] == ["accepted", "interpretation"]
    assert dict(streamed.events())["interpretation"]["parts"] == [
        {"index": 0, "question": "the first"},
        {"index": 1, "question": "the second"},
    ]


def test_restore_warns_once_for_each_dropped_edit():
    recorded = _PANEL["weo-008"]
    app = _app(_services(Definitions(), Ledger()))
    calls = []

    async def engine(request, **_):
        calls.append(request.input)
        return recorded

    posted = {"query": "q", "edits": [_saved_edit(i) for i in (0, 1, 2)]}
    with patch.object(route, "resolve_async", engine):
        buffered, streamed = _restore(app, posted, both=True)
    assert buffered.status == 200, buffered.body
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    answer = buffered.json()
    assert len(calls) == 2, "one run for each transport"
    assert _dropped(answer) == [2]
    assert answer["warnings"][-1]["detail"] == (
        "The saved change to part 3 was dropped. The answer reads the question as written."
    )
    assert [_dropped(part) for part in answer["parts"]] == [[0], [1]]

    ids = set(SPEC_ID.findall(json.dumps(answer["parts"][1])))
    assert ids
    held = _app(_services(Definitions(quarantined=sorted(ids)), Ledger()))
    with patch.object(route, "resolve_async", engine):
        buffered, streamed = _restore(held, {"query": "q", "edits": [_saved_edit(1)]}, both=True)
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    hidden = buffered.json()["parts"][1]
    assert hidden["refusal"]["code"] == "identity_quarantined"
    assert not any(key in buffered.body.decode() for key in ids)
    assert _dropped(hidden) == [1]
