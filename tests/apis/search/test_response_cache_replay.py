"""An identical request is served its first answer from the response cache.

Every corpus case that reaches the cache runs twice through `offline_events` with the options
the website posts (option coverage and observations). The second run must come from the cache
and send the first run's response, differing only in the fields that describe the request.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any, NoReturn

import httpx
import pytest

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import ResolveRequest
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import EngineInputError, GraphInfraError
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine import response_cache_flow
from search.engine.events import DoneEvent, Event, ResponseEvent
from search.engine.region import option_coverage, pipeline
from search.engine.region.observations import dispatch
from search.engine.region.result import RegionResult
from search.engine.response_cache_keys import is_storable
from search.eval.cases import Case, load_cases
from search.eval.runner import build_request
from tests.apis.search.retrieval.materialise.test_option_coverage import fertility_kenya_materialise
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    build_materialise_double,
    graph_with_conversion_tables,
    member_walk_reader,
    offline_events,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import PINNED_DATE, FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_one_kenya_materialise",
)

_CASES = [c for c in load_cases() if c.door in ("raw_text", "parsed")]
_CORPUS_GRAPH = graph_with_conversion_tables()
"""The suite's fake graph with the conversion-table provenances, so a constant-price case
completes to their base year."""

# What a hit may change, as paths inside an event's payload: the request's own echo wording,
# trace id, timing and token usage.
_FRESH = (
    "response.query_echo.extract_skipped",
    "response.diagnostics.trace_id",
    "response.diagnostics.timing_ms",
    "response.diagnostics.llm_usage",
)


def from_response(events: list[Event]) -> list[dict]:
    """The events from `response` on, dumped as JSON."""
    start = next(i for i, e in enumerate(events) if isinstance(e, ResponseEvent))
    return [json.loads(e.model_dump_json(exclude_none=True)) for e in events[start:]]


def replays(first: list[dict], second: list[dict]) -> bool:
    """Whether `second` sends `first`'s events, apart from the fields a hit refreshes."""
    return not {p for p in _differences(first, second) if not p.startswith(_FRESH)}


def _differences(a: object, b: object, path: str = "") -> set[str]:
    """Paths where two JSON values differ, with list positions elided."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {
            d for k in a.keys() | b.keys() for d in _differences(a.get(k), b.get(k), f"{path}.{k}")
        }
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return {d for x, y in zip(a, b, strict=True) for d in _differences(x, y, path)}
    return set() if a == b else {path.lstrip(".")}


def _website_request(case: Case) -> ResolveRequest:
    body = build_request(case)
    body["response_options"] = {
        "include_option_coverage": True,
        "include_observations": True,
    }
    return ResolveRequest.model_validate(body)


@pytest.mark.parametrize("case", _CASES, ids=[c.id for c in _CASES])
def test_a_second_identical_request_is_served_the_first_answer(case: Case) -> None:
    request = _website_request(case)
    cache = ResponseCache()
    _, materialise_sdmx, _ = build_materialise_double({})
    materialise_graph = member_walk_reader(FakeGraph())

    def run() -> list[Event]:
        return offline_events(
            request,
            graph=_CORPUS_GRAPH,
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
            response_cache=cache,
        )

    try:
        first = run()
    except EngineInputError:
        pytest.skip("a refusal is an answer, never stored")
    stored = cache.stats().entries > 0
    second = run()

    assert isinstance(first[-1], DoneEvent)
    if stored:
        assert cache.stats().hits == 1
        assert replays(from_response(first), from_response(second))
    else:
        # A response the cache refuses is computed again.
        assert cache.stats().hits == 0


def test_requests_key_under_the_pinned_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Engine tests key every request under `PINNED_DATE`, so the identical requests above
    share an entry when a run crosses midnight UTC between them."""
    days: list[str] = []
    scope_document = response_cache_flow.scope_document

    def spy(**kwargs: Any) -> dict:
        days.append(kwargs["today"])
        return scope_document(**kwargs)

    monkeypatch.setattr(response_cache_flow, "scope_document", spy)
    case = next(c for c in _CASES if c.id == "whole-total-oda-france-all-recipients-1983")
    offline_events(_website_request(case), response_cache=ResponseCache())
    assert days == [PINNED_DATE.isoformat()]


# ---------------------------------------------------------------------------
# One request whose answer carries counted options and an observation preview.
# ---------------------------------------------------------------------------

_QUERY = "fertility rate in Kenya"
# The options the website submits with, and those its suggestion reads with.
_SUBMIT_OPTIONS = {"include_option_coverage": True, "include_observations": True}
_SUGGEST_OPTIONS = {"include_option_coverage": False, "include_observations": True}


def _kenya_request(options: dict[str, bool], query: str = _QUERY) -> ResolveRequest:
    return ResolveRequest.model_validate(
        {
            "schema_version": 1,
            "input": {"kind": "raw_text", "query": query},
            "response_options": options,
        }
    )


_FERTILITY_SV = "FertilityRate_Person_Female"
_FERTILITY_ARCS: dict[str, dict[str, tuple[str, ...]]] = {
    _FERTILITY_SV: {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("Person",),
        "measuredProperty": ("fertilityRate",),
        "statType": ("measuredValue",),
        "measurementQualifier": (),
        "measurementDenominator": (),
        "constraintProperties": ("gender",),
        "gender": ("Female",),
        "observationProperties": (),
    },
}
_FERTILITY_SUBJECTS = {
    ("fertilityRate", "measuredProperty"): SubjectPage(dcids=(_FERTILITY_SV,), truncated=False)
}


def fertility_kenya_materialise_with_population():
    """`fertility_kenya_materialise` with the arcs and subjects its members are confirmed from,
    without which the answer states its membership unverified and no cache stores it."""
    obs_graph, materialise_sdmx = fertility_kenya_materialise()
    combined = FakeGraphReader(
        facets=obs_graph._facets,
        arcs=_FERTILITY_ARCS,
        subjects=_FERTILITY_SUBJECTS,
    )
    return combined, materialise_sdmx


_KENYA_MATERIALISE: dict[str, Any] = {}
"""The current test's one Kenya materialise reader and SDMX client (`_one_kenya_materialise`)."""


@pytest.fixture
def _one_kenya_materialise() -> Iterator[None]:
    """One materialise reader and SDMX client for every Kenya run of a test, as a surface holds
    one."""
    _KENYA_MATERIALISE["pair"] = fertility_kenya_materialise_with_population()
    yield
    _KENYA_MATERIALISE.clear()


def _kenya_events(
    cache: ResponseCache,
    options: dict[str, bool],
    *,
    query: str = _QUERY,
    graph: FakeGraph | None = None,
    close_after: str | None = None,
) -> list[Event]:
    materialise_graph, materialise_sdmx = _KENYA_MATERIALISE["pair"]
    return offline_events(
        _kenya_request(options, query),
        graph=graph,
        sdmx=FakeSdmxClient(),
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=RateTableCache(),
        response_cache=cache,
        close_after=close_after,
    )


def test_a_run_abandoned_before_its_response_stores_nothing_and_releases_its_lease() -> None:
    """A client that disconnects before the response leaves no entry, and the next identical
    request leads its own run rather than waiting on the abandoned one."""
    cache = ResponseCache()
    closed = _kenya_events(cache, _SUBMIT_OPTIONS, close_after="interpretation")
    assert closed[-1].kind == "interpretation"
    assert cache.stats().entries == 0

    complete = _kenya_events(cache, _SUBMIT_OPTIONS)
    assert isinstance(complete[-1], DoneEvent)
    stats = cache.stats()
    assert (stats.hits, stats.follower_waits) == (0, 0)
    assert stats.entries > 0


def test_a_suggestion_serves_the_submit_only_under_the_submit_options() -> None:
    # A suggestion with coverage off stores an entry that cannot serve the submit.
    partial = ResponseCache()
    _kenya_events(partial, _SUGGEST_OPTIONS)
    assert partial.stats().entries > 0
    _kenya_events(partial, _SUBMIT_OPTIONS)
    assert partial.stats().hits == 0

    # One with the submit's options serves it, and a submit whose query differs only in
    # whitespace.
    proposed = ResponseCache()
    _kenya_events(proposed, _SUBMIT_OPTIONS)
    _kenya_events(proposed, _SUBMIT_OPTIONS)
    _kenya_events(proposed, _SUBMIT_OPTIONS, query=f"  {_QUERY}\t")
    assert proposed.stats().hits == 2


# ---------------------------------------------------------------------------
# What the cache refuses to store.
# ---------------------------------------------------------------------------


@pytest.fixture
def kenya_response() -> ResolveResponse:
    events = _kenya_events(ResponseCache(), _SUBMIT_OPTIONS)
    (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
    return response


def _with_warning(response: ResolveResponse, warning: Warning) -> ResolveResponse:
    diagnostics = response.diagnostics.model_copy(
        update={"warnings": [*response.diagnostics.warnings, warning]}
    )
    return response.model_copy(update={"diagnostics": diagnostics})


@pytest.mark.parametrize(
    ("warning", "timed_out", "degraded_leg", "storable"),
    [
        (None, False, False, True),
        (None, True, False, False),
        (None, False, True, False),
        ("option_coverage_probe_failed", False, False, False),
        ("option_coverage_timed_out", False, False, False),
        ("observations_probe_failed", False, False, False),
        ("observations_timed_out", False, False, False),
    ],
)
def test_a_response_is_stored_only_when_complete(
    kenya_response: ResolveResponse,
    warning: str | None,
    timed_out: bool,
    degraded_leg: bool,
    storable: bool,
) -> None:
    response = kenya_response
    if warning is not None:
        response = _with_warning(response, Warning(code=warning, severity="warn", message="m"))
    assert (
        is_storable(
            response,
            timed_out=timed_out,
            degraded_leg=degraded_leg,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is storable
    )


_ESH_REFUSED = {"places": ["country/ESH"], "variables": [], "variable_labels": []}


@pytest.mark.parametrize(
    ("params", "refused_at_build", "storable"),
    [
        (None, frozenset({"country/ESH"}), False),
        (_ESH_REFUSED, frozenset({"country/ESH"}), True),
        (_ESH_REFUSED, frozenset(), False),
        (
            {"places": [], "variables": ["undata/sv"], "variable_labels": [""]},
            frozenset({"country/ESH"}),
            False,
        ),
    ],
    ids=["failed-un-leg", "refused-by-the-build", "refused-while-serving", "failed-un-read"],
)
def test_a_un_warning_blocks_storage_only_for_a_failed_read(
    kenya_response: ResolveResponse,
    params: dict | None,
    refused_at_build: frozenset[str],
    storable: bool,
) -> None:
    """`un_system_unavailable` naming only places the origin catalogue build found refused
    is a fact of that build, so the answer is stored. One naming a place refused only while
    serving, failed reads in its `variables`, or a failed UN leg's warning, which has no
    `params`, is not."""
    warning = Warning(code="un_system_unavailable", severity="warn", message="m", params=params)
    assert (
        is_storable(
            _with_warning(kenya_response, warning),
            timed_out=False,
            degraded_leg=False,
            refused_at_build=refused_at_build,
            skills_index_incomplete=False,
        )
        is storable
    )


# Each fault loses or cuts one read of the Kenya answer. It patches the pipeline in `mp` and
# appends to `fired` when it acts.
type _Fault = Callable[[pytest.MonkeyPatch, list[str]], None]


def _raising(exc: BaseException, fired: list[str]) -> Callable[..., NoReturn]:
    def raise_(*_args: object, **_kwargs: object) -> NoReturn:
        fired.append(type(exc).__name__)
        raise exc

    return raise_


def _slot_options_graph_failure(mp: pytest.MonkeyPatch, fired: list[str]) -> None:
    mp.setattr(option_coverage, "standard_option_coverage", _raising(GraphInfraError("x"), fired))


def _observations_graph_failure(mp: pytest.MonkeyPatch, fired: list[str]) -> None:
    materialise_graph, _ = _KENYA_MATERIALISE["pair"]

    def fail(request: httpx.Request) -> httpx.Response:
        fired.append(request.url.path)
        return httpx.Response(400)

    failing = MaterialiseSdmxClient(
        base_url=MATERIALISE_BASE_URL, transport=httpx.MockTransport(fail)
    )
    mp.setitem(_KENYA_MATERIALISE, "pair", (materialise_graph, failing))


@pytest.mark.parametrize("fault", [_slot_options_graph_failure, _observations_graph_failure])
def test_an_answer_that_lost_an_enrichment_read_is_not_stored(
    monkeypatch: pytest.MonkeyPatch, fault: _Fault
) -> None:
    """A lost option count or preview leaves no entry, and the next request computes afresh."""
    cache = ResponseCache()
    fired: list[str] = []
    with monkeypatch.context() as mp:
        fault(mp, fired)
        faulted = _kenya_events(cache, _SUBMIT_OPTIONS)
    assert fired, "the fault never acted on the answer"
    assert isinstance(faulted[-1], DoneEvent)
    assert cache.stats().entries == 0

    _kenya_events(cache, _SUBMIT_OPTIONS)
    stats = cache.stats()
    assert (stats.hits, stats.entries > 0) == (0, True)


def _cut_read(read: str, fired: list[str]) -> None:
    """A read its own fail-open budget cuts, noted in `fired`."""
    with fail_open_reads(read, budget_s=0.0):
        fired.append(read)
        raise TimeoutError(f"{read} ran past its budget")


def _answer_read_cut(mp: pytest.MonkeyPatch, fired: list[str]) -> None:
    """The withheld re-read, inside the region's resolution, is cut."""

    async def cut(result: RegionResult, graph: object, *, deadline: float | None):
        _cut_read("withheld re-read", fired)
        return result

    mp.setattr(pipeline, "with_withheld_warning", cut)


def _preview_read_cut(mp: pytest.MonkeyPatch, fired: list[str]) -> None:
    """A read inside the preview is cut, and the preview built as it is without the cut."""
    build = dispatch._build_observations

    def cut_then_build(*args: Any, **kwargs: Any) -> Any:
        _cut_read("preview read", fired)
        return build(*args, **kwargs)

    mp.setattr(dispatch, "_build_observations", cut_then_build)


@pytest.mark.parametrize("fault", [_answer_read_cut, _preview_read_cut], ids=["answer", "preview"])
def test_an_answer_whose_read_its_budget_cut_is_the_same_and_not_stored(
    monkeypatch: pytest.MonkeyPatch, fault: _Fault
) -> None:
    """A read cut by its own fail-open budget changes nothing the run sends, its warnings and
    health flags included, and nothing is stored, so the next request computes afresh."""
    clean = from_response(_kenya_events(ResponseCache(), _SUBMIT_OPTIONS))
    cache = ResponseCache()
    fired: list[str] = []
    with monkeypatch.context() as mp:
        fault(mp, fired)
        cut = from_response(_kenya_events(cache, _SUBMIT_OPTIONS))

    assert fired
    # Two fresh runs differ in their parts' timing too, which a hit keeps.
    changed = _differences(clean, cut)
    assert not {p for p in changed if not p.startswith((*_FRESH, "response.parts.timing_ms"))}
    assert cache.stats().entries == 0


class _FailingRelatedSubjects(FakeGraph):
    """The related-measures read's reverse read of the group fails (a degraded leg)."""

    def node_subjects_many(self, *args, **kwargs):
        raise GraphInfraError("the reverse read failed")


@pytest.mark.parametrize(
    ("graph_type", "stored"), [(FakeGraph, True), (_FailingRelatedSubjects, False)]
)
def test_an_answer_that_swallowed_a_read_is_not_stored(graph_type, stored: bool) -> None:
    """The lost read shows on no warning, so the run's own health note decides."""
    cache = ResponseCache()
    for _ in range(2):
        _kenya_events(cache, _SUBMIT_OPTIONS, graph=graph_type())
    assert (cache.stats().entries > 0, cache.stats().hits) == (stored, int(stored))
