"""Reading a refused part by meaning (`region.pipeline._read_by_meaning`): when a part is looked
up in the measure list, which answers on a match stand, and what the reply says of them."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Collection, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal, cast

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.source_code import SeriesCodeMembers
from dfo_apis.search.binding.stated_words_read import StatedWord, StatedWordsOutput
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ResolveRequest,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    ELECTED_SHAPE_NO_DATA,
    FAMILY_TOTAL_ABSENT,
    OBSERVATIONS_NO_POINTS,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.observations import omitted_observations
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.matches.exclusion_admission import LeftOut
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.measure_list.match import MeasureMatch
from dfo_apis.search.retrieval.units.departures import measure_not_applied
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.indexes.binding.catalogue import (
    UnUnserved,
    current_catalogue,
    note_un_unserved,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, UN_SYSTEM
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.closest_match import substituted_measure_fact
from search.engine.conjoin import assemble_region
from search.engine.core import resolve_async
from search.engine.enrichment import late_departures, part_sources
from search.engine.events import ObservationsEvent
from search.engine.region import phase_election, pipeline
from search.engine.region.pipeline import resolve_variable
from search.engine.region.read_by_meaning import differs_in_negation, merged_readings, unfit_answer
from search.engine.region.result import RegionResult
from search.engine.region.state import (
    EngineOptions,
    PartExclusions,
    ResolveState,
    exclusion_requirements,
)
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.test_ids_index_sourcing import crs_arcs
from tests.apis.search.test_pool_election import (
    _GDP,
    _POPULATION,
    _UN,
    FACET,
    KEN,
    NODES,
    OURS,
    ElectLLM,
    _RejectWordsLLM,
    _with_name,
    elected_stat_vars,
    leg,
    sv_node,
)
from tests.apis.search.test_source_choice import _ScopedFakeGraph
from tests.apis.search.test_un_tables_serving import FEMALE, MALE, SERIES, SEX, _member_node
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
    un_mirror,
    un_variable,
)
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)

_ASKED = "grown-ups able to read"


def _match(
    name: str,
    dcids: tuple[str, ...],
    pool: Literal["ours", "un_system"],
    score: float = 0.9,
    qualifiers: tuple[str, ...] = (),
) -> MeasureMatch:
    return MeasureMatch(name=name, qualifiers=qualifiers, dcids=dcids, pool=pool, score=score)


_LITERACY = _match(name="Literacy rate", dcids=(OURS,), pool="ours", score=0.9)
_PEOPLE = _match(name="Total population", dcids=(_POPULATION,), pool="ours", score=0.8)
_UN_LITERACY = _match(name="Youth literacy", dcids=(_UN,), pool="un_system", score=0.8)


class _Lookup:
    """Returns `matches` for every phrase, and records each call and the thread it ran on."""

    def __init__(self, *matches: MeasureMatch, raises: Exception | None = None) -> None:
        self.matches = matches
        self.raises = raises
        self.calls: list[tuple[str, tuple[str, ...]]] = []
        self.threads: list[threading.Thread] = []

    def __call__(self, phrase: str, *, places: Collection[str]) -> tuple[MeasureMatch, ...]:
        self.calls.append((phrase, tuple(places)))
        self.threads.append(threading.current_thread())
        if self.raises is not None:
            raise self.raises
        return self.matches


def _graph(
    *,
    data: Sequence[str] = (OURS, _POPULATION, _UN),
    recalled: Sequence[tuple[str, float]] = (),
    query: str = _ASKED,
    facet: dict = FACET,
    cls: type[FakeGraph] = FakeGraph,
    un_fails: bool = False,
) -> FakeGraph:
    """Neither resolver finds `query` unless `recalled` names its candidates, and with
    `un_fails` the UN one gives no answer; the variables in `data` have observations at
    Kenya."""
    return cls(
        nodes=NODES,
        obs={f"{dcid}|{KEN}": [facet] for dcid in data},
        detect={query: leg(*recalled)},
        un_detect={query: None if un_fails else leg()},
        resolve={"Kenya": KEN},
    )


async def _resolving(
    lookup: _Lookup | None,
    *,
    graph: FakeGraph | None = None,
    query: str = _ASKED,
    entities: tuple[str, ...] = ("Kenya",),
    llm: ElectLLM | None = None,
    source_scope: SourceScope | None = None,
    deadline: float | None = None,
    coverage: CoverageSnapshot | None = None,
    date_request: DateRequest | None = None,
    **kwargs,
) -> RegionResult:
    graph = graph or _graph()
    return await resolve_variable(
        query,
        entities=list(entities),
        date_request=date_request,
        detect_query=query,
        role_query=query,
        pac=True,
        graph=graph,
        resolver=make_resolver(graph),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        llm=llm or ElectLLM(),
        base_timing={},
        source_scope=source_scope,
        coverage=coverage or empty_coverage_snapshot(),
        options=EngineOptions(deadline=deadline, measure_lookup=lookup),
        **kwargs,
    )


def _resolve(lookup: _Lookup | None, **kwargs) -> RegionResult:
    return asyncio.run(_resolving(lookup, **kwargs))


def _refusal(result: RegionResult) -> tuple:
    return (result.status, result.no_data_reason, result.read_by_meaning)


_UNREAD = ("no_data", "variable_not_resolved", None)


def _stated(result: RegionResult) -> tuple:
    fact = result.read_by_meaning
    assert fact is not None
    return (fact.code, fact.asked, fact.shown, fact.readings)


# -- one match --


@pytest.mark.parametrize(
    ("match", "elected"),
    [pytest.param(_LITERACY, OURS, id="ours"), pytest.param(_UN_LITERACY, _UN, id="un")],
)
def test_a_part_no_pass_resolves_answers_on_the_measure_its_words_mean(
    match: MeasureMatch, elected: str
) -> None:
    """The answer is resolved in the match's pool, and states the request's words and the
    measure read for them. The lookup gets the measure words without the place, and runs off
    the event loop."""
    lookup = _Lookup(match)
    query = f"{_ASKED} in Kenya"

    llm = ElectLLM()

    result = _resolve(lookup, graph=_graph(query=query), query=query, llm=llm)

    assert (result.status, elected_stat_vars(result)) == ("definite", [elected])
    assert _stated(result) == ("closest_match", query, match.name, False)
    assert result.variable_text == query
    assert lookup.calls == [(f"{_ASKED} in", (KEN,))]
    assert lookup.threads != [threading.main_thread()]
    (prompt,) = llm.prompts
    assert ("origin: UN System Data Commons" in prompt) == (match.pool == "un_system")


def test_a_match_without_data_leaves_the_first_refusal() -> None:
    result = _resolve(_Lookup(_LITERACY), graph=_graph(data=()))

    assert _refusal(result) == _UNREAD


def test_a_match_its_binder_doubts_leaves_the_first_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bind = GeminiBinder.bind

    async def doubting(self, request, *, llm):
        result, usage = await bind(self, request, llm=llm)
        return replace(result, none_first=True), usage

    monkeypatch.setattr(GeminiBinder, "bind", doubting)

    assert _refusal(_resolve(_Lookup(_LITERACY))) == _UNREAD


_POPULATION_DEPARTURES = {
    "qualifier-of-the-name": (measure_not_applied(asked="male", property_dcid=None), None),
    "another-measure": (substituted_measure_fact(variable_text="x", measure_noun="y"), None),
    "readings-in-its-place": (None, ELECTED_SHAPE_NO_DATA),
    "qualifier-of-the-request": (measure_not_applied(asked="rural", property_dcid=None), None),
}


@pytest.mark.parametrize("case", _POPULATION_DEPARTURES)
def test_an_answer_that_is_not_the_named_measure_does_not_stand(case: str) -> None:
    """The reply names the measure read, so an answer that leaves out a qualifier of its name,
    or shows another measure, would be misnamed. One that leaves out a qualifier the name lacks
    states that itself, and stands."""
    fact, code = _POPULATION_DEPARTURES[case]
    male = _match(name="Male population", dcids=(_POPULATION,), pool="ours", score=0.9)
    answer = _resolve(_Lookup(male))
    assert answer.status == "definite"
    departed = replace(
        answer,
        departure_facts={} if fact is None else {("code", "message"): fact},
        warnings=() if code is None else (Warning(code=code, severity="info", message=""),),
    )
    state = cast("ResolveState", SimpleNamespace(bind_decision=None, would_refuse=()))

    fits = unfit_answer(departed, state, male, refused=(), reads=()) is None

    assert fits == (case == "qualifier-of-the-request")


def test_an_answer_with_a_variable_outside_the_match_does_not_stand() -> None:
    answer = _resolve(_Lookup(_LITERACY, _PEOPLE))
    both = replace(_LITERACY, dcids=(OURS, _POPULATION))
    state = cast("ResolveState", SimpleNamespace(bind_decision=None, would_refuse=()))

    assert unfit_answer(answer, state, both, refused=(), reads=()) is None
    assert unfit_answer(answer, state, _LITERACY, refused=(), reads=()) == "other_variables"


def test_a_word_coverage_only_logs_still_leaves_the_refusal(
    bind_catalogue, search_settings
) -> None:
    """In log mode coverage lets an answer through without a word it cannot place."""
    search_settings(qualifier_coverage="log")
    match, graph = _series(bind_catalogue, _BY_SEX, total=True)

    result = _resolve(
        _Lookup(replace(match, qualifiers=("girls",))), graph=graph, llm=_RejectWordsLLM()
    )

    assert _refusal(result) == _UNREAD


# -- parts that are not looked up --


def test_without_a_lookup_a_refusal_stands() -> None:
    assert _refusal(_resolve(None)) == _UNREAD


@pytest.mark.parametrize(
    ("graph", "kwargs", "outcome"),
    [
        pytest.param(
            _graph(recalled=((OURS, 0.9),)), {}, ("definite", None), id="answered-already"
        ),
        pytest.param(
            _graph(recalled=((OURS, 0.9),), data=()),
            {},
            ("no_data", "no_observations"),
            id="another-reason",
        ),
        pytest.param(
            _graph(),
            {"entities": ("Atlantis",)},
            ("no_data", "entity_not_resolved"),
            id="unresolved-place",
        ),
        pytest.param(
            _graph(),
            {"sources_alone": _ASKED},
            ("no_data", "variable_not_resolved"),
            id="sources-alone",
        ),
        pytest.param(
            _graph(query="Kenya"),
            {"query": "Kenya"},
            ("no_data", "variable_not_resolved"),
            id="places-alone",
        ),
    ],
)
def test_a_part_with_no_unread_measure_words_is_not_looked_up(
    graph: FakeGraph, kwargs: dict, outcome: tuple
) -> None:
    lookup = _Lookup(_LITERACY)

    result = _resolve(lookup, graph=graph, **kwargs)

    assert (result.status, result.no_data_reason) == outcome
    assert result.read_by_meaning is None
    assert lookup.calls == []


def test_a_part_naming_a_publisher_code_is_not_looked_up() -> None:
    query = "gdp per capita"
    code = SeriesCodeMembers(code="XX.YY", dcids=(_GDP,), provenance="dc/base/WDI")
    lookup = _Lookup(_LITERACY)

    result = _resolve(lookup, graph=_graph(query=query), query=query, source_code=code)

    assert _refusal(result) == ("no_data", "denominator_not_available", None)
    assert lookup.calls == []


def test_a_denominator_refusal_is_looked_up() -> None:
    query = "gdp per capita"
    lookup = _Lookup()

    result = _resolve(
        lookup, graph=_graph(recalled=((_GDP, 0.9),), data=(_GDP,), query=query), query=query
    )

    assert _refusal(result) == ("no_data", "denominator_not_available", None)
    assert lookup.calls == [(query, (KEN,))]


def test_no_time_left_before_the_deadline_leaves_the_part_unread() -> None:
    lookup = _Lookup(_LITERACY)

    result = _resolve(lookup, deadline=time.monotonic() + pipeline._UN_PASS_RESERVE_S - 0.5)

    assert _refusal(result) == _UNREAD
    assert lookup.calls == []


# -- the part's own sources --


@pytest.mark.parametrize(
    ("allowed", "answered"),
    [
        pytest.param({"dc/base/WDI"}, True, id="source-allowed"),
        pytest.param({"dc/base/Other"}, False, id="source-excluded"),
    ],
)
def test_a_source_the_part_excludes_stays_excluded(
    bind_catalogue, allowed: set[str], answered: bool
) -> None:
    bind_catalogue(
        restrictive_catalogue(
            provenances=[
                provenance_row("dc/base/WDI", BASE),
                provenance_row("dc/base/Other", BASE),
            ],
            base_variables={OURS: (["dc/base/WDI"], [KEN])},
            scan_places=[KEN],
        )
    )
    scope = SourceScope(allowed=frozenset(allowed), named=False)

    graph = _graph(facet={**FACET, "provenanceId": "dc/base/WDI"}, cls=_ScopedFakeGraph)

    result = _resolve(_Lookup(_LITERACY), graph=graph, source_scope=scope)

    assert result.status == ("definite" if answered else "no_data")
    assert (result.read_by_meaning is not None) == answered


def test_a_scope_allowing_no_un_source_reads_no_un_match() -> None:
    scope = SourceScope(allowed=frozenset({"dc/base/WDI"}), named=True)
    llm = ElectLLM()

    result = _resolve(_Lookup(_UN_LITERACY), source_scope=scope, llm=llm)

    assert result.status == "no_data"
    assert llm.prompts == []


@pytest.mark.parametrize("scoped", [True, False])
def test_a_match_keeps_the_rest_of_the_request(
    monkeypatch: pytest.MonkeyPatch, scoped: bool
) -> None:
    """The pass on a match reads the request's places, roles, dates, unit, posted quantity and
    exclusions, under its source scope, and starts no UN leg of its own."""
    recall = pipeline._phase_recall
    passes: list[tuple[ResolveState, object]] = []

    async def recording(state: ResolveState) -> None:
        passes.append((state, current_catalogue().scope))
        await recall(state)

    monkeypatch.setattr(pipeline, "_phase_recall", recording)
    left_out = LeftOut(phrase="excluding loans", things=("loans",), at=(0,), shown="loans")
    (requirements,) = exclusion_requirements(((left_out,),), variables=(_ASKED,))
    scope = SourceScope(allowed=frozenset({"dc/base/WDI"}), named=False)

    _resolve(
        _Lookup(_LITERACY),
        entity_roles={"Kenya": [DoorRole(axis="destination", span="Kenya")]},
        date_request=DateRequest(window=TimeWindow(start_year=2010, end_year=2014), latest=False),
        unit_text="per 1,000 people",
        posted_quantity=ParsedQuantity(form="per_head_base"),
        exclusions=PartExclusions(stretches=(left_out,), requirements=requirements),
        source_scope=scope if scoped else None,
    )

    (first, first_scope), (match, match_scope) = passes
    assert match.measure_members == _LITERACY.dcids
    for kept in (
        "entities",
        "entity_roles",
        "date_request",
        "unit_text",
        "posted_quantity",
        "exclusions",
    ):
        assert getattr(match, kept) == getattr(first, kept), kept
        assert getattr(match, kept), kept
    assert requirements[0] in match.requirements
    assert match_scope == first_scope == (scope.allowed if scoped else None)
    assert (first.un_leg is None, match.un_leg) == (scoped, None)


def test_a_part_naming_a_party_is_not_looked_up() -> None:
    query = "multilateral money for schools"
    lookup = _Lookup(_LITERACY)

    result = _resolve(
        lookup,
        graph=_graph(query=query),
        query=query,
        entity_roles={"Kenya": [DoorRole(axis="destination", span="Kenya")]},
    )

    assert result.status == "no_data"
    assert lookup.calls == []


# -- failures --


def test_a_failed_lookup_leaves_the_refusal_degraded() -> None:
    result = _resolve(_Lookup(raises=RuntimeError("unreadable")))

    assert _refusal(result) == _UNREAD
    assert result.degraded


class _FailingArcs(FakeGraph):
    """Fails each arc read of our literacy rate."""

    error: Exception = GraphInfraError("arcs down", upstream_status=503)

    def node_arcs_batch(self, dcids, *, deadline=None):
        if OURS in dcids:
            raise self.error
        return super().node_arcs_batch(dcids, deadline=deadline)


class _FaultyArcs(_FailingArcs):
    error = KeyError("a defect")


@pytest.mark.parametrize("cls", [_FailingArcs, _FaultyArcs], ids=["upstream", "defect"])
def test_a_failed_pass_leaves_the_refusal_degraded(cls: type[FakeGraph]) -> None:
    result = _resolve(_Lookup(_LITERACY), graph=_graph(cls=cls))

    assert _refusal(result) == _UNREAD
    assert result.degraded


def test_one_failed_match_leaves_the_others_answer() -> None:
    result = _resolve(_Lookup(_LITERACY, _PEOPLE), graph=_graph(cls=_FailingArcs))

    assert (result.status, elected_stat_vars(result)) == ("definite", [_POPULATION])
    assert _stated(result) == ("closest_match", _ASKED, _PEOPLE.name, False)


class _SlowElect(ElectLLM):
    async def generate_structured(self, *, prompt, system, schema):
        await asyncio.sleep(30)
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


@pytest.mark.parametrize("slow", ["lookup", "pass", "step"])
def test_a_pass_out_of_time_leaves_the_refusal_before_the_deadline(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, slow: str
) -> None:
    """The refusal stands uncached, and a match that ran out of time is logged with its size."""
    monkeypatch.setattr(pipeline, "_UN_PASS_RESERVE_S", 0.0)

    class _Held(_Lookup):
        def __call__(self, phrase, *, places):
            if slow == "lookup":
                time.sleep(3)
            return super().__call__(phrase, places=places)

    settle = phase_election.settle_shape

    def held_settle(*args):
        time.sleep(3)
        return settle(*args)

    if slow == "step":
        monkeypatch.setattr(phase_election, "settle_shape", held_settle)
    lookup, llm = _Held(_LITERACY), _SlowElect() if slow == "pass" else ElectLLM()

    async def timed() -> tuple[RegionResult, float, set[asyncio.Task]]:
        started = time.monotonic()
        result = await _resolving(lookup, llm=llm, deadline=started + 1.5)
        left = asyncio.all_tasks() - {cast(asyncio.Task, asyncio.current_task())}
        return result, time.monotonic() - started, left

    with recording_degraded_reads() as reads:
        result, took, left = asyncio.run(timed())

    assert _refusal(result) == _UNREAD
    assert took < 2.5
    assert left == set()
    assert not result.degraded
    assert not reads.storable
    logged = [record.args for record in caplog.records if record.levelno == logging.WARNING]
    assert ((0, _LITERACY.name, len(_LITERACY.dcids)) in logged) == (slow != "lookup")


def test_only_a_match_settles_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """A match can have thousands of variables, so its steps leave the loop to other
    requests. An ordinary answer settles in place."""
    settle, threads = phase_election.settle_shape, []

    def recording(*args):
        threads.append(threading.current_thread() is threading.main_thread())
        return settle(*args)

    monkeypatch.setattr(phase_election, "settle_shape", recording)
    _resolve(_Lookup(_LITERACY))
    _resolve(None, graph=_graph(recalled=((OURS, 0.9),)))

    assert threads == [False, True]


# -- several matches --


def test_several_matches_offer_each_answer_that_stands() -> None:
    """The UN match has no data, so the other two are the readings, in match order."""
    result = _resolve(
        _Lookup(_LITERACY, _UN_LITERACY, _PEOPLE), graph=_graph(data=(OURS, _POPULATION))
    )

    assert (result.status, elected_stat_vars(result)) == ("candidates", [OURS, _POPULATION])
    assert _stated(result) == (
        "closest_match",
        _ASKED,
        "Literacy rate and Total population",
        True,
    )
    assert result.llm_usage == {"input_tokens": 3, "output_tokens": 3, "cached_tokens": 0}


def test_the_reply_names_only_the_measures_a_cap_leaves(search_settings) -> None:
    search_settings(max_candidates=2)

    result = _resolve(_Lookup(_LITERACY, _PEOPLE, _UN_LITERACY))

    assert elected_stat_vars(result) == [OURS, _POPULATION]
    assert result.candidate_budget_truncated
    assert _stated(result)[2] == "Literacy rate and Total population"


@pytest.mark.parametrize(
    ("matches", "left"),
    [
        pytest.param((_LITERACY, _PEOPLE), 3, id="merged"),
        pytest.param((_match(name="People", dcids=(OURS,), pool="ours"),) * 2, 2, id="folded"),
        pytest.param(
            (_LITERACY, _match("Head count", ("Count_Unheld",), "ours")), 2, id="one_dropped"
        ),
        pytest.param((_match("Head count", ("Count_Unheld",), "ours"),), 1, id="none_stands"),
    ],
)
def test_the_streams_of_answers_left_out_are_cancelled(
    monkeypatch: pytest.MonkeyPatch, matches: tuple[MeasureMatch, ...], left: int
) -> None:
    cancelled: list[list[RegionResult]] = []

    async def recording(regions) -> None:
        cancelled.append(list(regions))

    monkeypatch.setattr(pipeline, "cancel_trailing_tasks", recording)

    _resolve(_Lookup(*matches))

    assert len(cancelled[-1]) == left


def test_a_merged_answer_stamps_each_warning_and_shows_no_preview() -> None:
    """A warning one answer raises names its Spec. A candidates part has no observations to
    preview, so it carries neither them nor their warnings."""
    preview = omitted_observations(OBSERVATIONS_NO_POINTS, "no points")
    standing = []
    for match, code in ((_LITERACY, "unit_defaulted"), (_PEOPLE, OBSERVATIONS_NO_POINTS)):
        answer = _resolve(_Lookup(match))
        spec = answer.spec
        resolved = spec.resolved.model_copy(update={"observations": preview})
        standing.append(
            (
                match,
                replace(
                    answer,
                    specs=(spec.model_copy(update={"resolved": resolved}),),
                    warnings=(Warning(code=code, severity="info", message=""),),
                ),
            )
        )

    merged, names = merged_readings(standing, asked=_ASKED, max_candidates=5)

    assert names == (_LITERACY.name, _PEOPLE.name)
    assert [(w.code, w.spec_id) for w in merged.warnings] == [
        ("unit_defaulted", merged.specs[0].spec_id)
    ]
    assert [spec.resolved.observations for spec in merged.specs] == [None, None]


def test_an_answer_that_stands_hands_on_its_lost_reads() -> None:
    """The binder leaves a word of the measure's name unjudged. The match has no qualifier,
    so the answer stands, marked degraded."""
    match = _match(name="Zebra literacy", dcids=(OURS,), pool="ours")

    with recording_degraded_reads() as reads:
        result = _resolve(_Lookup(match))

    assert result.status == "definite"
    assert reads.reads == ["stated words unrated"]


class _RefusesPlaces(FakeGraph):
    """Notes a place the UN front door refuses on each observation read."""

    def observation_facets_batch(self, *args, **kwargs):
        note_un_unserved(UnUnserved(places=("country/XKX",), failures=()))
        return super().observation_facets_batch(*args, **kwargs)


def test_an_answer_keeps_what_the_refusal_and_its_own_reads_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The UN resolver failed on the refused part, which named a measure. The answer on the
    match states both, and hands on the place its read could not serve."""
    named = [frozenset({("nettingBasis", "Net")}), frozenset()]
    monkeypatch.setattr(pipeline, "named_measure_values", lambda *_args: named.pop(0))

    result = _resolve(_Lookup(_LITERACY), graph=_graph(un_fails=True, cls=_RefusesPlaces))

    assert elected_stat_vars(result) == [OURS]
    assert result.named_measure == {("nettingBasis", "Net")}
    unavailable = [w.params for w in result.warnings if w.code == UN_SYSTEM_UNAVAILABLE]
    assert [params and params["places"] for params in unavailable] == [None, ["country/XKX"]]


def test_matches_answering_with_one_spec_give_one_answer() -> None:
    again = _match(name="Adult literacy", dcids=(OURS,), pool="ours", score=0.7)

    result = _resolve(_Lookup(_LITERACY, again))

    assert (result.status, elected_stat_vars(result)) == ("definite", [OURS])
    assert _stated(result)[2] == _LITERACY.name


def test_matches_sharing_a_name_state_it_once_and_stay_in_the_order_given() -> None:
    """The first match scores below the second, and both have one name."""
    first = _match(name="Literacy", dcids=(_POPULATION,), pool="ours", score=0.5)

    result = _resolve(_Lookup(first, replace(_LITERACY, name="Literacy")))

    assert elected_stat_vars(result) == [_POPULATION, OURS]
    assert (result.status, *_stated(result)) == (
        "candidates",
        "closest_match",
        _ASKED,
        "Literacy",
        True,
    )


# -- a match of many variables --


_AGE = "undataAge"
_BY_AGE = {
    f"undata/who/MORT_U5_RATE.AGE--Y{age}": (_AGE, f"undata/AGE-Y{age}") for age in range(1400)
}
_BY_SEX = {FEMALE: (SEX, "undata/SEX-F"), MALE: (SEX, "undata/SEX-M")}
_BY_TWO_SLOTS = {**_BY_SEX, **dict(list(_BY_AGE.items())[:2])}
_TOTAL = "undata/who/MORT_U5_RATE"
_MDR = ("undataTbDrStatus", "undata/TB_DR_STATUS-MDR")


def _series(
    bind_catalogue,
    groups: dict[str, tuple[str, str]],
    *,
    total: bool,
    shared: tuple[str, str] | None = None,
) -> tuple[MeasureMatch, FakeGraph]:
    """The match of a UN series cut into `groups`, with a figure for everybody when `total`,
    and the graph in which each of its variables has observations at Kenya. Every variable is
    also of the cut `shared`."""
    name = "Under-five mortality rate"
    common = [] if shared is None else [shared]
    cuts = {
        **{dcid: [*common, cut] for dcid, cut in groups.items()},
        **({_TOTAL: common} if total else {}),
    }
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    dcid: un_variable(
                        SERIES,
                        name=f"{name} [{', '.join(v for _, v in cut)}]" if cut else name,
                        constraints={prop: (prop, v, v) for prop, v in cut} or None,
                    )
                    for dcid, cut in cuts.items()
                }
            ),
        )
    )
    graph = FakeGraph(
        nodes={
            KEN: {"label": "Kenya", "type": "Country"},
            SERIES: {"label": name},
            "undata/SEX-F": {"label": "Female"},
            _MDR[1]: {"label": "Multidrug-resistant"},
            **{dcid: _member_node(name, dict(cut)) for dcid, cut in cuts.items()},
        },
        obs={f"{dcid}|{KEN}": [FACET] for dcid in cuts},
        detect={_ASKED: leg()},
        un_detect={_ASKED: leg()},
        resolve={"Kenya": KEN},
    )
    return _match(name=name, dcids=tuple(cuts), pool="un_system"), graph


@pytest.mark.parametrize(
    ("groups", "total", "served"),
    [
        pytest.param(_BY_SEX, False, set(_BY_SEX), id="no_total"),
        pytest.param(_BY_AGE, False, set(_BY_AGE), id="no_total_1400_groups"),
        pytest.param(_BY_AGE, True, {_TOTAL}, id="total"),
    ],
)
def test_a_series_answers_by_its_total_or_by_every_group(
    bind_catalogue, groups: dict[str, tuple[str, str]], total: bool, served: set[str]
) -> None:
    """Every group of a series with no total is served, with a warning that it has none and
    one departure."""
    match, graph = _series(bind_catalogue, groups, total=total)

    result = _resolve(_Lookup(match), graph=graph)

    assert (result.status, set(elected_stat_vars(result))) == ("definite", served)
    assert _stated(result) == ("closest_match", _ASKED, match.name, False)
    assert "closest_match" not in {fact.code for fact in result.departure_facts.values()}
    codes = {warning.code for warning in result.warnings}
    assert (FAMILY_TOTAL_ABSENT in codes) == (not total)


class _StatesWordsLLM(ElectLLM):
    """Rates every word stated by the answer."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            words = [StatedWord(index=i, stated=True) for i in range(20)]
            return StatedWordsOutput(words=words), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


_FEMALE_BOUND = SlotBindingDraft(
    axis="how", property_dcid=SEX, kind="value", value_dcids=["undata/SEX-F"]
)


@pytest.mark.parametrize(
    ("llm", "served", "cut"),
    [
        pytest.param(_StatesWordsLLM(bindings=(_FEMALE_BOUND,)), [FEMALE], [], id="bound"),
        pytest.param(_RejectWordsLLM(), None, [], id="not_stated"),
        pytest.param(ElectLLM(), None, ["stated words unrated"], id="unjudged"),
    ],
)
def test_a_group_the_request_names_is_bound_or_refused(
    bind_catalogue, llm: ElectLLM, served: list[str] | None, cut: list[str]
) -> None:
    """The match has the total and both sexes. "girls" answers by the figure for girls when
    the binder binds it. When it does not, or leaves the word unjudged, the refusal stands,
    and no cache stores a refusal whose pass lost a read."""
    match, graph = _series(bind_catalogue, _BY_SEX, total=True)

    with recording_degraded_reads() as reads:
        result = _resolve(_Lookup(replace(match, qualifiers=("girls",))), graph=graph, llm=llm)

    if served is None:
        assert _refusal(result) == _UNREAD
    else:
        assert (result.status, elected_stat_vars(result)) == ("definite", served)
    assert (reads.reads, reads.cut) == ([], cut)


def test_a_series_offered_by_each_breakdown_states_no_total(bind_catalogue) -> None:
    """The series is cut by sex and, apart, by age, so each breakdown is a reading, and each
    states that the series has no total."""
    match, graph = _series(bind_catalogue, _BY_TWO_SLOTS, total=False)

    result = _resolve(_Lookup(match), graph=graph)

    assert (result.status, len(result.specs)) == ("candidates", 2)
    assert _stated(result) == ("closest_match", _ASKED, match.name, False)
    absent = [w.spec_id for w in result.warnings if w.code == FAMILY_TOTAL_ABSENT]
    assert absent == [spec.spec_id for spec in result.specs]


@pytest.mark.parametrize(
    ("groups", "asked", "named", "shown"),
    [
        pytest.param({}, "", "", " (multidrug-resistant)", id="one_variable"),
        pytest.param(_BY_SEX, "", "", " (multidrug-resistant)", id="every_group"),
        pytest.param(_BY_SEX, "", ", multidrug-resistant", "", id="named"),
        pytest.param(_BY_SEX, " multidrug-resistant", "", "", id="asked"),
    ],
)
def test_a_cut_every_variable_shares_is_stated_once(
    bind_catalogue, groups: dict[str, tuple[str, str]], asked: str, named: str, shown: str
) -> None:
    match, graph = _series(bind_catalogue, groups, total=not groups, shared=_MDR)
    match = replace(match, name=match.name + named)

    result = _resolve(_Lookup(match), graph=graph, query=_ASKED + asked)

    assert result.status == "definite"
    assert _stated(result) == ("closest_match", _ASKED + asked, match.name + shown, False)


def test_each_reading_is_named_with_its_own_cut(bind_catalogue) -> None:
    groups = {FEMALE: _BY_SEX[FEMALE], "undata/who/MORT_U5_RATE.TB_DR_STATUS--MDR": _MDR}
    match, graph = _series(bind_catalogue, groups, total=False)

    result = _resolve(_Lookup(match), graph=graph)

    assert result.status == "candidates"
    shown = f"{match.name} (female) and {match.name} (multidrug-resistant)"
    assert _stated(result) == ("closest_match", _ASKED, shown, True)


def test_variables_the_graph_does_not_know_are_counted_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    match = replace(_LITERACY, dcids=(*_LITERACY.dcids, "gone/1", "gone/2"))

    result = _resolve(_Lookup(match))

    assert elected_stat_vars(result) == [OURS]
    assert (match.name, 2, 3) in [record.args for record in caplog.records]


_CRS = "provenance/OECDCreditorReportingSystem"


@pytest.mark.parametrize(
    ("name", "code", "qualifiers", "finance"),
    [
        pytest.param(
            "vocational training", "CRSPurposeCode11330", ("grants",), {"110", "210"}, id="grants"
        ),
        pytest.param("vocational training", "CRSPurposeCode11330", ("loans",), None, id="loans"),
        pytest.param("health", "CRSPurposeCode120", ("per person",), None, id="per_person"),
        pytest.param(
            "vocational training",
            "CRSPurposeCode11330",
            (),
            {"110", "210", "421", "510", "520"},
            id="unqualified",
        ),
    ],
)
def test_an_aid_measure_applies_the_words_that_narrow_it_or_refuses(
    name: str, code: str, qualifiers: tuple[str, ...], finance: set[str] | None
) -> None:
    """The match holds every variable of the purpose, more than recall's limit (`detect_k`)
    for vocational training. "grants" leaves the types of finance that are grants. "loans"
    and "per person" name what the measure does not serve, so the refusal stands."""
    rows = {row.dcid: row for row in get_index().statvars if row.datasets == (_CRS,)}
    dcids = tuple(
        dcid for dcid, row in rows.items() if row.constraint_properties.get("crsPurpose") == code
    )
    graph = FakeGraph(
        nodes={
            KEN: {"label": "Kenya", "type": "Country"},
            **{
                dcid: {"label": dcid, "type": "StatisticalVariable", "arcs": crs_arcs(rows[dcid])}
                for dcid in dcids
            },
        },
        obs={},
        detect={_ASKED: leg()},
        un_detect={_ASKED: leg()},
        resolve={"Kenya": KEN},
    )
    coverage = build_coverage_index(
        [(dcid, "crs", "country/FRA", KEN, [2020, 2021]) for dcid in dcids],
        role_names=dict.fromkeys(
            dcids, RoleNames(donor="financingProvider", recipient="financingRecipient")
        ),
        facet_metadata={"crs": FacetMetadata(provenance_id=_CRS, unit="USD")},
    )

    result = _resolve(
        _Lookup(_match(name=name, dcids=dcids, pool="ours", qualifiers=qualifiers)),
        graph=graph,
        llm=_RejectWordsLLM(),
        entity_roles={"Kenya": [DoorRole(axis="destination", span="Kenya")]},
        coverage=FakeCoverageService(coverage).snapshot(),
    )

    if finance is None:
        assert _refusal(result) == _UNREAD
        return
    assert result.status == "definite"
    types = {
        rows[dcid].constraint_properties["crsTypeOfFinance"] for dcid in elected_stat_vars(result)
    }
    assert types == {f"CRSTypeOfFinance{number}" for number in finance}
    assert _stated(result)[2] == (f"{name} (grants)" if qualifiers else name)


# -- what an earlier reading refused --


@pytest.mark.parametrize("query", ["gdp per capita", "economic output per head"])
def test_a_name_does_not_make_the_total_a_figure_per_person(query: str) -> None:
    """Recall finds GDP and the part refuses it for the denominator. A match on the same
    variable whose qualifiers miss the denominator does not answer."""
    match = _match(name="GDP", dcids=(_GDP,), pool="ours")

    result = _resolve(
        _Lookup(match),
        graph=_graph(recalled=((_GDP, 0.9),), data=(_GDP,), query=query),
        query=query,
    )

    assert _refusal(result) == ("no_data", "denominator_not_available", None)


def test_a_name_does_not_make_the_total_a_figure_for_refugees() -> None:
    query, refugees, status = "refugee population", "Count_Person_UNHCR", "refugeeStatus"
    nodes = {
        KEN: {"label": "Kenya", "type": "Country"},
        status: {"label": "Mandate status"},
        "UNHCRMandate": {"label": "Under UNHCR mandate"},
        _POPULATION: _with_name(sv_node(_POPULATION, meas_prop="count"), "Total population"),
        refugees: _with_name(
            sv_node(refugees, meas_prop="count", constraints={status: "UNHCRMandate"}),
            "Refugee population",
        ),
    }
    graph = FakeGraph(
        nodes=nodes,
        obs={f"{_POPULATION}|{KEN}": [FACET]},
        detect={query: leg((refugees, 0.95), (_POPULATION, 0.9))},
        un_detect={query: leg()},
        resolve={"Kenya": KEN},
    )
    absent = SlotBindingDraft(axis="how", property_dcid=status, kind="absent")

    result = _resolve(
        _Lookup(_PEOPLE), graph=graph, query=query, llm=_RejectWordsLLM(bindings=(absent,))
    )

    assert _refusal(result) == ("no_data", "qualifier_not_bound", None)


# -- negation --


@pytest.mark.parametrize(
    ("asked", "name", "differs"),
    [
        ("people without electricity", "Access to electricity (% of population)", True),
        ("children not in school", "Primary school enrolment", True),
        ("people who can't read", "Literacy rate", True),
        ("people lacking clean water", "People using safe drinking water services", True),
        ("households with electricity", "Population without access to electricity", True),
        ("employment rate", "Unemployment rate", True),
        ("illiterate adults", "Adult literacy rate", True),
        ("concessional loans", "Non-concessional loans", True),
        ("reserves excluding gold", "Total reserves (includes gold)", True),
        ("people without electricity", "Population without access to electricity", False),
        ("children not in school", "Out-of-school children", False),
        ("people without jobs", "Population: Unemployed", False),
        ("people without power", "Electricity production (units)", True),
        ("reserves without gold", "Total reserves excluding gold", False),
        ("foreign reserves", "Total reserves excluding gold", False),
        ("deaths from chronic diseases", "Deaths from non-communicable diseases", False),
        ("deaths from communicable diseases", "Deaths from non-communicable diseases", True),
        (
            "women who never finished tertiary school",
            "Education: Post Secondary Non Tertiary",
            False,
        ),
        ("exercise at work", "Exercise: Non Work Related", True),
        ("non-resident visitors", "Visitors", True),
        ("resident visitors", "Nonresident visitors", True),
        ("financial flows from abroad", "Foreign direct investment, net inflows", False),
        ("joblessness", "Unemployment rate", False),
        ("jobless adults", "Employment rate", True),
        ("people with jobs", "Unemployment, total", True),
        ("men who can read", "Adult illiterate population, 15+ years, male", True),
        ("met need for contraception", "Unmet need for contraception", True),
        ("active young people", "Inactive youth", True),
        ("hungry people", "Population in severe food insecurity", False),
        ("people without electricity", "Population in severe food insecurity", True),
        ("under-five deaths", "Deaths under five, United Nations estimate", False),
        ("refugees", "UNHCR refugee count", False),
        ("internet users", "Fixed wireless subscriptions, UN series", False),
        ("grown-ups able to read", "Literacy rate", False),
    ],
)
def test_a_measure_differs_in_negation(asked: str, name: str, differs: bool) -> None:
    assert differs_in_negation(asked, name) is differs


def test_a_match_meaning_the_opposite_leaves_the_refusal() -> None:
    query = "grown-ups not able to read"
    llm = ElectLLM()

    result = _resolve(_Lookup(_LITERACY), graph=_graph(query=query), query=query, llm=llm)

    assert _refusal(result) == _UNREAD
    assert llm.prompts == []


# -- the reply --


def _reply(lookup: _Lookup | None, *, graph: FakeGraph):
    part = ParsedPart(variable_text=_ASKED, entities=[ParsedEntity(text="Kenya")])
    return asyncio.run(
        resolve_async(
            ResolveRequest(input=ParsedInput(parts=[part])),
            graph=graph,
            resolver=make_resolver(graph),
            llm=ElectLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            measure_lookup=lookup,
        )
    )


@pytest.mark.parametrize(
    ("matches", "status", "shown"),
    [
        pytest.param((_LITERACY,), "definite", "Literacy rate", id="one"),
        pytest.param(
            (_LITERACY, _PEOPLE), "candidates", "Literacy rate and Total population", id="several"
        ),
    ],
)
def test_the_reply_states_the_words_and_the_measure_read_for_them(
    matches: tuple[MeasureMatch, ...], status: str, shown: str
) -> None:
    (part,) = _reply(_Lookup(*matches), graph=_graph()).parts

    assert (part.status, part.variable_text) == (status, _ASKED)
    departures = [d for d in part.departures if d.code == "closest_match"]
    assert [(d.asked, d.shown) for d in departures] == [(_ASKED, shown)]


def test_a_streamed_read_keeps_the_departure() -> None:
    """`done` replaces a streamed part's departures once its observations are read, and the
    list then is the one the part shipped."""
    region = _resolve(_Lookup(_LITERACY))
    response = assemble_region(
        region, extra_warnings=[], start_ms=0, engine_build="test", max_candidates=5
    )
    (source,) = part_sources(response, answered=[region], streaming=[region])
    assert [d.code for d in source.part.departures] == ["closest_match"]
    event = ObservationsEvent(
        spec_id=region.spec.spec_id,
        observations=omitted_observations(OBSERVATIONS_NO_POINTS, "no points"),
    )

    assert late_departures(source, events=(event,), warnings=()) is None


def test_the_log_names_what_each_match_came_to(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        _resolve(_Lookup(_LITERACY, _UN_LITERACY), graph=_graph(data=(OURS,)))

    (line,) = [m for m in caplog.messages if m.startswith("read_by_meaning ")]
    assert "outcome=answered,no_data/no_observations " in line
