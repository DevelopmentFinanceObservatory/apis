"""Pool order: our pass elects over our candidates, and the UN System Data Commons'
shapes, derived beside it, reach a menu on the UN pass that runs when ours ends `no_data`
(`region.pipeline._fill_gap`). With `SEARCH_UN_ON_FIRST_MENU` they also reach our pass's
menu beside ours (`region.phase_intake._merge_un_pool`). Each pool meets its own score
floor, and a part waits for the UN resolve and its shape derivation at most
`SEARCH_UN_FIRST_PASS_WAIT_S` from the start of derivation: when its own pass ends
`no_data`, or under the flag when its best shape is weak.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from datetime import date
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.search.binding.bind import ShapeRating, _UniversalBindOutput
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.stated_words_read import StatedWord, StatedWordsOutput
from dfo_apis.search.families.shape import Pool, ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
    ResolveRequest,
)
from dfo_apis.search.models.response import NoDataPart, Part, ResolveResponse
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier, QualifierMatch
from dfo_apis.search.render.parts.no_data import NO_DATA_PHRASES
from dfo_apis.search.retrieval.clients.graph import (
    UN_REFUSED,
    DetectedSV,
    Detection,
    UnRefused,
)
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import (
    DefaultScopeIndexSourcedError,
    GraphCapExceededError,
    GraphInfraError,
    LLMOutputRefused,
)
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.v2.answer.projection import project, projection_context, refusal_code
from dfo_data_tools.indexes.binding.catalogue import note_un_blocked_places
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE
from dfo_data_tools.materialise.vocabulary.errors import UpstreamVersionChangedError
from dfo_data_tools.platform.telemetry.timings import record_elapsed
from search.engine.conjoin import assemble_region
from search.engine.events import (
    DoneEvent,
    Event,
    EventSink,
    FrameEvent,
    ResponseEvent,
    SentenceEvent,
    StepEvent,
)
from search.engine.region import phase_intake, pipeline
from search.engine.region.phase_rank_bind import _dataset_candidates
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult, unfinished_search_result
from search.engine.region.state import EngineOptions, ResolveState, UnLeg, UnPool
from tests.apis.search.support._binders import nominee_ratings
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader, offline_events
from tests.apis.search.support._replies import NO_RATING
from tests.apis.search.test_ids_index_sourcing import crs_shape
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.indexes.origin_catalogue.support import build_arc_tables
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


KEN = "country/KEN"
_TZA = "country/TZA"
OURS = "Percent_Person_Literate"
_UN = "undata/unicef/SERIES-ED_LR"
_UNESCO = "undata/unesco/SERIES-LR_AG15T24"
_UNFPA = "undata/unfpa/PCT_LITERATE"
_POPULATION = "Count_Person"
_FEMALE_POPULATION = "Count_Person_Female"
_GDP = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_UN_GDP_PER_CAPITA = "undata/wb/SERIES-NY_GDP_PCAP_CD"
QUERY = "literacy rate"
_PER_CAPITA_QUERY = "gdp per capita"


def _arc(*dcids: str) -> dict:
    return {"nodes": [{"dcid": dcid} for dcid in dcids]}


def sv_node(
    dcid: str,
    *,
    population_type: str = "Person",
    meas_prop: str,
    constraints: dict[str, str] | None = None,
    denominator: str | None = None,
) -> dict:
    constraints = constraints or {}
    arcs = {
        "typeOf": _arc("StatisticalVariable"),
        "name": {"nodes": [{"value": dcid}]},
        "populationType": _arc(population_type),
        "measuredProperty": _arc(meas_prop),
        "statType": _arc("measuredValue"),
        "constraintProperties": _arc(*constraints),
        **{prop: _arc(value) for prop, value in constraints.items()},
    }
    if denominator is not None:
        arcs["measurementDenominator"] = _arc(denominator)
    return {"label": dcid, "type": "StatisticalVariable", "arcs": arcs}


NODES = {
    KEN: {"label": "Kenya", "type": "Country"},
    _TZA: {"label": "Tanzania", "type": "Country"},
    OURS: sv_node(OURS, meas_prop="literacyRate"),
    # A UN series has its own population type, as every UN System Data Commons variable does.
    _UN: sv_node(_UN, population_type="undata/unicef/SERIES-ED_LR", meas_prop="value"),
    _UNESCO: sv_node(_UNESCO, population_type=_UNESCO, meas_prop="value"),
    _UNFPA: sv_node(_UNFPA, population_type=_UNFPA, meas_prop="value"),
    _POPULATION: sv_node(_POPULATION, meas_prop="count"),
    _FEMALE_POPULATION: sv_node(
        _FEMALE_POPULATION, meas_prop="count", constraints={"gender": "Female"}
    ),
    _GDP: sv_node(_GDP, population_type="EconomicActivity", meas_prop="amount"),
    _UN_GDP_PER_CAPITA: sv_node(
        _UN_GDP_PER_CAPITA, population_type="undata/wb/SERIES-NY_GDP_PCAP_CD", meas_prop="value"
    ),
}

FACET = {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}


def leg(*scored: tuple[str, float]) -> dict:
    return {"svs": [dcid for dcid, _ in scored], "cosine_scores": [score for _, score in scored]}


def _graph(
    *,
    ours: tuple[tuple[str, float], ...] = ((OURS, 0.9),),
    un: tuple[tuple[str, float], ...] | UnRefused | None = ((_UN, 0.85),),
    data: tuple[str, ...] = (_UN,),
    query: str = QUERY,
    cls: type[FakeGraph] = FakeGraph,
    nodes: dict[str, dict] = NODES,
    **kwargs,
) -> FakeGraph:
    """Our resolve returns `ours` and the UN's `un` (`None` or `UN_REFUSED` fails it), over `nodes`; the
    variables in `data` have observations at Kenya."""
    return cls(
        nodes=nodes,
        obs={f"{dcid}|{KEN}": [FACET] for dcid in data},
        detect={query: leg(*ours)},
        un_detect={query: leg(*un) if isinstance(un, tuple) else un},
        resolve={"Kenya": KEN, "Tanzania": _TZA},
        **kwargs,
    )


def menu_blocks(prompt: str) -> list[str]:
    """Each shape's block of the bind menu, in menu order."""
    shapes = prompt.split("CANDIDATE SHAPES", 1)[1]
    return re.split(r"\nShape \d+:\n", shapes)[1:]


class ElectLLM:
    """Elects the menu shape whose sample members name `dcid`, else the first, or with
    `ask_without` asks when no shape names `dcid`. It binds nothing but `bindings`, on the
    first bind only, and nominates the shapes naming `nominate` (`also_plausible`). Its
    quantity read chooses the denominator `denominator` names, when given, on the phrase's
    words `base_words`. With `states_words` it rates every word it is asked about as stated,
    and else rates none, which degrades the part. Records each bind menu it saw."""

    def __init__(
        self,
        dcid: str | None = None,
        *,
        nominate: tuple[str, ...] = (),
        bindings: tuple[SlotBindingDraft, ...] = (),
        ask_without: bool = False,
        states_words: bool = False,
    ) -> None:
        self.dcid = dcid
        self.states_words = states_words
        self.nominate = nominate
        self.bindings = bindings
        self.ask_without = ask_without
        self.prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            if not self.states_words:
                return NO_RATING
            words = [StatedWord(index=i, stated=True) for i in range(20)]
            return StatedWordsOutput(words=words), None
        assert schema.__name__ == "_UniversalBindOutput"
        self.prompts.append(prompt)
        blocks = menu_blocks(prompt)
        chosen = next(
            (i for i, block in enumerate(blocks) if self.dcid is not None and self.dcid in block),
            None,
        )
        usage = {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0}
        nominated = [
            i for i, block in enumerate(blocks) if any(dcid in block for dcid in self.nominate)
        ]
        output = _UniversalBindOutput(
            chosen_shape_index=chosen or 0,
            bindings=list(self.bindings) if len(self.prompts) == 1 else [],
            also_plausible=nominated or None,
            ask="Which measure do you mean?" if chosen is None and self.ask_without else None,
            measuring=[
                ShapeRating(index=chosen or 0, rating=1.0),
                *nominee_ratings(nominated, rated=(chosen or 0,)),
            ],
        )
        return output, usage


async def _resolving(
    graph: FakeGraph,
    *,
    query: str = QUERY,
    entities: tuple[str, ...] = ("Kenya",),
    llm: ElectLLM | None = None,
    emit: EventSink | None = None,
    source_scope: SourceScope | None = None,
    qualifiers: tuple[CodedQualifier, ...] | None = None,
    deadline: float | None = None,
    posted_quantity: ParsedQuantity | None = None,
    sources_alone: str | None = None,
) -> RegionResult:
    return await resolve_variable(
        query,
        identity_version="spec1",
        entities=list(entities),
        date_request=None,
        detect_query=query,
        role_query=query,
        qualifiers=qualifiers,
        pac=True,
        graph=graph,
        resolver=make_resolver(graph),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        llm=llm or ElectLLM(),
        base_timing={},
        emit=emit,
        source_scope=source_scope,
        coverage=empty_coverage_snapshot(),
        options=EngineOptions(deadline=deadline),
        posted_quantity=posted_quantity,
        sources_alone=sources_alone,
    )


def resolve(graph: FakeGraph, **kwargs) -> RegionResult:
    return asyncio.run(_resolving(graph, **kwargs))


def elected_stat_vars(result: RegionResult) -> list[str]:
    return [sv.ref.ref for spec in result.specs for sv in spec.resolved.members]


def _codes(result: RegionResult) -> list[str]:
    return [w.code for w in result.warnings]


def _menu(llm: ElectLLM) -> str:
    (prompt,) = llm.prompts
    return prompt


def _named(llm: ElectLLM, dcid: str) -> list[bool]:
    """Whether each bind menu `llm` saw, in order, names `dcid`."""
    return [dcid in prompt for prompt in llm.prompts]


def _gap_fill_line(caplog: pytest.LogCaptureFixture) -> str:
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("gap_fill ")]
    return line


def _origins(prompt: str) -> list[tuple[str, str]]:
    """Each menu shape's member and origin, in menu order."""
    return [
        (
            next(dcid for dcid in NODES if dcid in block),
            re.search(r"origin: ([^\n]*)", block).group(1),
        )
        for block in menu_blocks(prompt)
    ]


class _SlowOurReads(FakeGraph):
    """Holds the first arc read naming our literacy rate for half a second, so the UN leg
    finishes before our derivation does."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.held = False

    def node_arcs_batch(self, dcids):
        if not self.held and OURS in dcids:
            self.held = True
            time.sleep(0.5)
        return super().node_arcs_batch(dcids)


# -- pool order --


@pytest.mark.parametrize(
    ("on_first_menu", "cls"),
    [
        pytest.param(False, FakeGraph, id="flag-off"),
        pytest.param(True, FakeGraph, id="flag-on"),
        pytest.param(True, _SlowOurReads, id="flag-on-un-leg-first"),
    ],
)
def test_our_pass_answers_and_the_un_pool_reaches_no_menu(
    caplog, search_settings, on_first_menu: bool, cls: type[FakeGraph]
) -> None:
    """Our literacy rate and the UN's series both have data at Kenya, and the model would
    elect the UN's series were it on the menu. Our pass answers from ours alone, so the UN
    reading neither displaces ours nor stands beside it as a rival. Under
    `SEARCH_UN_ON_FIRST_MENU` our strong shape never takes the UN pool, even when the UN leg
    finishes before our slow derivation does, so the answer does not depend on which read
    came first."""
    search_settings(un_on_first_menu=on_first_menu)
    llm = ElectLLM(_UN, nominate=(_UN,))

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(_graph(data=(OURS, _UN), cls=cls), llm=llm)

    assert (result.status, elected_stat_vars(result)) == ("definite", [OURS])
    assert _named(llm, _UN) == [False]
    assert "un_system_unavailable" not in _codes(result)
    assert _gap_fill_line(caplog) == (
        "gap_fill part=0 status=definite/None pool=ours un_pass=skipped:answered un_ms=0"
        " bind_asked=false un_merged=false doubted=false"
    )


def test_a_merged_menu_seats_our_pool_first(caplog, search_settings) -> None:
    """Our literacy rate clears its floor but is weak, so our pass waits for the UN leg,
    whose GDP per capita series, another measure, scores higher on its own resolver's
    scale. The menu holds both, each showing its pool's origin, ours first
    (`seating.seat_menu`)."""
    search_settings(un_on_first_menu=True)
    llm = ElectLLM(OURS)
    graph = _graph(ours=((OURS, 0.68),), un=((_UN_GDP_PER_CAPITA, 0.85),), data=(OURS,))

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(graph, llm=llm)

    assert _origins(_menu(llm)) == [
        (OURS, "our Data Commons"),
        (_UN_GDP_PER_CAPITA, "UN System Data Commons"),
    ]
    assert (result.status, elected_stat_vars(result)) == ("definite", [OURS])
    assert _gap_fill_line(caplog).endswith(" un_merged=true doubted=false")


@pytest.mark.parametrize(
    ("on_first_menu", "ours_count"),
    [
        pytest.param(False, 1, id="flag-off"),
        pytest.param(True, 1, id="un-seated"),
        pytest.param(True, 2, id="un-seated-after-two"),
        pytest.param(True, 8, id="un-unseated"),
    ],
)
def test_a_doubted_answer_reaches_the_un_shape_its_menu_left_unseated(
    monkeypatch, search_settings, on_first_menu: bool, ours_count: int
) -> None:
    """Our weak literacy shapes take the menu's seats first (`seating.seat_menu`), and the
    binder rates "none of the shapes" above its pick of ours. A UN shape that took a seat
    was elected on our menu; one that took none reached no binder, so the UN pass runs over
    it and elects it."""
    search_settings(un_on_first_menu=on_first_menu, bind_top_k=8)
    ours = [f"{OURS}_{k}" for k in range(ours_count)]
    nodes = {
        **NODES,
        **{dcid: sv_node(dcid, population_type=dcid, meas_prop="literacyRate") for dcid in ours},
    }
    graph = FakeGraph(
        nodes=nodes,
        obs={f"{dcid}|{KEN}": [FACET] for dcid in (*ours, _UN)},
        detect={QUERY: leg(*((dcid, 0.68) for dcid in ours))},
        un_detect={QUERY: leg((_UN, 0.9))},
        resolve={"Kenya": KEN},
    )
    _doubting(monkeypatch, "ours")

    result = resolve(graph, llm=ElectLLM(_UN))

    assert (result.status, elected_stat_vars(result)) == ("definite", [_UN])


class _LoggedGraph(FakeGraph):
    """Records the name of every public method called on it."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.calls: list[str] = []

    def __getattribute__(self, name: str):
        value = super().__getattribute__(name)
        if not name.startswith("_") and callable(value):
            self.calls.append(name)
        return value


def _doubt_ours(
    monkeypatch, *, un_doubted: bool, at_un_bind: Callable[[], None] = lambda: None
) -> None:
    """Our binder doubts its pick (`BindResult.none_first`), and the UN pass's when
    `un_doubted`. `at_un_bind` runs as the UN pass's bind answers."""
    bind = GeminiBinder.bind

    async def doubting(self, request, *, llm):
        result, usage = await bind(self, request, llm=llm)
        if request.pool == "un_system":
            at_un_bind()
        return dataclasses.replace(result, none_first=request.pool == "ours" or un_doubted), usage

    monkeypatch.setattr(GeminiBinder, "bind", doubting)


@pytest.mark.parametrize("un_doubted", [True, False], ids=["un-doubted", "un-undoubted"])
def test_a_doubted_un_pass_reads_nothing_after_its_bind(
    monkeypatch, caplog, un_doubted: bool
) -> None:
    """Our binder doubts its pick of our literacy rate, so the UN pass runs. Where its
    binder doubts its pick too, no phase and no graph read follows its bind, and our answer
    stands as a finished search's, with the model usage of both binds. Where it does not,
    the UN pass reads on and its answer stands."""
    graph = _graph(data=(OURS, _UN), cls=_LoggedGraph)
    llm = ElectLLM(_UN)
    reads_at_un_bind: list[int] = []
    phases_after: list[str] = []
    enter_phase = pipeline.enter_phase

    def entering(name: str, **kwargs) -> None:
        if reads_at_un_bind and kwargs.get("pool") == "un_system":
            phases_after.append(name)
        enter_phase(name, **kwargs)

    _doubt_ours(
        monkeypatch,
        un_doubted=un_doubted,
        at_un_bind=lambda: reads_at_un_bind.append(len(graph.calls)),
    )
    monkeypatch.setattr(pipeline, "enter_phase", entering)

    with caplog.at_level(logging.INFO, logger=pipeline.__name__):
        result = resolve(graph, llm=llm)

    (at_bind,) = reads_at_un_bind
    assert _named(llm, _UN) == [False, True]
    assert result.status == "definite"
    assert result.llm_usage == {"input_tokens": 2, "output_tokens": 2, "cached_tokens": 0}
    if un_doubted:
        assert elected_stat_vars(result) == [OURS]
        assert (phases_after, graph.calls[at_bind:]) == (["end_related_reads"], [])
        assert " un_pass=ended:doubted " in _gap_fill_line(caplog)
        assert not (result.search_unfinished or result.source_unsearched or result.degraded)
        assert "un_system_unavailable" not in _codes(result)
    else:
        assert elected_stat_vars(result) == [_UN]
        assert "outcome" in phases_after and graph.calls[at_bind:]
        assert " un_pass=ran:definite/None " in _gap_fill_line(caplog)


def _literacy_graph(cls: type[FakeGraph] = FakeGraph) -> FakeGraph:
    """Our literacy rate and the UN's, both with data at Kenya and both named "Literacy
    rate", so no word of the query is left for the stated-words read."""
    return _graph(
        data=(OURS, _UN),
        cls=cls,
        nodes={
            **NODES,
            OURS: _with_name(sv_node(OURS, meas_prop="literacyRate"), "Literacy rate"),
            _UN: _with_name(sv_node(_UN, population_type=_UN, meas_prop="value"), "Literacy rate"),
        },
    )


@pytest.mark.parametrize("un_doubted", [True, False], ids=["un-doubted", "un-undoubted"])
def test_a_refusal_after_the_un_bind_refuses_the_request_only_when_undoubted(
    monkeypatch, un_doubted: bool
) -> None:
    """The UN pass's materialise refuses the whole request. An undoubted UN pass reaches it
    and the refusal propagates; a doubted one ends at its bind, so our answer stands."""
    materialise = pipeline._phase_materialise

    async def refusing(state: ResolveState) -> RegionResult | None:
        if state.pool == "un_system":
            raise DefaultScopeIndexSourcedError("scope")
        return await materialise(state)

    monkeypatch.setattr(
        pipeline,
        "_PHASES",
        tuple(refusing if phase is materialise else phase for phase in pipeline._PHASES),
    )
    _doubt_ours(monkeypatch, un_doubted=un_doubted)
    graph = _literacy_graph()

    if un_doubted:
        assert elected_stat_vars(resolve(graph, llm=ElectLLM(_UN))) == [OURS]
    else:
        with pytest.raises(DefaultScopeIndexSourcedError):
            resolve(graph, llm=ElectLLM(_UN))


@pytest.mark.parametrize(
    ("ours_has_data", "sources_alone", "elected"),
    [
        pytest.param(False, None, _UN, id="ours-without-data"),
        pytest.param(True, "UNHCR", OURS, id="words-name-no-measure"),
    ],
)
def test_a_doubted_un_pass_runs_to_its_end_where_it_can_change_the_answer(
    monkeypatch, caplog, ours_has_data: bool, sources_alone: str | None, elected: str
) -> None:
    """Both binders doubt their picks. Where ours ends no_data, the UN answer still stands.
    Where the words name a source alone and no measure of ours, our answer stands, and says
    the words name no measure only because the UN answer's specs show none either."""
    _doubt_ours(monkeypatch, un_doubted=True)
    data = (OURS, _UN) if ours_has_data else (_UN,)

    with caplog.at_level(logging.INFO, logger=pipeline.__name__):
        result = resolve(_graph(data=data), llm=ElectLLM(_UN), sources_alone=sources_alone)

    assert " un_pass=ran:definite/None " in _gap_fill_line(caplog)
    assert (result.status, elected_stat_vars(result)) == ("definite", [elected])
    assert result.elected_measure_unnamed is (sources_alone is not None)


class _FailingGraph(FakeGraph):
    """Fails every observation facet read once `down` is set."""

    down = False

    def observation_facets(self, **kwargs):
        if self.down:
            raise GraphInfraError("the facet read failed", upstream_status=503)
        return super().observation_facets(**kwargs)


@pytest.mark.parametrize(
    ("un_doubted", "reads_fail", "elected", "stored"),
    [
        pytest.param(True, True, OURS, True, id="un-doubted"),
        pytest.param(False, True, OURS, False, id="un-undoubted"),
        pytest.param(False, False, _UN, True, id="un-undoubted-reads-served"),
    ],
)
def test_an_answer_is_stored_when_the_failing_reads_follow_a_doubted_un_bind(
    monkeypatch, un_doubted: bool, reads_fail: bool, elected: str, stored: bool
) -> None:
    """Every facet read after the UN pass's bind fails. A doubted UN pass makes none, so the
    response cache stores our answer and serves the next request without a bind. An
    undoubted one loses its reads, so the part states `un_system_unavailable` and no layer
    stores it."""
    graph = _literacy_graph(_FailingGraph)
    _doubt_ours(
        monkeypatch,
        un_doubted=un_doubted,
        at_un_bind=lambda: setattr(graph, "down", reads_fail),
    )
    cache = ResponseCache()
    llm = ElectLLM(_UN)
    request = ResolveRequest(
        input=ParsedInput(
            parts=[ParsedPart(variable_text=QUERY, entities=[ParsedEntity(text="Kenya")])],
            raw_query=f"{QUERY} in Kenya",
        )
    )

    def ask() -> tuple[ResolveResponse, DoneEvent]:
        graph.down = False
        events = offline_events(
            request,
            graph=graph,
            llm=llm,
            response_cache=cache,
            materialise_graph=member_walk_reader(graph),
        )
        done = events[-1]
        assert isinstance(done, DoneEvent)
        return next(e.response for e in events if isinstance(e, ResponseEvent)), done

    response, done = ask()

    (part,) = response.parts
    assert [sv.ref.ref for sv in part.spec.resolved.members] == [elected]
    assert not done.degraded_leg
    assert ("un_system_unavailable" in {w.code for w in part.warnings}) is not stored
    assert (cache.stats().entries > 0) is stored
    binds = len(llm.prompts)
    ask()
    assert (len(llm.prompts) == binds) is stored


@pytest.mark.parametrize("nominated", [True, False], ids=["nominated", "not-nominated"])
def test_one_measure_in_both_pools_stays_two_readings(search_settings, nominated: bool) -> None:
    """Our literacy rate and the UN's both have data at Kenya and seat side by side, neither
    collapsed into the other. A pool apart they are two measures to the status rule, so
    the UN's is listed beside the elected ours only when the model nominates it."""
    search_settings(un_on_first_menu=True)
    llm = ElectLLM(OURS, nominate=(_UN,) if nominated else ())
    graph = _graph(ours=((OURS, 0.68),), un=((_UN, 0.85),), data=(OURS, _UN))

    result = resolve(graph, llm=llm)

    assert [dcid for dcid, _ in _origins(_menu(llm))] == [OURS, _UN]
    assert elected_stat_vars(result) == ([OURS, _UN] if nominated else [OURS])
    assert result.status == ("candidates" if nominated else "definite")


def test_a_part_ours_leaves_without_data_is_answered_by_the_un_pass(caplog) -> None:
    """Our literacy rate has no data at Kenya. The UN pass elects over the UN pool alone,
    with each shape's origin shown, and its answer stands. The stream's frame, shape and
    step events describe our pass, and the answer carries both passes' model usage."""
    llm = ElectLLM(_UN)
    events: list[Event] = []

    async def collect(event: Event) -> None:
        events.append(event)

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(_graph(), llm=llm, emit=collect)

    assert (result.status, elected_stat_vars(result)) == ("definite", [_UN])
    (spec,) = result.specs
    assert [origin.id for origin in spec.resolved.shape.data_commons] == ["un_system"]
    assert _named(llm, OURS) == [True, False]
    assert _named(llm, _UN) == [False, True]
    (un_block,) = menu_blocks(llm.prompts[1])
    assert re.search(r"origin: ([^\n]*)", un_block).group(1) == "UN System Data Commons"
    assert [e.step for e in events if isinstance(e, StepEvent)].count("bind") == 1
    assert len([e for e in events if isinstance(e, FrameEvent)]) == 1
    assert not [e for e in events if isinstance(e, SentenceEvent)]
    assert result.llm_usage == {"input_tokens": 2, "output_tokens": 2, "cached_tokens": 0}
    assert "un_system_unavailable" not in _codes(result)
    assert _gap_fill_line(caplog).startswith(
        "gap_fill part=0 status=no_data/no_observations pool=ours un_pass=ran:definite/None "
    )


def test_a_un_pass_that_also_ends_no_data_keeps_our_refusal(caplog) -> None:
    llm = ElectLLM()

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(_graph(data=()), llm=llm)

    assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
    assert [sv.ref for sv in result.elected_stat_vars or []] == [OURS]
    assert _named(llm, _UN) == [False, True]
    assert "un_pass=ran:no_data/" in _gap_fill_line(caplog)


def test_a_un_pass_whose_bind_the_schema_refuses_keeps_our_refusal_unwarned() -> None:
    """The refused UN pass does not stand, so the part carries no warning of its bind."""

    class RefusedUnPass(ElectLLM):
        async def generate_structured(self, *, prompt, system, schema):
            answer = await super().generate_structured(prompt=prompt, system=system, schema=schema)
            if issubclass(schema, _UniversalBindOutput) and _named(self, OURS)[-1] is False:
                raise LLMOutputRefused("a binding that names no value")
            return answer

    llm = RefusedUnPass(_UN)
    result = resolve(_graph(), llm=llm)

    assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
    assert _named(llm, _UN) == [False, True]
    assert "degenerate_binding_detected" not in _codes(result)


def test_a_un_fallback_answers_where_the_bound_member_of_ours_reads_zero() -> None:
    """ "female population of Togo": ours has data where the question asks through its
    total, and Female, bound on it, names a member with none. Our pass ends no_data, and
    the UN pass answers from the UN's reading."""
    female = SlotBindingDraft(
        axis="how", property_dcid="gender", kind="value", value_dcids=["Female"]
    )
    llm = ElectLLM(_POPULATION, bindings=(female,))
    graph = _graph(
        ours=((_POPULATION, 0.9), (_FEMALE_POPULATION, 0.88)),
        data=(_POPULATION, _UN),
        query="female population",
    )

    result = resolve(graph, query="female population", llm=llm)

    assert (result.status, elected_stat_vars(result)) == ("definite", [_UN])
    assert _named(llm, _UN) == [False, True]


@pytest.mark.parametrize(
    ("floors", "scores", "on_first_menu", "menus"),
    [
        pytest.param((0.75, 0.65), (0.7, 0.7), False, [[_UN]], id="ours-under-its-floor"),
        pytest.param((0.65, 0.75), (0.7, 0.7), False, [[OURS]], id="un-under-its-floor"),
        pytest.param((0.65, 0.65), (0.66, 0.6), True, [[OURS]], id="merged-un-under-its-floor"),
        pytest.param((0.65, 0.65), (0.66, 0.7), True, [[OURS, _UN]], id="merged-un-over-its-floor"),
    ],
)
def test_each_pool_meets_its_own_score_floor(
    search_settings,
    floors: tuple[float, float],
    scores: tuple[float, float],
    on_first_menu: bool,
    menus: list[list[str]],
) -> None:
    """Neither resolver's candidate has data at Kenya. Each floor drops only its own pool's:
    under ours, our pass holds no shape and the UN pass elects the UN's; under the UN's,
    the UN pass holds no shape and never binds. A UN shape merged onto our weak pass's menu
    (`SEARCH_UN_ON_FIRST_MENU`) meets the UN's floor there too: below it, it reaches
    neither menu; over it, the merged menu elects it, and the UN pass, holding only the
    shape our pass found without data, does not run."""
    ours_floor, un_floor = floors
    ours_score, un_score = scores
    search_settings(
        unknown_score_threshold=ours_floor,
        un_unknown_score_threshold=un_floor,
        un_on_first_menu=on_first_menu,
    )
    llm = ElectLLM(_UN)

    resolve(_graph(ours=((OURS, ours_score),), un=((_UN, un_score),), data=()), llm=llm)

    assert [[dcid for dcid in (OURS, _UN) if dcid in prompt] for prompt in llm.prompts] == menus


def test_a_per_capita_query_lists_each_pools_shape_without_a_denominator_as_not_electable() -> None:
    """Neither our GDP level nor the UN series, which states no denominator, serves a
    per-person form, so each pass's menu is empty and its pool's shape is not electable. A
    model that names neither as nearest leaves the part refusing on the form, flagging
    nothing."""
    llm = ElectLLM()
    graph = _graph(
        ours=((_GDP, 0.9),),
        un=((_UN_GDP_PER_CAPITA, 0.85),),
        data=(_GDP, _UN_GDP_PER_CAPITA),
        query=_PER_CAPITA_QUERY,
    )

    result = resolve(graph, query=_PER_CAPITA_QUERY, llm=llm)

    assert result.status == "no_data"
    assert result.no_data_reason == "denominator_not_available"
    assert not result.flagged_match
    assert ["CANDIDATE SHAPES (0 total)" in prompt for prompt in llm.prompts] == [True, True]
    assert _named(llm, _UN_GDP_PER_CAPITA) == [False, True]


# -- when the UN pass does not run --


@pytest.mark.parametrize(
    ("entities", "reason"),
    [
        pytest.param(("Atlantis",), "entity_not_resolved", id="unresolved-entity"),
        pytest.param(("Kenya", "Tanzania"), "entity_set_too_large", id="places-over-the-bound"),
    ],
)
def test_an_entity_terminal_runs_no_un_pass(caplog, search_settings, entities, reason) -> None:
    """A part that ends on the request's entities is not filled from the UN's candidates,
    which hold data at Kenya. Two named places are over a bound of one."""
    search_settings(max_child_places=1)
    llm = ElectLLM()

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(_graph(), entities=entities, llm=llm)

    assert (result.status, result.no_data_reason) == ("no_data", reason)
    assert not any(_named(llm, _UN))
    assert "un_pass=skipped:entity " in _gap_fill_line(caplog)


def test_a_part_excluding_a_source_keeps_the_tables_the_index_does_not_declare() -> None:
    """A part that excludes a source keeps the CRS shape, a declared table its scope still
    allows, and the UN and base series the index does not declare: the scoped read serves
    none of an excluded source's data for them."""
    crs = crs_shape()
    un = _shape(_UN, population_type="undata/unicef/SERIES-ED_LR", pool="un_system")
    base = _shape(OURS, population_type="Person", pool="ours")
    excluding = SourceScope(
        allowed=frozenset({"provenance/OECDCreditorReportingSystem", "dc/base/WDI", "undata/p/X"}),
        named=False,
    )

    kept = _dataset_candidates([crs, un, base], excluding)

    assert [shape.shape_id for shape in kept] == [crs.shape_id, un.shape_id, base.shape_id]


@pytest.mark.parametrize("on_first_menu", [False, True], ids=["flag-off", "flag-on"])
def test_a_scope_allowing_no_un_provenance_never_starts_the_un_leg(
    caplog, search_settings, on_first_menu: bool
) -> None:
    search_settings(un_on_first_menu=on_first_menu)
    leg = _Leg()
    graph = _graph(cls=_PendingUnGraph, leg=leg)
    llm = ElectLLM()
    named = SourceScope(allowed=frozenset({"dc/base/WDI"}), named=True)

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = asyncio.run(asyncio.wait_for(_resolving(graph, llm=llm, source_scope=named), 5))

    assert leg.waiters == 0
    assert result.status == "no_data"
    assert "un_system_unavailable" not in _codes(result)
    assert not any(_named(llm, _UN))
    assert "un_pass=skipped:source_scope " in _gap_fill_line(caplog)


_URBAN_POPULATION = "Count_Person_Urban"
_URBAN = SlotBindingDraft(
    axis="how", property_dcid="placeOfResidenceClassification", kind="value", value_dcids=["Urban"]
)


@pytest.mark.parametrize(
    ("query", "bindings", "elected"),
    [
        pytest.param("population", (), _POPULATION, id="total"),
        pytest.param("urban population", (_URBAN,), _URBAN_POPULATION, id="urban"),
    ],
)
def test_a_part_naming_a_base_source_reads_population_as_the_person_count(
    query: str, bindings: tuple[SlotBindingDraft, ...], elected: str
) -> None:
    """ "population" names type of finance `CRSTypeOfFinance4` in every code system, and it
    is the measure of a count of persons, so a part naming a base source answers the count
    and records no term it could not apply."""
    nodes = {
        **NODES,
        _URBAN_POPULATION: sv_node(
            _URBAN_POPULATION,
            meas_prop="count",
            constraints={"placeOfResidenceClassification": "Urban"},
        ),
    }
    graph = _graph(
        ours=((_POPULATION, 0.9), (_URBAN_POPULATION, 0.88)),
        un=None,
        data=(_POPULATION, _URBAN_POPULATION),
        query=query,
        nodes=nodes,
    )
    named = SourceScope(allowed=frozenset({"dc/base/WDI"}), named=True)

    result = resolve(
        graph, query=query, llm=ElectLLM(_POPULATION, bindings=bindings), source_scope=named
    )

    assert (result.status, elected_stat_vars(result)) == ("definite", [elected])
    assert not result.unbound_qualifiers


# -- the UN leg beside our pass --


class _Leg(Future):
    """A running UN resolve that the test settles; counts the waiters it gains."""

    def __init__(self) -> None:
        super().__init__()
        self.set_running_or_notify_cancel()
        self.waiters = 0

    def add_done_callback(self, fn: Callable[[Future], object]) -> None:
        self.waiters += 1
        super().add_done_callback(fn)

    def settle_after(self, seconds: float, un: tuple[DetectedSV, ...] | None) -> None:
        timer = threading.Timer(seconds, self.set_result, args=(un,))
        timer.daemon = True
        timer.start()


class _PendingUnGraph(FakeGraph):
    """Hands out `leg` as every detection's UN leg, as the live client does while the UN
    resolve is still running."""

    def __init__(self, *, leg: _Leg, **kwargs) -> None:
        super().__init__(**kwargs)
        self.leg = leg

    def detect_svs(self, query: str) -> Detection:
        return dataclasses.replace(super().detect_svs(query), un=self.leg)


def _un_leg(dcid: str) -> tuple[DetectedSV, ...]:
    return (DetectedSV(dcid=dcid, score=0.85, type_of="StatisticalVariable", sentence=dcid),)


@pytest.mark.parametrize("on_first_menu", [False, True], ids=["flag-off", "flag-on"])
def test_our_answer_does_not_wait_for_a_running_un_resolve(
    search_settings, on_first_menu: bool
) -> None:
    """The UN resolve never settles. Our pass answers from its strong shape alone without
    waiting out the UN leg's budget, warns nothing, and leaves no task behind. The budget is
    30 s, so a pass that waits it out takes at least 30 s and one that does not stays under
    the 15 s bound however loaded the runner is."""
    search_settings(
        un_first_pass_wait_s=30.0, un_resolve_timeout_s=30.0, un_on_first_menu=on_first_menu
    )
    leg = _Leg()
    llm = ElectLLM()
    graph = _graph(cls=_PendingUnGraph, leg=leg, data=(OURS,))

    async def answer() -> tuple[RegionResult, set[asyncio.Task]]:
        async with asyncio.timeout(40):
            result = await _resolving(graph, llm=llm)
        await asyncio.sleep(0)
        return result, asyncio.all_tasks() - {asyncio.current_task()}

    started = time.monotonic()
    result, leftover = asyncio.run(answer())

    assert time.monotonic() - started < 15.0
    assert result.status == "definite"
    assert [dcid for dcid, _ in _origins(_menu(llm))] == [OURS]
    assert "un_system_unavailable" not in _codes(result)
    assert not leg.done() and not leg.cancelled()
    assert leftover == set()


@pytest.mark.parametrize("leg_state", ["late", "failed"])
def test_a_weak_shape_waits_for_the_un_leg_and_an_answer_warns_on_a_miss(
    caplog, search_settings, leg_state: str
) -> None:
    """Under `SEARCH_UN_ON_FIRST_MENU` our pass's only shape is weak, so it waits for the
    UN leg: out to the bound for a resolve that never settles, or not at all for one that
    failed. The menu is ours alone, and the answer it serves carries
    `un_system_unavailable`. The UN leg's budget is 30 s, so a pass that waits it out takes at
    least 30 s and one that stops at the wait stays under the 15 s bound however loaded the
    runner is."""
    wait = 0.3
    search_settings(un_first_pass_wait_s=wait, un_resolve_timeout_s=30.0, un_on_first_menu=True)
    leg = _Leg()
    llm = ElectLLM()
    graph = (
        _graph(cls=_PendingUnGraph, leg=leg, ours=((OURS, 0.68),), data=(OURS,))
        if leg_state == "late"
        else _graph(un=None, ours=((OURS, 0.68),), data=(OURS,))
    )
    started = time.monotonic()

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = asyncio.run(asyncio.wait_for(_resolving(graph, llm=llm), 60))

    took = time.monotonic() - started
    assert took < 15.0
    if leg_state == "late":
        assert took >= wait
    assert (result.status, elected_stat_vars(result)) == ("definite", [OURS])
    assert [dcid for dcid, _ in _origins(_menu(llm))] == [OURS]
    assert "un_system_unavailable" in _codes(result)
    assert "un_pass=skipped:un_unavailable " in _gap_fill_line(caplog)
    assert _gap_fill_line(caplog).endswith(" un_merged=false doubted=false")


def test_a_un_resolve_in_within_the_wait_fills_a_part_without_data(search_settings) -> None:
    search_settings(un_first_pass_wait_s=2.0)
    leg = _Leg()
    leg.settle_after(0.1, _un_leg(_UN))

    result = resolve(_graph(cls=_PendingUnGraph, leg=leg), llm=ElectLLM(_UN))

    assert elected_stat_vars(result) == [_UN]
    assert "un_system_unavailable" not in _codes(result)


@pytest.mark.parametrize("ours_have_data", [True, False], ids=["answered", "no_data"])
def test_a_slow_un_resolve_warns_only_a_part_without_data(
    search_settings, ours_have_data: bool
) -> None:
    """The UN resolve never settles. Past the wait a part without data warns, and the
    resolve runs on unawaited."""
    search_settings(un_first_pass_wait_s=0.2)
    leg = _Leg()
    data = (OURS, _UN) if ours_have_data else (_UN,)
    llm = ElectLLM(_UN)
    started = time.monotonic()

    result = asyncio.run(
        asyncio.wait_for(_resolving(_graph(cls=_PendingUnGraph, leg=leg, data=data), llm=llm), 60)
    )

    # The resolve never settles, so a pass that ignored the 0.2 s wait would reach the 60 s
    # outer bound; 15 s tells the two apart however loaded the runner is.
    assert time.monotonic() - started < 15.0
    assert result.status == ("definite" if ours_have_data else "no_data")
    assert not any(_named(llm, _UN))
    assert ("un_system_unavailable" in _codes(result)) is not ours_have_data
    assert not leg.done() and not leg.cancelled()


@pytest.mark.parametrize("ours_have_data", [True, False], ids=["answered", "no_data"])
def test_a_failed_un_resolve_warns_only_a_part_without_data(ours_have_data: bool) -> None:
    data = (OURS, _UN) if ours_have_data else (_UN,)

    result = resolve(_graph(un=None, data=data))

    assert result.status == ("definite" if ours_have_data else "no_data")
    assert ("un_system_unavailable" in _codes(result)) is not ours_have_data


class _FailingUnReads(FakeGraph):
    """Raises a UN deployment outage from every arc read that names a UN variable."""

    def node_arcs_batch(self, dcids):
        if any(dcid.startswith("undata/") for dcid in dcids):
            raise GraphInfraError("UN deployment unavailable", upstream_status=503)
        return super().node_arcs_batch(dcids)


class _StalledUnReads(FakeGraph):
    """Holds every arc read that names a UN variable until `release` is set."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.release = threading.Event()

    def node_arcs_batch(self, dcids):
        if any(dcid.startswith("undata/") for dcid in dcids):
            self.release.wait(60)
        return super().node_arcs_batch(dcids)


@pytest.mark.parametrize("cls", [_FailingUnReads, _StalledUnReads], ids=["fails", "stalls"])
def test_a_failed_or_stalled_un_shape_read_answers_within_the_wait(
    search_settings, cls: type[FakeGraph]
) -> None:
    """The UN resolve is in at once and its shape derivation fails or stalls. One wait
    bounds the resolve and the derivation together, so a part whose read stalls answers
    `timed_out` inside it."""
    search_settings(un_first_pass_wait_s=0.2)
    llm = ElectLLM(_UN)
    graph = _graph(cls=cls)

    async def answer() -> tuple[RegionResult, float]:
        # The stalled read is released once the part answers, so the loop's shutdown does
        # not wait on its thread.
        started = time.monotonic()
        try:
            return await asyncio.wait_for(
                _resolving(graph, llm=llm), 90
            ), time.monotonic() - started
        finally:
            if isinstance(graph, _StalledUnReads):
                graph.release.set()

    result, took = asyncio.run(answer())

    # A stalled read holds for 60 s, so a pass that waited on it takes at least that long;
    # 15 s tells the two apart however loaded the runner is.
    assert took < 15.0
    assert (result.status, result.no_data_reason) == ("no_data", "timed_out")
    assert not any(_named(llm, _UN))
    assert "un_system_unavailable" in _codes(result)


class _UnservedUnProbe(FakeGraph):
    """The first availability probe naming a UN variable, the UN leg's, names Kenya as a
    place the UN front door refuses and then fails."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.probed = False

    def observation_facets_batch(self, dcids, *args, **kwargs):
        if not self.probed and any(dcid.startswith("undata/") for dcid in dcids):
            self.probed = True
            note_un_blocked_places([KEN])
            raise GraphInfraError("UN deployment unavailable")
        return super().observation_facets_batch(dcids, *args, **kwargs)


@pytest.mark.parametrize("ours_have_data", [True, False], ids=["answered", "no_data"])
def test_the_un_legs_unserved_reads_mark_only_an_answer_the_un_pass_ran_for(
    search_settings, ours_have_data: bool
) -> None:
    """The UN leg's probe names a refused place and fails. An answer our pass serves never
    read the UN pool, so it carries neither `un_system_unavailable` nor `degraded`; once our
    pass ends without data the UN pass runs over the leg's shapes and carries both."""
    search_settings(un_first_pass_wait_s=2.0)
    data = (OURS, _UN) if ours_have_data else (_UN,)

    result = resolve(_graph(cls=_UnservedUnProbe, data=data), llm=ElectLLM(_UN))

    assert result.status == "definite"
    assert elected_stat_vars(result) == [OURS if ours_have_data else _UN]
    assert ("un_system_unavailable" in _codes(result)) is not ours_have_data
    assert result.degraded is not ours_have_data


_SHAPE_STAGES = ("shape_arcs", "shape_probe", "shape_labels", "shape_groups", "shape_admission")


def test_the_un_legs_derivation_stays_out_of_our_shape_timing(monkeypatch, search_settings) -> None:
    """The UN leg's derivation records an hour of `shape_arcs` before ours starts deriving.
    Each derivation records onto its own collector, so our part's shape stages are ours."""
    search_settings(un_first_pass_wait_s=2.0)
    real_derive = phase_intake.derive_shapes
    un_recorded = threading.Event()

    def derive(**kwargs):
        if any(dcid.startswith("undata/") for dcid in kwargs["confirmed_svs"]):
            record_elapsed("shape_arcs", 3600.0)
            un_recorded.set()
        else:
            assert un_recorded.wait(2)
        return real_derive(**kwargs)

    monkeypatch.setattr(phase_intake, "derive_shapes", derive)

    result = resolve(_graph(data=(OURS, _UN)), llm=ElectLLM(_UN))

    assert elected_stat_vars(result) == [OURS]
    assert set(_SHAPE_STAGES) <= set(result.timing_by_step)
    assert result.timing_by_step["shape_arcs"] < 3_600_000


# -- the UN pass's own failures and bounds --


def _failing_un_pass(monkeypatch, error: Exception, **ours: object) -> None:
    """Our pass runs, its result with the fields `ours` replaced; the UN pass raises `error`."""
    run_phases = pipeline._run_phases

    async def run(state: ResolveState, **kwargs) -> RegionResult:
        if state.pool == "un_system":
            raise error
        return dataclasses.replace(await run_phases(state, **kwargs), **ours)

    monkeypatch.setattr(pipeline, "_run_phases", run)


def _part_answers(result: RegionResult) -> tuple[NoDataPart, dict]:
    """`_answer_of` a part without data."""
    part, projected = _answer_of(result)
    assert isinstance(part, NoDataPart)
    return part, projected


@pytest.mark.parametrize(
    ("un_pass", "reason", "unfinished", "outcome"),
    [
        pytest.param(TimeoutError(), "timed_out", True, "error:TimeoutError", id="cut"),
        pytest.param(
            GraphInfraError("UN deployment unavailable", upstream_status=503),
            "timed_out",
            True,
            "error:GraphInfraError",
            id="failed",
        ),
        pytest.param(
            GraphInfraError("the front door refused the read", upstream_status=403),
            "no_observations",
            False,
            "error:GraphInfraError",
            id="refused",
        ),
        pytest.param(
            GraphCapExceededError("too many bytes", cap_kind="bytes", cap=1, observed=2),
            "no_observations",
            False,
            "error:GraphCapExceededError",
            id="over-the-cap",
        ),
        pytest.param(
            "pool_refused", "no_observations", False, "skipped:un_unavailable", id="pool-refused"
        ),
        pytest.param("pool_lost", "timed_out", True, "skipped:un_unavailable", id="pool-lost"),
        pytest.param(
            "merged_pool_lost", "timed_out", True, "skipped:un_unavailable", id="merged-pool-lost"
        ),
        pytest.param("no_time", "timed_out", True, "skipped:", id="no-time"),
        pytest.param(
            "cut_after_a_question", "role_not_resolved", True, "error:TimeoutError", id="asks"
        ),
        pytest.param(
            "found_nothing", "no_observations", False, "ran:no_data/", id="ran-and-found-nothing"
        ),
        pytest.param(
            "not_applicable", "entity_not_resolved", False, "skipped:entity", id="not-applicable"
        ),
        pytest.param(
            RuntimeError("a bug"), "no_observations", False, "error:RuntimeError", id="defect"
        ),
    ],
)
def test_a_part_without_data_says_so_only_once_the_un_pass_has_finished(
    monkeypatch, caplog, search_settings, un_pass, reason, unfinished, outcome
) -> None:
    """Our pass finds no data at Kenya. Where the UN pass that could have filled the gap was
    cut, failed upstream, lost its pool or had no time left, the part refuses `timed_out`,
    which `/v2` answers with the action `retry`, claims nothing about our reading or another
    dataset, and is degraded, so no cache stores it. A refusal of ours that asks which side
    Kenya is on keeps its reason and is marked in the same way. A failure the same words meet
    each time, a front-door refusal or a size cap, keeps our reason beside its warning, and the
    refusal says nothing of other datasets. Nor does it beside a defect, which keeps our reason
    and which no cache stores. A pass that ran and found nothing and one that could not have
    helped keep our reason."""
    entities, deadline = ("Kenya",), None
    if isinstance(un_pass, Exception):
        _failing_un_pass(monkeypatch, un_pass)
    if un_pass == "cut_after_a_question":
        _failing_un_pass(
            monkeypatch,
            TimeoutError(),
            no_data_reason="role_not_resolved",
            flagged_match=None,
            gate=None,
            unresolved_entity_names=("Kenya",),
            untold_groups=(("Kenya",),),
            untold_labels=("Kenya",),
        )
    if un_pass == "merged_pool_lost":
        search_settings(un_on_first_menu=True)
        graph = _graph(ours=((OURS, 0.68),), un=None)
    elif un_pass in ("pool_lost", "not_applicable"):
        graph = _graph(un=None)
    elif un_pass == "pool_refused":
        graph = _graph(un=UN_REFUSED)
    else:
        graph = _graph(data=() if un_pass == "found_nothing" else (_UN,))
    if un_pass == "not_applicable":
        entities = ("Nowhere",)
    if un_pass == "no_time":
        deadline = time.monotonic() + pipeline._UN_PASS_RESERVE_S - 0.5
    llm = ElectLLM(states_words=True)

    with (
        caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"),
        recording_degraded_reads() as lost,
    ):
        result = resolve(graph, llm=llm, entities=entities, deadline=deadline)
    part, projected = _part_answers(result)
    replaced = reason == "timed_out"
    defect = isinstance(un_pass, RuntimeError)
    refused = un_pass == "pool_refused" or (
        isinstance(un_pass, Exception) and not unfinished and not defect
    )

    assert (result.status, result.no_data_reason) == ("no_data", reason)
    assert f"un_pass={outcome}" in _gap_fill_line(caplog)
    assert result.degraded is unfinished
    assert ("un_system_unavailable" in _codes(result)) is (unfinished or refused)
    assert projected["refusal"]["code"] == refusal_code(part.no_data.model_dump(mode="json"))
    assert (projected["refusal"]["action"] == "retry") is replaced
    assert projected.get("partial", False) is unfinished
    if replaced:
        assert part.no_data.flagged_match is None and part.no_data.elected_count is None
        assert part.no_data.message != NO_DATA_PHRASES["timed_out"]
    if unfinished or refused or defect:
        assert "No other dataset serves this." not in projected["refusal"]["detail"]
    if un_pass == "no_time":
        assert not any(_named(llm, _UN))
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert bool(errors) is defect
    assert lost.storable is not defect


@pytest.mark.parametrize(
    ("reason", "offer", "later_years", "kept"),
    [
        ("role_not_resolved", {"untold_groups": (("Kenya",),)}, False, True),
        ("unit_not_resolved", {"unit_alternatives": (object(),)}, False, True),
        ("denominator_not_available", {"held_instead": object()}, False, True),
        ("no_observations", {"alternate_match": object()}, False, True),
        ("no_observations", {"nearest_real": (object(),)}, False, True),
        ("no_observations", {"window_gap_fact": object()}, False, True),
        ("no_observations", {"window_gap_fact": object()}, True, False),
        ("qualifier_not_bound", {"flagged_match": (object(),)}, False, True),
        ("no_observations", {"flagged_match": (object(),)}, False, False),
        ("no_matching_slice", {"flagged_match": (object(),)}, False, False),
        ("variable_not_resolved", {}, False, False),
    ],
)
def test_a_refusal_the_reader_can_act_on_stands_after_an_unfinished_un_pass(
    reason, offer, later_years, kept
) -> None:
    """A refusal that offers a choice, a reading with data or a matched series keeps its reason.
    One with a series that has no data, or with nothing, answers `timed_out`, and so does one
    that offers only the series' other years where the unfinished pass had the years asked."""
    ours = dataclasses.replace(_gap_result("no_data", reason=reason), **offer)
    answer = unfinished_search_result(ours, later_years=later_years)
    assert answer.no_data_reason == (reason if kept else "timed_out")
    assert answer.degraded


@pytest.mark.parametrize(
    "error",
    [pytest.param(UpstreamVersionChangedError("rate table moved"), id="rate_table_moved")],
)
def test_a_un_pass_refusing_the_request_propagates(monkeypatch, error) -> None:
    """A refusal of the whole request on every door raised in the UN pass reaches the
    caller in place of our `no_data`."""
    _failing_un_pass(monkeypatch, error)

    with pytest.raises(type(error)):
        resolve(_graph())


def _gap_result(
    status: str,
    *,
    reason: str = "no_observations",
    unevaluated: bool = False,
    alternate: Spec | None = None,
    usage: int = 0,
) -> RegionResult:
    warnings = (
        (Warning(code="alternates_unevaluated", severity="warn", message="-"),)
        if unevaluated
        else ()
    )
    return RegionResult(
        variable_text=QUERY,
        status=status,
        specs=(),
        no_data_reason=reason if status == "no_data" else None,
        warnings=warnings,
        timing_by_step={},
        alternate_match=alternate,
        llm_usage={"input_tokens": usage, "output_tokens": usage, "cached_tokens": 0},
    )


def _fill(
    ours: RegionResult,
    un: RegionResult | Exception,
    *,
    ours_doubted: bool = False,
    un_doubted: bool = False,
    party_words_off: bool = True,
    elected: ShapeDraft | None = None,
    missed: str | None = None,
    merged: bool = False,
    seated: bool = True,
    trailing: dict[str, bool] | None = None,
    un_score: float | None = None,
    un_elected: bool | None = None,
) -> tuple[RegionResult, list[ShapeDraft] | None]:
    """`pipeline._fill_gap` over our pass's `ours`, elected on `elected`, with a UN pass
    that returns `un`, or raises it, and the shapes the UN pass ran over, None when it did
    not run.
    `ours_doubted` and `un_doubted` say each pass's binder rated "none of the shapes"
    first (`BindResult.none_first`), `missed` is why the UN leg's pool is missing, and
    `merged` puts the UN pool on our pass's menu (`ResolveState.un_pool`), where its shape
    takes a seat when `seated` (`ResolveState.capped_shapes`). Given
    `trailing`, each pass's result holds a pending observations task, and `trailing` maps
    "ours" and "un" to whether `_fill_gap` cancelled it. `un_score` is the measured
    score of the shape the UN pass elects; it elects one when `un_elected`, which defaults
    to whether `un_score` is given."""
    ran: list[list[ShapeDraft]] = []

    async def fill() -> RegionResult:
        nonlocal ours, un
        tasks: dict[str, asyncio.Task[None]] = {}
        if trailing is not None:
            tasks = {side: asyncio.create_task(asyncio.sleep(60)) for side in ("ours", "un")}
            ours = dataclasses.replace(ours, observations_task=tasks["ours"])
            un = dataclasses.replace(un, observations_task=tasks["un"])

        async def shapes() -> UnPool:
            if missed is not None:
                return UnPool(shapes=[], missed=missed)
            return UnPool(shapes=[_shape(_UN, population_type=_UN, pool="un_system")])

        merged_shape = _shape(_UN, population_type=_UN, pool="un_system")
        first = SimpleNamespace(
            shape_draft=elected,
            capped_shapes=[merged_shape] if merged and seated else [],
            scope=None,
            source_code=None,
            scope_settled=False,
            rcl=None,
            variable_index=0,
            bind_result=None,
            bind_decision=SimpleNamespace(none_first=ours_doubted),
            party_words_off=party_words_off,
            un_leg=UnLeg(task=asyncio.create_task(shapes()), ends=time.monotonic() + 1),
            un_pool=UnPool(shapes=[merged_shape]) if merged else None,
        )
        un_state = SimpleNamespace(
            rcl=None,
            shapes_found=[],
            shape_draft=(
                SimpleNamespace(measured_score=un_score)
                if (un_score is not None if un_elected is None else un_elected)
                else None
            ),
            bind_decision=SimpleNamespace(none_first=un_doubted),
        )

        async def run(state: SimpleNamespace, **_kwargs) -> RegionResult:
            ran.append(state.shapes_found)
            if isinstance(un, Exception):
                raise un
            return un

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pipeline, "_run_phases", run)
            result = await pipeline._fill_gap(
                ours,
                first=cast(ResolveState, first),
                deadline=None,
                un_state=lambda _bound: cast(ResolveState, un_state),
            )
        if trailing is not None:
            trailing.update({side: task.cancelled() for side, task in tasks.items()})
        return result

    result = asyncio.run(fill())
    return result, ran[0] if ran else None


def test_a_gap_filled_answer_states_an_alternate_either_pass_left_unevaluated() -> None:
    """A pass that left an alternate unevaluated states `alternates_unevaluated`; the
    answer that stands carries it from whichever pass left it, so it stays out of the
    cache."""
    filled, _ = _fill(_gap_result("no_data", unevaluated=True), _gap_result("definite"))
    kept, _ = _fill(_gap_result("no_data"), _gap_result("no_data", unevaluated=True))

    assert filled.status == "definite" and filled.alternates_left_out
    assert kept.status == "no_data" and kept.alternates_left_out


@pytest.mark.parametrize(
    ("un", "matched"),
    [
        pytest.param(
            _gap_result("no_data", reason="variable_not_resolved"),
            False,
            id="un-elected-and-refused",
        ),
        pytest.param(
            dataclasses.replace(
                _gap_result("no_data", reason="variable_not_resolved"), no_measure_matched=True
            ),
            True,
            id="both-declined",
        ),
        pytest.param(
            dataclasses.replace(
                _gap_result("no_data", reason="variable_not_resolved"),
                elected_measure_unnamed=True,
            ),
            True,
            id="un-elected-a-measure-the-words-do-not-name",
        ),
        pytest.param(RuntimeError("the UN pass broke"), False, id="un-raises"),
    ],
)
def test_no_measure_matched_only_where_neither_pass_found_one(
    un: RegionResult | Exception, matched: bool
) -> None:
    """Our pass's binder declined every shape. The answer's words name no measure only
    where the UN pass found none they name either, declining every shape or electing one
    the words do not name. A UN pass that elected a named shape and refused it, or one
    that did not finish, leaves the measure open, whichever refusal stands."""
    ours = dataclasses.replace(
        _gap_result("no_data", reason="variable_not_resolved"), no_measure_matched=True
    )

    chosen, ran = _fill(ours, un)

    assert ran is not None
    assert chosen.status == "no_data"
    assert (chosen.no_measure_matched or chosen.elected_measure_unnamed) is matched


@pytest.mark.parametrize("ours_offers", [False, True], ids=["ours_bare", "ours_offers"])
def test_a_un_refusal_offering_an_alternate_stands_over_a_bare_refusal_of_ours(
    ours_offers: bool,
) -> None:
    """ "measles immunization coverage in Pakistan": our pass's measure has no data at
    Pakistan and nominates nothing; the UN pass's pick has none either, and its nominee,
    with data, rides on its refusal. That refusal stands, carrying both passes' model usage
    and an alternate our pass left unevaluated. A refusal of ours that offers its own
    alternate stands."""
    un_alternate = cast(Spec, object())
    our_alternate = cast(Spec, object()) if ours_offers else None
    ours = _gap_result("no_data", unevaluated=True, alternate=our_alternate, usage=1)
    un = _gap_result("no_data", alternate=un_alternate, usage=2)

    chosen, _ = _fill(ours, un)

    assert chosen.alternate_match is (our_alternate if ours_offers else un_alternate)
    assert chosen.alternates_left_out
    assert chosen.llm_usage == {"input_tokens": 3, "output_tokens": 3, "cached_tokens": 0}


@pytest.mark.parametrize(
    ("ours", "un", "ours_doubted", "un_doubted", "party_words_off", "replaced"),
    [
        # "refugee population in Turkey" on Jev: our Person count is elected though Jev
        # rates "none of the shapes" above it; the UN pass answers with refugees by host
        # country, whose own election Jev does not doubt.
        ("definite", "definite", True, False, True, True),
        ("candidates", "candidates", True, False, True, True),
        # Both binders doubt their picks, so the UN answer has no better claim.
        ("definite", "definite", True, True, True, False),
        # A UN refusal, even one offering an alternate, leaves our answer standing.
        ("definite", "no_data", True, False, True, False),
        # An answer its binder does not doubt never waits for the UN leg.
        ("definite", "definite", False, False, True, None),
        # On the resolution with party words a UN answer could bind no party.
        ("definite", "definite", True, False, False, None),
    ],
    ids=[
        "doubted-replaced",
        "doubted-candidates-replaced",
        "both-doubted",
        "un-refuses",
        "undoubted",
        "party-words",
    ],
)
def test_a_doubted_answer_of_ours_gives_way_to_an_undoubted_un_answer(
    caplog: pytest.LogCaptureFixture,
    ours: str,
    un: str,
    ours_doubted: bool,
    un_doubted: bool,
    party_words_off: bool,
    replaced: bool | None,
) -> None:
    """An answer of ours whose binder rated "none of the shapes" above its pick
    (`BindResult.none_first`) runs the UN pass, and the UN answer replaces it when it is
    `definite` or `candidates` and its own binder did not doubt it. `replaced` None marks
    an answer the UN pass never ran for."""
    ours_result = _gap_result(ours, usage=1)
    un_result = _gap_result(un, alternate=cast(Spec, object()), usage=2)

    with caplog.at_level(logging.INFO, logger=pipeline.__name__):
        chosen, ran = _fill(
            ours_result,
            un_result,
            ours_doubted=ours_doubted,
            un_doubted=un_doubted,
            party_words_off=party_words_off,
        )

    if replaced is None:
        assert ran is None and chosen is ours_result
        assert "un_pass=skipped:answered" in _gap_fill_line(caplog)
        return
    assert ran is not None
    assert chosen.status == (un if replaced else ours)
    assert (chosen.alternate_match is un_result.alternate_match) == replaced
    assert chosen.llm_usage == {"input_tokens": 3, "output_tokens": 3, "cached_tokens": 0}
    assert _gap_fill_line(caplog).endswith(" doubted=true")


def test_a_doubted_answer_excludes_its_own_series_from_the_un_pool() -> None:
    """Our pass can elect a UN series it recalls under a superseded variable, and the UN
    pass would elect it again and replace our answer with itself, so a doubted answer's
    elected series leaves the UN pool."""
    elected = _shape(_UN, population_type=_UN, pool="ours")
    ours = _gap_result("definite")

    chosen, ran = _fill(ours, _gap_result("definite"), ours_doubted=True, elected=elected)
    kept, ran_undoubted = _fill(ours, _gap_result("definite"), elected=elected)

    assert ran is None and chosen is ours
    assert ran_undoubted is None and kept is ours


def _doubting(monkeypatch: pytest.MonkeyPatch, *pools: Pool) -> None:
    """The binder rates "none of the shapes" above its pick on each of `pools`."""
    bind = GeminiBinder.bind

    async def doubted(self, request, *, llm):
        result, usage = await bind(self, request, llm=llm)
        return dataclasses.replace(result, none_first=request.pool in pools), usage

    monkeypatch.setattr(GeminiBinder, "bind", doubted)


def _answer_of(result: RegionResult) -> tuple[Part, dict]:
    """The part `/api` serves for `result`, and the one `/v2` projects from it."""
    response = assemble_region(
        result, extra_warnings=[], start_ms=0, engine_build="test", max_candidates=5
    )
    (part,) = response.parts
    context = projection_context(release="r", as_of=date(2026, 1, 1), question=QUERY)
    (projected,) = project(response, context=context)["parts"]
    return part, projected


_CLOSEST = (
    "You asked for literacy rate. This shows youth literacy rate, the closest measure the data "
    "holds."
)


@pytest.mark.parametrize(
    ("doubting", "data", "answers", "said"),
    [
        pytest.param(("ours", "un_system"), (OURS, _UN), OURS, None, id="ours-named-so"),
        # Ours has no data, so the UN answer stands, as doubted as ours.
        pytest.param(("ours", "un_system"), (_UN,), _UN, _CLOSEST, id="ours-empty"),
        pytest.param(("un_system",), (_UN,), _UN, None, id="ours-empty-and-sure"),
        pytest.param((), (OURS, _UN), OURS, None, id="neither"),
    ],
)
def test_an_answer_both_binders_doubt_is_the_closest_match(
    monkeypatch, doubting: tuple[Pool, ...], data: tuple[str, ...], answers: str, said: str | None
) -> None:
    """The youth rate's name has the question's words, so no words tell the two apart. A measure
    named as the question names it is the one asked for, whatever the binders say. The search
    finished, so the answer is not partial."""
    _doubting(monkeypatch, *doubting)

    youth = sv_node(_UN, meas_prop="youthLiteracyRate")
    graph = _graph(data=data, nodes={**NODES, _UN: youth})

    result = resolve(graph, llm=ElectLLM())
    part, projected = _answer_of(result)

    assert part.status == "definite" and elected_stat_vars(result) == [answers]
    closest = [d.text for d in part.departures if d.code == "closest_match"]
    assert closest == ([said] if said else [])
    assert [d["code"] for d in projected.get("departures", ())].count("closest_match") == len(
        closest
    )
    assert "partial" not in projected


@pytest.mark.parametrize(("measure", "marked"), [("youthLiteracyRate", True), (None, False)])
def test_two_readings_both_binders_doubt_are_the_closest_measures(
    monkeypatch, measure: str | None, marked: bool
) -> None:
    """A set of candidates has no one measure to name, so its departure speaks of them all. One
    that offers the measure asked for beside another states none."""
    _doubting(monkeypatch, "ours", "un_system")
    adults = "Share_Adult_Literate"
    nodes = {**NODES, adults: sv_node(adults, meas_prop="adultLiteracyRate")}
    if measure is not None:
        nodes[OURS] = sv_node(OURS, meas_prop=measure)
    graph = _graph(ours=((OURS, 0.9), (adults, 0.9)), data=(OURS, adults, _UN), nodes=nodes)

    result = resolve(graph, llm=ElectLLM(OURS, nominate=(adults,)))
    part, _ = _answer_of(result)

    assert part.status == "candidates"
    closest = [(d.asked, d.shown) for d in part.departures if d.code == "closest_match"]
    assert closest == [(QUERY, None)] * marked


@pytest.mark.parametrize(
    ("un_pass", "doubted", "partial", "on_first_menu"),
    [
        pytest.param(TimeoutError(), True, True, False, id="cut"),
        pytest.param(GraphInfraError("-", upstream_status=503), True, True, False, id="failed"),
        pytest.param(GraphInfraError("-", upstream_status=429), True, True, False, id="throttled"),
        pytest.param(GraphInfraError("-", upstream_status=403), True, False, False, id="refused"),
        pytest.param(None, True, True, False, id="pool-lost"),
        pytest.param(None, True, True, True, id="pool-lost-to-our-menu"),
        pytest.param(TimeoutError(), False, False, False, id="undoubted"),
    ],
)
def test_a_doubted_answer_whose_un_pass_was_cut_is_partial(
    monkeypatch, search_settings, un_pass: Exception | None, doubted, partial, on_first_menu
) -> None:
    """The UN pass might have replaced the answer, so `/v2` marks it `partial` beside its
    warning where the cause may pass. It is not the closest match: the UN binder was not
    heard. `/api` keeps the warning alone."""
    if doubted:
        _doubting(monkeypatch, "ours")
    if un_pass is not None:
        _failing_un_pass(monkeypatch, un_pass)
    search_settings(un_on_first_menu=on_first_menu)
    ours = {"ours": ((OURS, 0.68),)} if on_first_menu else {}
    graph = (
        _graph(data=(OURS, _UN)) if un_pass is not None else _graph(data=(OURS,), un=None, **ours)
    )

    result = resolve(graph, llm=ElectLLM())
    part, projected = _answer_of(result)

    assert part.status == "definite" and elected_stat_vars(result) == [OURS]
    assert ("un_system_unavailable" in _codes(result)) is doubted
    assert projected.get("partial", False) is partial
    assert "search_unfinished" not in part.model_dump(mode="json")
    assert not any(d.code == "closest_match" for d in part.departures)


def test_a_doubted_answer_whose_un_leg_missed_states_it() -> None:
    """A doubted answer the UN pass could have replaced, whose UN leg failed or was late,
    carries `un_system_unavailable`, which keeps it out of the response cache; an
    undoubted answer does not."""
    ours = _gap_result("definite")

    doubted, _ = _fill(ours, _gap_result("definite"), ours_doubted=True, missed="late")
    undoubted, _ = _fill(ours, _gap_result("definite"), missed="late")

    assert "un_system_unavailable" in _codes(doubted)
    assert "un_system_unavailable" not in _codes(undoubted)


@pytest.mark.parametrize(
    ("ours_reason", "un_reason", "un_elected", "un_score", "un_stands"),
    [
        # "government debt as a share of GDP in Japan": our menu matches nothing, and the
        # UN pass matches the IMF series and finds no Japan values.
        ("variable_not_resolved", "no_observations", True, 0.9, True),
        # "measles incidence rate Kenya": the UN pass matches a burden-of-disease rate only
        # weakly, which says no more than ours matching nothing.
        ("variable_not_resolved", "no_observations", True, 0.7, False),
        # A UN pass that elected no shape, or one with no measured score, matched nothing
        # it can show, whatever its reason.
        ("variable_not_resolved", "no_observations", False, None, False),
        ("variable_not_resolved", "denominator_not_available", False, None, False),
        ("variable_not_resolved", "no_observations", True, None, False),
        ("variable_not_resolved", "variable_not_resolved", True, 0.9, False),
        # Between two refusals that both matched a measure ours stands: D6's
        # '"climate" is not a distinction this data records' over a UN series with no data.
        ("qualifier_not_bound", "no_observations", True, 0.9, False),
        ("no_observations", "qualifier_not_bound", True, 0.9, False),
        # The UN pass mints these on its elected shape's places, so it matched a variable,
        # though `NO_DATA_RESOLUTION_ORDER` ranks both before `variable_not_resolved`.
        ("variable_not_resolved", "entity_set_too_large", True, 0.9, True),
        ("variable_not_resolved", "entity_role_not_admitted", True, 0.9, True),
    ],
)
def test_a_un_refusal_on_a_matched_variable_stands_over_ours_matching_none(
    ours_reason: str, un_reason: str, un_elected: bool, un_score: float | None, un_stands: bool
) -> None:
    """Of two refusals, the UN pass's stands when ours matched no variable and the UN pass
    elected a shape whose measured score is present and not weak
    (`_representative_score_is_weak`), since its reason says what the data lacks."""
    ours = _gap_result("no_data", reason=ours_reason)
    un = _gap_result("no_data", reason=un_reason)

    chosen, _ = _fill(ours, un, un_score=un_score, un_elected=un_elected)

    assert chosen.no_data_reason == (un_reason if un_stands else ours_reason)


def test_a_un_refusal_before_election_leaves_ours_matching_none(caplog) -> None:
    """Our pass recalls nothing for "literacy rate", and the UN pass's one series counts
    people, so it refuses ``denominator_not_available`` with no shape elected. That says no
    more about the data than ours matching nothing, so ours stands."""
    nodes = {**NODES, _UN: sv_node(_UN, population_type=_UN, meas_prop="count")}
    graph = _graph(ours=(), un=((_UN, 0.7),), data=(_UN,), nodes=nodes)

    with caplog.at_level(logging.INFO, logger=pipeline.__name__):
        result = resolve(graph, llm=ElectLLM(ask_without=True))

    assert "un_pass=ran:no_data/denominator_not_available " in _gap_fill_line(caplog)
    assert (result.status, result.no_data_reason) == ("no_data", "variable_not_resolved")


@pytest.mark.parametrize(
    ("ours", "un", "ours_doubted", "un_doubted", "dropped"),
    [
        # Our doubted answer gives way to the UN answer.
        ("definite", "definite", True, False, "ours"),
        # Both binders doubt, so the UN answer is dropped.
        ("definite", "definite", True, True, "un"),
        ("no_data", "definite", False, False, "ours"),
    ],
    ids=["ours-replaced", "both-doubted", "gap-filled"],
)
def test_the_dropped_answer_of_a_gap_fill_cancels_its_trailing_tasks(
    ours: str, un: str, ours_doubted: bool, un_doubted: bool, dropped: str
) -> None:
    """Both passes stream their trailing reads, and the answer that does not stand names a
    Spec the response never shows, so its reads are cancelled and the standing one's run."""
    trailing: dict[str, bool] = {}

    _fill(
        _gap_result(ours),
        _gap_result(un),
        ours_doubted=ours_doubted,
        un_doubted=un_doubted,
        trailing=trailing,
    )

    assert trailing == {"ours": dropped == "ours", "un": dropped == "un"}


@pytest.mark.parametrize("seated", [True, False], ids=["seated", "unseated"])
def test_a_doubted_answer_on_a_merged_menu_runs_the_un_pass_over_its_unseated_shapes(
    caplog: pytest.LogCaptureFixture, seated: bool
) -> None:
    """A menu that seated the UN pool merged onto it already offered the binder the UN
    shapes it rated "none" above, so a UN pass would elect again among them. A UN shape our
    shapes kept off the menu reached no binder, so the UN pass runs over it. A merged
    `no_data` part runs the UN pass over the whole pool either way."""
    ours = _gap_result("definite")

    with caplog.at_level(logging.INFO, logger=pipeline.__name__):
        chosen, ran = _fill(
            ours, _gap_result("definite"), ours_doubted=True, merged=True, seated=seated
        )
    _, refused_ran = _fill(
        _gap_result("no_data"), _gap_result("definite"), merged=True, seated=seated
    )

    if seated:
        assert ran is None and chosen is ours
        assert "un_pass=skipped:merged " in _gap_fill_line(caplog)
    else:
        assert [shape.shape_id for shape in ran or ()] == [_UN]
        assert chosen.status == "definite" and chosen is not ours
    assert [shape.shape_id for shape in refused_ran or ()] == [_UN]


def _shape(dcid: str, *, population_type: str, pool: Pool) -> ShapeDraft:
    return ShapeDraft(
        shape_id=dcid,
        label=dcid,
        pop_type_dcid=population_type,
        meas_prop_dcid="value",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        sv_arc_facts={dcid: {}},
        pool=pool,
    )


# -- "Current health expenditure as share of GDP", Kenya --

_HEALTH_QUERY = "Current health expenditure as share of GDP"
_EDUCATION_SHARE = "worldBank/SE_XPD_TOTL_GD_ZS"
_MILITARY_SHARE = "worldBank/MS_MIL_XPND_GD_ZS"
_WHO_HEALTH_SHARE = "undata/who/GHED_SH.HE_CATEGORY--CHE__REF_EXP_CAT--GDP"
_HEALTH = QualifierMatch(
    code_system="expenditureType",
    code_dcid="HealthcareExpenditure",
    label="Healthcare expenditure",
    source="label",
    matched_text="health expenditure",
)


def _health_graph() -> FakeGraph:
    """Our education share of GDP holds `expenditureType`; our military spending share of
    GDP holds no slot; WHO's current health expenditure share states no denominator. All
    three have data at Kenya."""
    nodes = {
        KEN: {"label": "Kenya", "type": "Country"},
        _GDP: sv_node(_GDP, population_type="EconomicActivity", meas_prop="amount"),
        _EDUCATION_SHARE: sv_node(
            _EDUCATION_SHARE,
            population_type="EconomicActivity",
            meas_prop="amount",
            constraints={"expenditureType": "EducationExpenditure"},
            denominator=_GDP,
        ),
        _MILITARY_SHARE: sv_node(
            _MILITARY_SHARE,
            population_type="MilitaryExpenditure",
            meas_prop="amount",
            denominator=_GDP,
        ),
        _WHO_HEALTH_SHARE: sv_node(
            _WHO_HEALTH_SHARE,
            population_type="undata/who/GHED_SH",
            meas_prop="value",
        ),
    }
    nodes[_GDP]["arcs"]["name"] = {"nodes": [{"value": "Nominal GDP"}]}
    return FakeGraph(
        nodes=nodes,
        obs={
            f"{dcid}|{KEN}": [FACET]
            for dcid in (_EDUCATION_SHARE, _MILITARY_SHARE, _WHO_HEALTH_SHARE)
        },
        detect={_HEALTH_QUERY: leg((_EDUCATION_SHARE, 0.82), (_MILITARY_SHARE, 0.74))},
        un_detect={_HEALTH_QUERY: leg((_WHO_HEALTH_SHARE, 0.81))},
        resolve={"Kenya": KEN},
    )


def test_current_health_expenditure_share_of_gdp_elects_who_on_the_un_pass(caplog) -> None:
    """The education share cannot bind HealthcareExpenditure, so it is refused, and the
    model asks rather than elect military spending for health spending, so our pass ends
    no_data. The model elects WHO's series on the UN pass, the part posting GDP as the base;
    WHO's series states no denominator, so the answer warns that GDP, in the question's own
    words, is unverified."""
    llm = ElectLLM(_WHO_HEALTH_SHARE, ask_without=True)
    sidecar = CodedQualifier(
        phrase="health expenditure",
        spans=(),
        matches=(_HEALTH,),
    )

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(
            _health_graph(),
            query=_HEALTH_QUERY,
            llm=llm,
            qualifiers=(sidecar,),
            posted_quantity=ParsedQuantity(form="share", base="GDP"),
        )

    ours, un = llm.prompts
    assert _EDUCATION_SHARE not in ours.split("NOT ELECTABLE")[0]
    assert _WHO_HEALTH_SHARE in un
    assert result.status == "definite"
    assert elected_stat_vars(result) == [_WHO_HEALTH_SHARE]
    (warning,) = [w for w in result.warnings if w.code == "denominator_unverified"]
    assert 'whether it divides by "GDP"' in warning.message
    # The UN pass's answer stands, and the line still records that our bind asked.
    assert _gap_fill_line(caplog).endswith(" bind_asked=true un_merged=false doubted=false")


class _RejectWordsLLM(ElectLLM):
    """`_ElectLLM` whose stated-words read rates every word not stated, counting its
    calls."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.word_calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            self.word_calls += 1
            return StatedWordsOutput(
                words=[StatedWord(index=i, stated=False) for i in range(20)]
            ), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


def _with_name(node: dict, name: str) -> dict:
    node["label"] = name
    node["arcs"]["name"] = {"nodes": [{"value": name}]}
    return node


@pytest.mark.parametrize("held", [False, True], ids=["recalled", "held-family"])
@pytest.mark.parametrize("kind", ["absent", "unbound"])
def test_a_member_the_answer_excludes_reads_no_word_of_the_variable(
    search_settings, bind_catalogue, kind, held
):
    """ "refugee population" over a family holding the total and a refugee member, scored
    first, answers the total under an absent or open refugee-status binding. The refugee
    member's name reads no word of an answer that excludes it, so the binder rates
    "refugee" on the total and the part refuses on it. On a family the catalogue holds,
    recall finds the refugee member alone, and the total it does not recall still decides
    what the answer serves."""
    search_settings(qualifier_coverage="refuse")
    total, refugees = "Count_Person", "Count_Person_UNHCR"
    query = "refugee population"
    nodes = {
        KEN: {"label": "Kenya", "type": "Country"},
        "refugeeStatus": {"label": "Mandate status"},
        "UNHCRMandate": {"label": "Under UNHCR mandate"},
        total: _with_name(sv_node(total, meas_prop="count"), "Total population"),
        refugees: _with_name(
            sv_node(refugees, meas_prop="count", constraints={"refugeeStatus": "UNHCRMandate"}),
            "Refugee population",
        ),
    }
    if held:
        family = {dcid: nodes[dcid]["arcs"] for dcid in (total, refugees)}
        bind_catalogue(
            restrictive_catalogue(
                provenances=[provenance_row("dc/base/UNHCR", BASE)],
                base_variables={dcid: (["dc/base/UNHCR"], []) for dcid in family},
                arcs=build_arc_tables(dfo={}, base=family, schema={}),
            )
        )
    llm = _RejectWordsLLM(
        bindings=(SlotBindingDraft(axis="how", property_dcid="refugeeStatus", kind=kind),)
    )
    recalled = ((refugees, 0.95),) if held else ((refugees, 0.95), (total, 0.9))
    graph = _graph(ours=recalled, un=(), data=(total,), query=query, nodes=nodes)

    result = resolve(graph, query=query, llm=llm)

    assert (result.status, result.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert llm.word_calls == 1


@pytest.mark.parametrize("query", ["people in urban households", "urban population"])
def test_a_count_of_households_reads_no_noun_for_people(search_settings, query):
    """A noun for people is read only on a count of persons, so on a count of urban
    households the binder rates it, and the part refuses on the rating."""
    search_settings(qualifier_coverage="refuse")
    dcid = "Count_Household_Urban"
    node = sv_node(
        dcid, population_type="Household", meas_prop="count", constraints={"location": "Urban"}
    )
    nodes = {
        KEN: {"label": "Kenya", "type": "Country"},
        dcid: _with_name(node, "Urban households"),
        "location": {"label": "Location"},
        "Urban": {"label": "Urban"},
    }
    llm = _RejectWordsLLM()

    result = resolve(
        _graph(ours=((dcid, 0.9),), un=(), data=(dcid,), query=query, nodes=nodes),
        query=query,
        llm=llm,
    )

    assert (result.status, result.no_data_reason) == ("no_data", "qualifier_not_bound")
    assert llm.word_calls == 1
