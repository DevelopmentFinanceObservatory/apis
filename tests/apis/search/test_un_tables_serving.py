"""Search reads a UN candidate's facts from the catalogue's UN tables, sending the UN deployment
nothing.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from concurrent.futures import wait
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.families.series.facts import read_constraints, read_five_tuple
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.parts.warning_codes import PLACE_SCOPE_DEFAULTED
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import DetectedSV, DetectLegs, admit_legs
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.materialise_bridge import FACET_PROBE_MAX_PAIRS_PER_POST
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.materialise.standard_members import (
    AdmittedStandardMembers,
    Candidates,
    admit_standard_members,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO, UN_SYSTEM
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc, UnVariable
from dfo_data_tools.indexes.statvar_members.digest import member_digest
from dfo_data_tools.materialise.reads import default_presence, place_scope
from search.engine.region import availability, candidate_collapse, phase_place_materialise
from search.engine.region.candidate_grounding import _GroundedCandidates
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions, ResolveState
from tests.apis.search.support._alternate_replay import assert_stand_in_replays
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import walk_options
from tests.apis.search.support._replies import NO_RATING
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


_OURS_HOST = "ours.example.org"
_UN_HOST = "un.example.org"

_CRS = "provenance/OECDCreditorReportingSystem"
_WDI = "dc/base/WorldDevelopmentIndicators"
_BASE_MORTALITY = "Count_Death_Upto5Years_AsFractionOf_Count_BirthEvent_LiveBirth"
_BASE_SDG = "sdg/SH_DYN_MORT"

SERIES = "undata/who/SERIES-MORT_U5_RATE"
_HEADLINE = "undata/who/MORT_U5_RATE"
FEMALE = "undata/who/MORT_U5_RATE.SEX--F"
SEX = "undataSex"
_TOPIC = "undata/topic/who/MORT_U5_RATE"
_AID = "undata/who/ODA_1_3"
_NOT_IN_THE_BUILD = "undata/who/NOT_IN_THE_BUILD"


def _catalogue():
    """`_AID` is superseded by the CRS; `_BASE_SDG` has data only under an excluded provenance."""
    return restrictive_catalogue(
        provenances=[
            provenance_row(_CRS, DFO),
            provenance_row(_WDI, BASE),
            provenance_row("undata/p/WHO", UN_SYSTEM, segment="who"),
        ],
        base_variables={_BASE_MORTALITY: ([_WDI], [])},
        withheld_variables=[_BASE_SDG],
        un_mirror=un_mirror(
            {
                _HEADLINE: un_variable(SERIES, name="Under-five mortality rate"),
                FEMALE: un_variable(
                    SERIES,
                    name="Under-five mortality rate [Sex=Female]",
                    constraints={SEX: ("Sex", "undata/SEX-F", "Female")},
                ),
            },
            excluded={_AID: "undata/who/SERIES-ODA_1_3"},
            topics={_TOPIC: (_HEADLINE, FEMALE)},
            superseded_by=_CRS,
        ),
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def send(self: httpx.Client, request: httpx.Request, **_kwargs: object) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": {}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    return requests


@pytest.fixture
def client() -> LiveGraphClient:
    return LiveGraphClient(base=f"https://{_OURS_HOST}", un_base_url=f"https://{_UN_HOST}/core/api")


def test_deriving_un_candidates_sends_the_un_deployment_nothing(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    bind_catalogue(_catalogue())

    (shape,) = derive_shapes(
        confirmed_svs=[_TOPIC, _HEADLINE],
        graph=client,
        sv_scores={_TOPIC: 0.9, _HEADLINE: 0.8},
        sv_types={_TOPIC: "Topic", _HEADLINE: "StatisticalVariable"},
    )

    assert set(shape.sv_arc_facts or {}) == {_HEADLINE, FEMALE}
    assert SEX in {slot.property_dcid for slot in shape.slot_keys}
    assert shape.pop_type_name == f"{SERIES} name"
    assert [request.url.host for request in sent] == []


def test_a_series_members_arcs_come_from_the_tables_with_no_un_request(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    catalogue = _catalogue()
    bind_catalogue(catalogue)

    headline = client.node_arcs_batch([_HEADLINE])[_HEADLINE]
    series = read_five_tuple(headline or {}).population_type
    members = catalogue.un_series_members(series)
    arcs = client.node_arcs_batch(list(members))

    assert members == (_HEADLINE, FEMALE)
    assert read_constraints(headline or {}) == {}
    assert {prop for member in members for prop in read_constraints(arcs[member] or {})} == {SEX}
    assert sent == []


def test_a_un_shape_holds_the_variables_recall_found(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    """The shape stands for the whole series, so its taxonomy offers values of members recall did
    not find.
    """
    bind_catalogue(_catalogue())

    (shape,) = derive_shapes(confirmed_svs=[_HEADLINE], graph=client, sv_scores={_HEADLINE: 0.8})
    female = SlotBindingDraft(
        axis="how", property_dcid=SEX, kind="value", value_dcids=["undata/SEX-F"]
    )
    admitted = admit_standard_members(shape, [female], ())

    assert list(shape.sv_arc_facts or {}) == [_HEADLINE]
    assert shape.slot_taxonomy == {f"how:{SEX}": ["undata/SEX-F"]}
    assert shape.held_family is not None
    assert shape.held_family.population_type == SERIES
    assert isinstance(admitted, AdmittedStandardMembers)
    assert admitted.family.members == (FEMALE,)
    assert admitted.exact
    assert sent == []


@pytest.mark.parametrize("refused", [_AID, _NOT_IN_THE_BUILD, _BASE_SDG])
def test_recall_refuses_a_candidate_the_catalogue_does_not_serve_on_either_leg(
    refused: str,
) -> None:
    def scored(*dcids: str) -> tuple[DetectedSV, ...]:
        return tuple(DetectedSV(dcid=d, score=0.9, type_of=None, sentence=None) for d in dcids)

    legs = DetectLegs(ours=scored(refused, _BASE_MORTALITY), un=scored(refused, _HEADLINE))

    detection = admit_legs(legs, catalogue=_catalogue(), detect_k=80)

    assert [c.dcid for c in detection.candidates] == [_BASE_MORTALITY]
    assert [c.dcid for c in detection.un.result() or ()] == [_HEADLINE]


def _member_node(name: str, constraints: dict[str, str]) -> dict:
    arcs: dict = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": name}]},
        "populationType": {"nodes": [{"dcid": SERIES}]},
        "measuredProperty": {"nodes": [{"dcid": "value"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in constraints]},
        **{prop: {"nodes": [{"dcid": value}]} for prop, value in constraints.items()},
    }
    return {"label": name, "type": "StatisticalVariable", "arcs": arcs}


class _BindFemaleLLM:
    async def generate_structured(self, *, prompt, system, schema):
        female = SlotBindingDraft(
            axis="how", property_dcid=SEX, kind="value", value_dcids=["undata/SEX-F"]
        )
        return elected_reply(0, bindings=[female]), None


def test_a_question_naming_no_place_answers_a_held_member_at_its_default_scope(
    bind_catalogue,
) -> None:
    """Binding by sex answers from the by-sex member over its default scope, where the headline has
    no data, with no walk.
    """
    bind_catalogue(_catalogue())
    query = "female under-five mortality"
    graph = FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            SEX: {"label": "Sex"},
            "undata/SEX-F": {"label": "Female"},
            _HEADLINE: _member_node("Under-five mortality rate", {}),
            FEMALE: _member_node("Under-five mortality rate [Sex=Female]", {SEX: "undata/SEX-F"}),
        },
        obs={
            f"{FEMALE}|country/KEN": [{"earliestDate": "2015", "latestDate": "2020", "obsCount": 5}]
        },
        detect={query: {"svs": [_HEADLINE], "cosine_scores": [0.9]}},
        resolve={},
    )

    result = asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=[],
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindFemaleLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )

    (answer,) = result.specs
    assert [sv.ref.ref for sv in answer.resolved.members] == [FEMALE]
    assert "membership_unverified" not in {warning.code for warning in result.warnings}
    assert answer.resolved.stat_vars.served_count == 1
    assert answer.resolved.shape.member_digest == member_digest([FEMALE])


MALE = "undata/who/MORT_U5_RATE.SEX--M"


class _BindNothingLLM:
    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        return elected_reply(0), None


_Q5 = "undata/who/MORT_U5_RATE.WEALTH_QUANTILE--Q5"
WEALTH = "undataWealthQuantile"


TWO_BREAKDOWNS = {
    _Q5: ("Under-five mortality rate [Wealth quantile=Highest quintile]", WEALTH, "Q5"),
    FEMALE: ("Under-five mortality rate [Sex=Female]", SEX, "F"),
    MALE: ("Under-five mortality rate [Sex=Male]", SEX, "M"),
}


def two_breakdowns_graph(
    bind_catalogue,
    *,
    with_data: frozenset[str],
    members: Mapping[str, tuple[str, str, str]] = TWO_BREAKDOWNS,
) -> FakeGraph:
    """No member is the total: each asserts one slot."""
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(
                        SERIES,
                        name=name,
                        constraints={prop: (prop, f"undata/{prop}-{value}", value)},
                    )
                    for sv, (name, prop, value) in members.items()
                }
            ),
        )
    )
    query = "under-five mortality by wealth quintile"
    return FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            SEX: {"label": "Sex"},
            **{
                sv: _member_node(name, {prop: f"undata/{prop}-{value}"})
                for sv, (name, prop, value) in members.items()
            },
        },
        obs={
            f"{sv}|country/KEN": [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5}]
            for sv in with_data
        },
        detect={
            query: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.01 * i for i in range(len(members))],
            }
        },
        resolve={"Kenya": "country/KEN"},
    )


def resolve_two_breakdowns(
    graph: FakeGraph,
    *,
    query: str = "under-five mortality by wealth quintile",
    date_request: DateRequest | None = None,
):
    return asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=date_request,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindNothingLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )


def test_a_series_with_no_total_and_two_breakdowns_offers_each_as_a_candidate(
    bind_catalogue,
) -> None:
    """Each candidate's identity has its slot alone, so a mint of its definition serves exactly its
    members.
    """
    result = resolve_two_breakdowns(
        two_breakdowns_graph(bind_catalogue, with_data=frozenset(TWO_BREAKDOWNS))
    )

    assert result.status == "candidates"
    assert [
        (
            [slot.property for slot in spec.definition.identity.slots],
            [sv.ref.ref for sv in spec.resolved.members],
            spec.resolved.stat_vars.served_count,
            spec.resolved.basis,
        )
        for spec in result.specs
    ] == [([SEX], [FEMALE, MALE], 2, None), ([WEALTH], [_Q5], 1, "breakdown")]
    assert [spec.resolved.coverage.observation_count for spec in result.specs] == [10, 5]
    assert "family_total_absent" not in {warning.code for warning in result.warnings}


_URBAN_MEMBER = "undata/who/MORT_U5_RATE.RESIDENCE_AREA--U"


@pytest.mark.parametrize(
    ("max_candidates", "truncated"),
    [(3, False), (2, True)],
    ids=["every_breakdown_offered", "the_cap_cuts_a_breakdown"],
)
def test_a_cap_below_the_breakdown_count_truncates_the_candidates(
    bind_catalogue, monkeypatch: pytest.MonkeyPatch, max_candidates: int, truncated: bool
) -> None:
    monkeypatch.setattr(settings(), "max_candidates", max_candidates)
    members = {
        **TWO_BREAKDOWNS,
        _URBAN_MEMBER: ("Under-five mortality rate [Residence area=Urban]", RESIDENCE, "U"),
    }

    result = resolve_two_breakdowns(
        two_breakdowns_graph(bind_catalogue, with_data=frozenset(members), members=members)
    )

    assert result.status == "candidates"
    assert len(result.specs) == min(max_candidates, 3)
    assert result.candidate_budget_truncated is truncated


def _resolve_urban_in_2020(bind_catalogue, *, extra: bool, urban_recalled: bool):
    """`extra` adds four more breakdowns; only the urban member has 2020 data."""
    extras = {
        f"undata/who/MORT_U5_RATE.EXTRA--{i}": (
            f"Under-five mortality rate [Extra{i}=Group]",
            f"undataExtra{i}",
            "G",
        )
        for i in range(4)
    }
    members = {
        **TWO_BREAKDOWNS,
        **(extras if extra else {}),
        _URBAN_MEMBER: ("Under-five mortality rate [Residence area=Urban]", RESIDENCE, "U"),
    }
    query = "under-five mortality"
    graph = two_breakdowns_graph(bind_catalogue, with_data=frozenset(members), members=members)
    graph._obs[f"{_URBAN_MEMBER}|country/KEN"] = [
        {"earliestDate": "2020", "latestDate": "2020", "obsCount": 1}
    ]
    recalled = [sv for sv in members if urban_recalled or sv != _URBAN_MEMBER]
    graph._detect[query] = {
        "svs": recalled,
        "cosine_scores": [0.9 - 0.01 * i for i in range(len(recalled))],
    }
    return resolve_two_breakdowns(
        graph,
        query=query,
        date_request=DateRequest(window=TimeWindow(start_year=2020, end_year=2020), latest=False),
    )


@pytest.mark.parametrize("urban_recalled", [True, False], ids=["recalled", "held_only"])
@pytest.mark.parametrize("max_candidates", [2, 3, 6, 7])
def test_the_cap_keeps_the_breakdown_holding_data_in_the_years_asked_for(
    bind_catalogue, monkeypatch: pytest.MonkeyPatch, max_candidates: int, urban_recalled: bool
) -> None:
    """The cut keeps the breakdown with data in the year asked for, whether recall or only the
    tables have its member.
    """
    monkeypatch.setattr(settings(), "max_candidates", max_candidates)

    result = _resolve_urban_in_2020(
        bind_catalogue, extra=max_candidates >= 6, urban_recalled=urban_recalled
    )

    assert result.status != "no_data"
    assert _URBAN_MEMBER in {sv.ref.ref for spec in result.specs for sv in spec.resolved.members}


class _FailingFacets:
    def observation_facets_batch(self, *args, **kwargs):
        raise TimeoutError("the read timed out")


@pytest.mark.parametrize(
    ("max_candidates", "fails", "read", "urban_kept"),
    [
        (7, False, [], True),
        (2, False, [[_URBAN_MEMBER]], True),
        (2, True, [[_URBAN_MEMBER]], False),
    ],
    ids=["the_cap_cuts_nothing", "the_cap_cuts", "the_read_fails"],
)
def test_the_breakdown_read_runs_only_where_the_cap_cuts_and_fails_open(
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    max_candidates: int,
    fails: bool,
    read: list[list[str]],
    urban_kept: bool,
) -> None:
    """A failed read is noted as lost and the cut ranks on what recall returned."""
    monkeypatch.setattr(settings(), "max_candidates", max_candidates)
    reads: list[list[str]] = []

    def read_coverage(stat_vars, *, graph, **kwargs):
        reads.append(list(stat_vars))
        return availability.read_coverage(
            stat_vars, graph=_FailingFacets() if fails else graph, **kwargs
        )

    monkeypatch.setattr(phase_place_materialise, "read_coverage", read_coverage)

    with recording_degraded_reads() as lost:
        result = _resolve_urban_in_2020(
            bind_catalogue, extra=max_candidates >= 6, urban_recalled=False
        )

    assert reads == read
    assert ("breakdown availability" in lost.reads) is fails
    assert (
        _URBAN_MEMBER in {sv.ref.ref for spec in result.specs for sv in spec.resolved.members}
    ) is urban_kept


class _RecordingFacets:
    def __init__(self) -> None:
        self.requests: list[tuple[list[str], list[str]]] = []

    def observation_facets_batch(self, stat_vars, entities, needs_dates, **kwargs):
        self.requests.append((list(stat_vars), list(entities)))
        return {}


def test_the_breakdown_read_is_chunked_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    """3,200 unrecalled members at 300 places is 960,000 pairs; the read is capped and chunked."""
    monkeypatch.setattr(settings(), "max_candidates", 2)
    members = {frozenset({f"prop{b}"}): tuple(f"sv{b}_{i}" for i in range(400)) for b in range(8)}
    places = frozenset(f"country/P{i}" for i in range(300))
    shape = ShapeDraft(
        shape_id="family",
        label="family",
        pop_type_dcid="Person",
        meas_prop_dcid="count",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(),
        named_place_coverage={"recalled": {}},
        availability_places=places,
    )
    graph = _RecordingFacets()
    state = cast(ResolveState, SimpleNamespace(shape_draft=shape, graph=graph, deadline=None))

    phase_place_materialise._breakdown_coverage(state, shape, Candidates(members=members))

    asked = [sv for stat_vars, _places in graph.requests for sv in stat_vars]
    assert len(graph.requests) > 1
    assert all(
        len(stat_vars) * len(at) <= FACET_PROBE_MAX_PAIRS_PER_POST
        for stat_vars, at in graph.requests
    )
    assert len(asked) == len(set(asked)) == settings().region_max_members
    assert {sv.split("_")[0] for sv in asked} == {f"sv{b}" for b in range(8)}


def test_one_breakdown_left_with_data_answers_by_it_with_a_departure(bind_catalogue) -> None:
    result = resolve_two_breakdowns(
        two_breakdowns_graph(bind_catalogue, with_data=frozenset({FEMALE, MALE}))
    )

    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == [SEX]
    assert [w.spec_id for w in result.warnings if w.code == "family_total_absent"] == [
        answer.spec_id
    ]
    assert [departure.code for departure in result.departure_facts.values()] == ["closest_match"]


_AGE = "undataAge"
_BY_AGE = {
    f"undata/who/MORT_U5_RATE.AGE--{code}": {_AGE: f"undata/AGE-{code}"}
    for code in ("Y0T4", "Y5T14")
}
_BY_AGE_AND_SEX = {
    f"{sv}__SEX--{sex}": constraints | {SEX: f"undata/SEX-{sex}"}
    for sv, constraints in _BY_AGE.items()
    for sex in ("F", "M")
}


_BY_AGE_AND_WEALTH = {
    f"{sv}__WEALTH--Q{quintile}": constraints | {WEALTH: f"undata/WEALTH-Q{quintile}"}
    for sv, constraints in _BY_AGE.items()
    for quintile in (1, 5)
}


_UNQUALIFIED = "under-five mortality"


def _members_graph(
    bind_catalogue, members: Mapping[str, dict[str, str]], *, query: str
) -> FakeGraph:
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(
                        SERIES,
                        name=sv,
                        constraints={
                            prop: (prop, value, value) for prop, value in constraints.items()
                        },
                    )
                    for sv, constraints in members.items()
                }
            ),
        )
    )
    return FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            _AGE: {"label": "Age"},
            SEX: {"label": "Sex"},
            WEALTH: {"label": "Wealth quintile"},
            **{sv: _member_node(sv, constraints) for sv, constraints in members.items()},
        },
        obs={
            f"{sv}|country/KEN": [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5}]
            for sv in members
        },
        detect={
            query: {
                "svs": list(members),
                "cosine_scores": [0.9 - 0.01 * i for i in range(len(members))],
            }
        },
        resolve={"Kenya": "country/KEN"},
    )


def test_a_breakdown_nested_in_another_answers_alone_by_the_larger_one(
    bind_catalogue,
) -> None:
    """A copy by age would serve only what the copy by age and sex serves as sex totals."""
    members = _BY_AGE | _BY_AGE_AND_SEX
    graph = _members_graph(bind_catalogue, members, query=_WEALTH_QUERY)

    result = resolve_two_breakdowns(graph)

    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == [_AGE, SEX]
    assert {sv.ref.ref for sv in answer.resolved.members} == set(_BY_AGE)
    assert answer.resolved.stat_vars.member_count == len(members)
    assert SEX in answer.resolved.inapplicable_slots
    assert [w.spec_id for w in result.warnings if w.code == "family_total_absent"] == [
        answer.spec_id
    ]
    assert [departure.code for departure in result.departure_facts.values()] == ["closest_match"]


def test_two_breakdowns_serving_the_same_series_answer_as_one(bind_catalogue) -> None:
    """The two copies each serve the by-age members, so they are one reading."""
    members = _BY_AGE | _BY_AGE_AND_SEX | _BY_AGE_AND_WEALTH

    result = resolve_two_breakdowns(
        _members_graph(bind_catalogue, members, query=_UNQUALIFIED), query=_UNQUALIFIED
    )

    assert result.status == "definite"
    (answer,) = result.specs
    assert {sv.ref.ref for sv in answer.resolved.members} == set(_BY_AGE)
    assert [w.spec_id for w in result.warnings if w.code == "family_total_absent"] == [
        answer.spec_id
    ]
    assert [departure.code for departure in result.departure_facts.values()] == ["closest_match"]


class _ElectedFirst(dict):
    elected_spec_id = "0"


@pytest.mark.parametrize(
    ("readings", "kept"),
    [
        pytest.param(
            [(None, {"age"}), ("breakdown", {"age"})], ["0"], id="breakdowns-serving-the-same"
        ),
        pytest.param(
            [(None, {"age"}), ("breakdown", {"age", "age-and-sex"})],
            ["1"],
            id="a-breakdown-serving-within-a-later-one",
        ),
        pytest.param(
            [(None, {"age", "age-and-sex"}), ("breakdown", {"age"}), ("breakdown", {"age"})],
            ["0"],
            id="breakdowns-serving-within-the-elected",
        ),
        pytest.param(
            [(None, {"age", "age-and-sex"}), ("breakdown", {"age", "age-and-wealth"})],
            ["0", "1"],
            id="breakdowns-serving-different-series",
        ),
        pytest.param(
            [(None, {"gdp"}), ("measure", {"gdp"})], ["0", "1"], id="a-level-and-a-per-capita"
        ),
    ],
)
def test_a_breakdown_copy_serving_series_another_copy_serves_folds_into_it(
    monkeypatch: pytest.MonkeyPatch, readings, kept
) -> None:
    """Only `breakdown` copies fold; readings under different unit requests stay apart."""
    served = {str(i): series for i, (_basis, series) in enumerate(readings)}
    monkeypatch.setattr(
        candidate_collapse,
        "_served_series",
        lambda plan: (frozenset(served[plan]), None, None),
    )
    grounded = _ElectedFirst(
        (str(i), SimpleNamespace(plan=str(i), candidate=SimpleNamespace(basis=basis)))
        for i, (basis, _series) in enumerate(readings)
    )
    specs = [SimpleNamespace(spec_id=str(i)) for i in range(len(readings))]

    folded = candidate_collapse._one_reading_per_series(
        cast(list[Spec], specs), cast(_GroundedCandidates, grounded)
    )

    assert [spec.spec_id for spec in folded] == kept


def test_two_breakdowns_serving_different_series_stay_two_readings(bind_catalogue) -> None:
    result = resolve_two_breakdowns(
        _members_graph(bind_catalogue, _BY_AGE_AND_SEX | _BY_AGE_AND_WEALTH, query=_UNQUALIFIED),
        query=_UNQUALIFIED,
    )

    assert result.status == "candidates"
    assert {frozenset(sv.ref.ref for sv in spec.resolved.members) for spec in result.specs} == {
        frozenset(_BY_AGE_AND_SEX),
        frozenset(_BY_AGE_AND_WEALTH),
    }


# No total either way. Each member maps to name, slot, value and whether estimated.
_ESTIMATED = "fixtureEstimated"
_READ_TWO_WAYS = {
    "undata/who/MORT_U5_RATE.SEX--F": ("Under-five mortality rate [Sex=Female]", SEX, "F", False),
    "undata/who/MORT_U5_RATE.SEX--M": ("Under-five mortality rate [Sex=Male]", SEX, "M", False),
    "undata/who/MORT_U5_EST.WEALTH_QUANTILE--Q5": (
        "Estimated under-five mortality rate [Wealth quantile=Highest quintile]",
        WEALTH,
        "Q5",
        True,
    ),
    "undata/who/MORT_U5_EST.SEX--F": (
        "Estimated under-five mortality rate [Sex=Female]",
        SEX,
        "F",
        True,
    ),
    "undata/who/MORT_U5_EST.SEX--M": (
        "Estimated under-five mortality rate [Sex=Male]",
        SEX,
        "M",
        True,
    ),
}


_WITH_DATA_TWO_WAYS = ("undata/who/MORT_U5_EST.SEX--F", "undata/who/MORT_U5_EST.SEX--M")


def _read_two_ways(bind_catalogue, *, recalled: Sequence[str] = tuple(_READ_TWO_WAYS)):
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: _estimated(
                        un_variable(
                            SERIES,
                            name=name,
                            constraints={prop: (prop, f"undata/{prop}-{value}", value)},
                        ),
                        estimated=estimated,
                    )
                    for sv, (name, prop, value, estimated) in _READ_TWO_WAYS.items()
                }
            ),
        )
    )
    query = "under-five mortality"

    def resolve():
        nodes = {}
        for sv, (name, prop, value, estimated) in _READ_TWO_WAYS.items():
            nodes[sv] = _member_node(name, {prop: f"undata/{prop}-{value}"})
            if estimated:
                nodes[sv]["arcs"]["measurementQualifier"] = {"nodes": [{"dcid": _ESTIMATED}]}
        graph = FakeGraph(
            nodes={
                "country/KEN": {"label": "Kenya", "type": "Country"},
                SERIES: {"label": "Under-five mortality rate"},
                SEX: {"label": "Sex"},
                **nodes,
            },
            obs={
                f"{sv}|country/KEN": [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5}]
                for sv in _WITH_DATA_TWO_WAYS
            },
            detect={
                query: {
                    "svs": list(recalled),
                    "cosine_scores": [0.9 - 0.01 * i for i in range(len(recalled))],
                }
            },
            resolve={"Kenya": "country/KEN"},
        )
        return asyncio.run(
            resolve_variable(
                query,
                identity_version="spec1",
                entities=["Kenya"],
                date_request=None,
                detect_query=query,
                role_query=query,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                llm=_BindNothingLLM(),
                binder=ReplyBinder(),
                base_timing={},
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(deadline=None),
            )
        )

    return resolve


def test_a_stand_in_with_no_total_states_the_breakdown_it_answers_by(
    bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = assert_stand_in_replays(monkeypatch, _read_two_ways(bind_catalogue))

    assert {sv.ref.ref for sv in answer.resolved.members} == set(_WITH_DATA_TWO_WAYS)
    assert [slot.property for slot in answer.definition.identity.slots] == [SEX]


def test_an_alternate_plans_breakdown_read_runs_off_the_event_loop(
    bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan's coverage read must run off the event loop, before the synchronous judgement reads
    it (`ready_alternate_plans`).
    """
    monkeypatch.setattr(settings(), "max_candidates", 1)
    reads: list[tuple[list[str], bool]] = []

    def read_coverage(stat_vars, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop = False
        else:
            on_loop = True
        reads.append((list(stat_vars), on_loop))
        return availability.read_coverage(stat_vars, **kwargs)

    monkeypatch.setattr(phase_place_materialise, "read_coverage", read_coverage)

    _read_two_ways(
        bind_catalogue,
        recalled=[sv for sv in _READ_TWO_WAYS if not sv.endswith("WEALTH_QUANTILE--Q5")],
    )()

    assert reads
    assert {sv for stat_vars, _ in reads for sv in stat_vars} == {
        "undata/who/MORT_U5_EST.WEALTH_QUANTILE--Q5"
    }
    assert not any(on_loop for _, on_loop in reads)


def _estimated(variable: UnVariable, *, estimated: bool) -> UnVariable:
    if not estimated:
        return variable
    qualifier = UnArc(property="measurementQualifier", dcid=_ESTIMATED, name="Estimated")
    return dataclasses.replace(variable, arcs=(*variable.arcs, qualifier))


_BY_SEX = {
    FEMALE: ("Under-five mortality rate [Sex=Female]", "undata/SEX-F"),
    MALE: ("Under-five mortality rate [Sex=Male]", "undata/SEX-M"),
}


def _resolve_one_breakdown(bind_catalogue):
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(SERIES, name=name, constraints={SEX: ("Sex", value, value[-1])})
                    for sv, (name, value) in _BY_SEX.items()
                }
            ),
        )
    )
    query = "under-five mortality"
    graph = FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            SEX: {"label": "Sex"},
            **{sv: _member_node(name, {SEX: value}) for sv, (name, value) in _BY_SEX.items()},
        },
        obs={
            f"{sv}|country/KEN": [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5}]
            for sv in _BY_SEX
        },
        detect={query: {"svs": list(_BY_SEX), "cosine_scores": [0.9, 0.89]}},
        resolve={"Kenya": "country/KEN"},
    )

    result = asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=query,
            role_query=f"{query} in Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindNothingLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )
    return result, graph


def test_a_series_with_no_total_and_one_breakdown_answers_by_it_with_a_departure(
    bind_catalogue,
) -> None:
    result, _graph = _resolve_one_breakdown(bind_catalogue)

    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == [SEX]
    assert {sv.ref.ref for sv in answer.resolved.members} == set(_BY_SEX)
    assert [w.spec_id for w in result.warnings if w.code == "family_total_absent"] == [
        answer.spec_id
    ]
    assert [departure.code for departure in result.departure_facts.values()] == ["closest_match"]


@pytest.mark.parametrize(
    ("labels", "bound", "message"),
    [
        (("Sex",), (), "This indicator has no overall figure, so the answer shows it by sex."),
        (
            ("Sex", "Age"),
            (),
            "This indicator has no overall figure, so the answer shows it by sex and age.",
        ),
        (
            ("Sex", "Age"),
            ("p0",),
            "This indicator has no overall figure, so the answer shows it by age.",
        ),
        (
            ("HIV status",),
            (),
            "This indicator has no overall figure, so the answer shows it by HIV status.",
        ),
    ],
    ids=["one_slot", "two_slots", "bound_slot_left_out", "acronym_kept"],
)
def test_a_lone_breakdown_warning_names_its_unbound_slots(
    labels: tuple[str, ...], bound: tuple[str, ...], message: str
) -> None:
    from dfo_apis.search.families.shape import ShapeDraft, SlotKeyDraft
    from dfo_apis.search.retrieval.materialise.standard_members import Narrow
    from search.engine.region.materialise_step import (
        definition_family_total_absent_departure,
        lone_breakdown_absent,
    )

    slots = tuple(
        SlotKeyDraft(axis="how", property_dcid=f"p{i}", label=label)
        for i, label in enumerate(labels)
    )
    shape = ShapeDraft(
        shape_id="s",
        label="s",
        pop_type_dcid=SERIES,
        meas_prop_dcid="value",
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=slots,
    )
    bindings = [
        SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=["v"])
        for prop in bound
    ]
    decision = Narrow(frozenset(slot.property_dcid for slot in slots), lone_signature=True)

    fact = lone_breakdown_absent(decision, shape=shape, bindings=bindings, served=[FEMALE])

    assert fact is not None
    warning, _departure = definition_family_total_absent_departure(
        fact, spec=None, label_of=lambda dcids: list(dcids)
    )
    assert (warning.code, warning.message) == ("family_total_absent", message)


QUINTILES = {
    f"undata/who/MORT_U5_RATE.WEALTH_QUANTILE--Q{q}": (f"undata/WEALTH-Q{q}", label)
    for q, label in enumerate(
        ("Lowest quintile", "Second quintile", "Middle quintile", "Fourth quintile"),
        start=1,
    )
} | {_Q5: ("undata/WEALTH-Q5", "Highest quintile")}


RESIDENCE = "undataResidenceArea"
URBAN = ("undata/RES-U", "Urban")
_UNDER_FIVE = ("undata/AGE-Y0T4", "Under 5 years old")


def hold_wealth_series(
    bind_catalogue,
    *,
    un_pass: bool,
    urban: bool = False,
    urban_sex: bool = False,
    aged_sex: bool = False,
    query: str = "under-five mortality by wealth quintile",
) -> FakeGraph:
    residence = {RESIDENCE: URBAN} if urban else {}
    sex_residence = ({RESIDENCE: URBAN} if urban_sex else {}) | (
        {_AGE: _UNDER_FIVE} if aged_sex else {}
    )
    members = {
        **{
            sv: (
                f"Under-five mortality rate [Wealth quantile={label}]",
                {WEALTH: (value, label), **residence},
            )
            for sv, (value, label) in QUINTILES.items()
        },
        FEMALE: (
            "Under-five mortality rate [Sex=Female]",
            {SEX: ("undata/SEX-F", "Female"), **sex_residence},
        ),
        MALE: (
            "Under-five mortality rate [Sex=Male]",
            {SEX: ("undata/SEX-M", "Male"), **sex_residence},
        ),
    }
    slot_names = {
        WEALTH: "Wealth quantile",
        SEX: "Sex",
        RESIDENCE: "Residence area",
        _AGE: "Age",
    }
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(
                        SERIES,
                        name=name,
                        constraints={
                            prop: (slot_names[prop], value, label)
                            for prop, (value, label) in constraints.items()
                        },
                    )
                    for sv, (name, constraints) in members.items()
                }
            ),
        )
    )
    recalled = {query: {"svs": [_Q5], "cosine_scores": [0.9]}}
    return FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            **{prop: {"label": name} for prop, name in slot_names.items()},
            **{
                value: {"label": label}
                for _name, constraints in members.values()
                for value, label in constraints.values()
            },
            **{
                sv: _member_node(
                    name, {prop: value for prop, (value, _label) in constraints.items()}
                )
                for sv, (name, constraints) in members.items()
            },
        },
        obs={
            f"{sv}|country/KEN": [{"earliestDate": "2010", "latestDate": "2014", "obsCount": 5}]
            for sv in members
        },
        detect={query: {"svs": [], "cosine_scores": []}} if un_pass else recalled,
        un_detect=recalled if un_pass else {},
        resolve={"Kenya": "country/KEN"},
    )


_WEALTH_QUERY = "under-five mortality by wealth quintile"


def resolve_by_wealth_quintile(graph: FakeGraph, query: str = _WEALTH_QUERY):
    return asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=query,
            role_query=f"{query} in Kenya",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindNothingLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )


@pytest.mark.parametrize("un_pass", [False, True], ids=["our_pass", "un_pass"])
def test_a_breakdown_on_a_series_with_no_total_serves_its_members_alone(
    bind_catalogue, un_pass: bool
) -> None:
    """ "By wealth quintile" leaves the by-sex members outside the identity; 25 rows in Kenya."""
    result = resolve_by_wealth_quintile(hold_wealth_series(bind_catalogue, un_pass=un_pass))

    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == [WEALTH]
    resolved = answer.resolved
    assert {sv.ref.ref for sv in resolved.members} == set(QUINTILES)
    assert resolved.stat_vars.served_count == len(QUINTILES)
    assert resolved.download is not None
    assert (resolved.download.rows, resolved.download.series) == (25, len(QUINTILES))
    assert "membership_unverified" not in {warning.code for warning in result.warnings}


def _breakdown_notice(result) -> tuple[list[str], list[str]]:
    return (
        [w.message for w in result.warnings if w.code == "family_total_absent"],
        [departure.code for departure in result.departure_facts.values()],
    )


@pytest.mark.parametrize("un_pass", [False, True], ids=["our_pass", "un_pass"])
def test_a_resubmit_of_a_breakdown_identity_keeps_its_spec_id(
    bind_catalogue, un_pass: bool
) -> None:
    """The open slot counts as named, so neither answer states that the family has no total."""
    from search.engine.region.definition_read import resolve_definition
    from search.engine.region.definition_request import DefinitionPayload

    graph = hold_wealth_series(bind_catalogue, un_pass=un_pass)
    result = resolve_by_wealth_quintile(graph)
    (answer,) = result.specs

    resubmitted = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=answer.definition.identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph, EngineOptions(deadline=None)),
    )

    (spec,) = resubmitted.specs
    assert spec.spec_id == answer.spec_id
    assert {sv.ref.ref for sv in spec.resolved.members} == set(QUINTILES)
    assert spec.resolved.stat_vars.served_count == len(QUINTILES)
    assert _breakdown_notice(resubmitted) == _breakdown_notice(result) == ([], [])


@pytest.mark.parametrize("quintiles_hold_data", [True, False], ids=["with_data", "no_data"])
def test_a_breakdown_no_member_holds_alone_answers_by_the_breakdown_holding_it(
    bind_catalogue, quintiles_hold_data: bool
) -> None:
    """Every quintile member also asserts urban, so no identity serves the quintiles alone."""
    graph = hold_wealth_series(bind_catalogue, un_pass=False, urban=True)
    if not quintiles_hold_data:
        for sv in QUINTILES:
            del graph._obs[f"{sv}|country/KEN"]

    result = resolve_by_wealth_quintile(graph)

    if not quintiles_hold_data:
        assert (result.status, result.no_data_reason) == ("no_data", "no_observations")
        assert not result.specs
        return
    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == [RESIDENCE, WEALTH]
    assert {sv.ref.ref for sv in answer.resolved.members} == set(QUINTILES)
    assert [w.message for w in result.warnings if w.code == "family_total_absent"] == [
        "This indicator has no overall figure, so the answer shows it by wealth quantile and "
        "residence area."
    ]
    assert [departure.code for departure in result.departure_facts.values()] == ["closest_match"]


@pytest.mark.parametrize("answer", ["lone_breakdown", "by_sex_candidate"])
def test_a_resubmit_of_a_breakdown_answer_keeps_its_spec_id_and_names_its_breakdown(
    bind_catalogue, answer: str
) -> None:
    """The lone-breakdown first answer named no breakdown, so it warns; the resubmit counts the open
    sex slot as named and does not.
    """
    from search.engine.region.definition_read import resolve_definition
    from search.engine.region.definition_request import DefinitionPayload

    if answer == "lone_breakdown":
        result, graph = _resolve_one_breakdown(bind_catalogue)
        (first,) = result.specs
        assert _breakdown_notice(result) == (
            ["This indicator has no overall figure, so the answer shows it by sex."],
            ["closest_match"],
        )
    else:
        graph = two_breakdowns_graph(bind_catalogue, with_data=frozenset(TWO_BREAKDOWNS))
        result = resolve_two_breakdowns(graph)
        assert result.status == "candidates"
        first = result.specs[0]

    resubmitted = resolve_definition(
        identity_version="spec1",
        inp=DefinitionPayload(identity=first.definition.identity),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph, EngineOptions(deadline=None)),
    )

    assert resubmitted.status == "definite"
    (spec,) = resubmitted.specs
    assert spec.spec_id == first.spec_id
    assert {sv.ref.ref for sv in spec.resolved.members} == {FEMALE, MALE}
    assert spec.resolved.stat_vars.served_count == 2
    assert _breakdown_notice(resubmitted) == ([], [])
    named_query = "under-five mortality by sex"
    graph._detect[named_query] = next(iter(graph._detect.values()))
    named = resolve_two_breakdowns(graph, query=named_query)
    assert named.status == "definite"
    assert [w.code for w in resubmitted.warnings] == [w.code for w in named.warnings]
    assert [d.code for d in resubmitted.departure_facts.values()] == [
        d.code for d in named.departure_facts.values()
    ]


def test_a_narrowed_part_whose_walk_settles_another_query_raises(bind_catalogue) -> None:
    """A walk keyed by a query still carrying the sex slot settled another family than a mint
    serves.
    """
    from types import SimpleNamespace

    from dfo_apis.search.families.values.measure_election import (
        StatedMembers,
        identity_query,
        walk_key,
    )
    from dfo_apis.search.families.values.walked_members import (
        WalkedMembers,
    )
    from search.engine.region.grounding import check_breakdown_settled

    (answer,) = resolve_by_wealth_quintile(hold_wealth_series(bind_catalogue, un_pass=False)).specs
    query = identity_query(answer.definition.identity)
    wider = dataclasses.replace(query, slots={**query.slots, SEX: ("unbound",)})
    shape = SimpleNamespace(shape_id="un_wealth", omitted_slots=frozenset({SEX}))
    walked = WalkedMembers(key=walk_key(wider), stated=StatedMembers(served_count=7, family=None))

    with pytest.raises(AssertionError, match="settles no members"):
        check_breakdown_settled(shape, walked, answer)

    check_breakdown_settled(shape, dataclasses.replace(walked, key=walk_key(query)), answer)


EMP_SERIES = "undata/ilo/SERIES-EMP_TEMP_NB"
_EMP_TOTAL = "undata/ilo/EMP_TEMP_NB"
_EMP_OCCUPATION = "undataOccupation"
_EMP_AGE = "undataAge"
_EMP_TEACHING = ("undata/OCCUPATION-ISCO08_23", "undata/OCCUPATION-ISCO88_23")
_EMP_TEACHING_ASSOCIATE = "undata/OCCUPATION-ISCO88_33"
_EMP_BY_OCCUPATION = {
    f"{_EMP_TOTAL}.OCCUPATION--{value.rsplit('-', 1)[1]}": {_EMP_OCCUPATION: value}
    for value in (*_EMP_TEACHING, _EMP_TEACHING_ASSOCIATE)
}
EMP_MEMBERS: dict[str, dict[str, str]] = {
    _EMP_TOTAL: {},
    **_EMP_BY_OCCUPATION,
    f"{_EMP_TOTAL}.OCCUPATION--ISCO08_23__SEX--F": {
        _EMP_OCCUPATION: _EMP_TEACHING[0],
        SEX: "undata/SEX-F",
    },
    f"{_EMP_TOTAL}.SEX--F": {SEX: "undata/SEX-F"},
    f"{_EMP_TOTAL}.AGE--Y15T19": {_EMP_AGE: "undata/AGE-Y15T19"},
}
_EMP_QUERY = "teacher count"


class _BindTeachingLLM:
    """The codes are deliberately not in the sorted order an identity states."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        teaching = SlotBindingDraft(
            axis="how",
            property_dcid=_EMP_OCCUPATION,
            kind="set",
            value_dcids=[_EMP_TEACHING_ASSOCIATE, *_EMP_TEACHING],
        )
        return elected_reply(0, bindings=[teaching]), None


def resolve_teachers_in_nauru(bind_catalogue):
    """No member totals a set binding, and each teaching member asserts occupation alone."""
    names = {_EMP_OCCUPATION: "Occupation", SEX: "Sex", _EMP_AGE: "Age"}
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/ILO", UN_SYSTEM, segment="ilo")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(
                        EMP_SERIES,
                        name=sv,
                        constraints={
                            prop: (names[prop], value, value) for prop, value in c.items()
                        },
                    )
                    for sv, c in EMP_MEMBERS.items()
                }
            ),
        )
    )
    recalled = [sv for sv in EMP_MEMBERS if sv != _EMP_TOTAL]

    def node(sv: str, constraints: dict[str, str]) -> dict:
        member = _member_node(sv, constraints)
        member["arcs"]["populationType"] = {"nodes": [{"dcid": EMP_SERIES}]}
        return member

    graph = FakeGraph(
        nodes={
            "country/NRU": {"label": "Nauru", "type": "Country"},
            EMP_SERIES: {"label": "Employment"},
            **{prop: {"label": name} for prop, name in names.items()},
            **{value: {"label": value} for c in EMP_MEMBERS.values() for value in c.values()},
            **{sv: node(sv, c) for sv, c in EMP_MEMBERS.items()},
        },
        obs={
            f"{sv}|country/NRU": [{"earliestDate": "2013", "latestDate": "2024", "obsCount": 3}]
            for sv in _EMP_BY_OCCUPATION
        },
        detect={_EMP_QUERY: {"svs": [], "cosine_scores": []}},
        un_detect={
            _EMP_QUERY: {
                "svs": recalled,
                "cosine_scores": [0.9 - 0.01 * i for i in range(len(recalled))],
            }
        },
        resolve={"Nauru": "country/NRU"},
    )
    return asyncio.run(
        resolve_variable(
            _EMP_QUERY,
            identity_version="spec1",
            entities=["Nauru"],
            date_request=None,
            detect_query=_EMP_QUERY,
            role_query=f"{_EMP_QUERY} in Nauru",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindTeachingLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )


def _settle_queued_presence_reads() -> None:
    while flights := [flight for flight in place_scope.flights.values() if not flight.done()]:
        wait(flights, timeout=10)


def test_a_held_family_s_served_members_settle_on_a_cold_request_past_the_cold_read_cap(
    bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer consults both members' scopes, so a cold request waits for both outside the
    one-read cap.
    """
    monkeypatch.setattr(default_presence, "MAX_COLD_READS_PER_REQUEST", 1)
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WHO", UN_SYSTEM, segment="who")],
            un_mirror=un_mirror(
                {
                    sv: un_variable(
                        SERIES,
                        name=f"Under-five mortality rate [Sex={sex}]",
                        constraints={SEX: ("Sex", f"undata/SEX-{sex[0]}", sex)},
                    )
                    for sv, sex in ((FEMALE, "Female"), (MALE, "Male"))
                }
            ),
        )
    )
    query = "under-five mortality"
    facet = {"earliestDate": "2015", "latestDate": "2020", "obsCount": 5}
    graph = FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            SERIES: {"label": "Under-five mortality rate"},
            SEX: {"label": "Sex"},
            "undata/SEX-F": {"label": "Female"},
            "undata/SEX-M": {"label": "Male"},
            FEMALE: _member_node("Under-five mortality rate [Sex=Female]", {SEX: "undata/SEX-F"}),
            MALE: _member_node("Under-five mortality rate [Sex=Male]", {SEX: "undata/SEX-M"}),
        },
        obs={f"{sv}|country/KEN": [facet] for sv in (FEMALE, MALE)},
        detect={query: {"svs": [FEMALE, MALE], "cosine_scores": [0.9, 0.89]}},
        resolve={},
    )
    submitted: list[object] = []
    submit = default_presence.submit

    def spy(read) -> None:
        submitted.append(read.key)
        submit(read)

    monkeypatch.setattr(default_presence, "submit", spy)

    def ask():
        return asyncio.run(
            resolve_variable(
                query,
                identity_version="spec1",
                entities=[],
                date_request=None,
                detect_query=query,
                role_query=query,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                llm=_BindNothingLLM(),
                base_timing={},
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(deadline=None),
            )
        )

    first = ask()
    _settle_queued_presence_reads()
    reads_first = len(submitted)
    second = ask()

    for result in (first, second):
        (answer,) = result.specs
        assert result.status == "definite"
        assert [sv.ref.ref for sv in answer.resolved.members] == [FEMALE, MALE]
    for result in (first, second):
        assert PLACE_SCOPE_DEFAULTED in {warning.code for warning in result.warnings}
    assert first.degraded is False
    assert reads_first == 2
    assert second.degraded is False
    assert len(submitted) == reads_first


@pytest.mark.parametrize(
    ("urban_sex", "aged_sex", "slots", "notice"),
    [
        # Every member asserts urban, so it binds as sole value and nothing is disclosed.
        (True, False, [RESIDENCE, SEX, WEALTH], ([], [])),
        (
            False,
            True,
            [_AGE, RESIDENCE, SEX, WEALTH],
            (
                [
                    "This indicator has no overall figure, so the answer shows it by residence"
                    " area and age."
                ],
                ["closest_match"],
            ),
        ),
    ],
    ids=["shared_residence", "age_outside_the_sample"],
)
def test_breakdowns_no_member_holds_together_answer_by_every_member_with_a_departure(
    bind_catalogue,
    urban_sex: bool,
    aged_sex: bool,
    slots: list[str],
    notice: tuple[list[str], list[str]],
) -> None:
    """No member asserts both sex and wealth, so the family keeps every slot, and disclosures are
    read over the whole family.
    """
    query = "under-five mortality by sex and by wealth quintile"
    graph = hold_wealth_series(
        bind_catalogue,
        un_pass=False,
        urban=True,
        urban_sex=urban_sex,
        aged_sex=aged_sex,
        query=query,
    )

    result = resolve_by_wealth_quintile(graph, query)

    assert result.status == "definite"
    (answer,) = result.specs
    assert [slot.property for slot in answer.definition.identity.slots] == slots
    assert {sv.ref.ref for sv in answer.resolved.members} == {*QUINTILES, FEMALE, MALE}
    assert _breakdown_notice(result) == notice
