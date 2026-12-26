"""Our recall, UN data: a superseded base variable our resolver recalls, or one of our Topics
expands to, stands in our pass as its successor UN variable at our rank and score. Our pass
reads our resolver's candidates alone and the UN pass the UN resolver's, each scored by its
own resolver."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import re
from concurrent.futures import Future

import pytest

from dfo_apis.search.retrieval.clients.graph import (
    DetectedSV,
    Detection,
    admit_candidates,
    standing_dcid,
)
from dfo_apis.search.retrieval.graph_reads.topics import expand_topics
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, UN_SYSTEM
from search.engine.region import phase_intake
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    provenance_row,
    restrictive_catalogue,
    un_mirror,
    un_variable,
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
QUERY = "literacy rate"
_WDI = "dc/base/WorldDevelopmentIndicators"
OURS = "Percent_Person_Literate"
SDG_ROW = "undata/p/SDG"
WHO_ROW = "undata/p/WHO"
SDG = "undata/sdg/SE_ADT_LITR"
_WHO = "undata/who/LITERACY"
SDG_SERIES = "undata/sdg/SERIES-SE_ADT_LITR"
_WHO_SERIES = "undata/who/SERIES-LITERACY"
_BASE = "sdg/SE_ADT_LITR"
_BASE_VARIANT = "sdg/SE_ADT_LITR.SEX--F"
_BASE_ALONE = "sdg/SE_GONE"
_OURS_LOW = "Percent_Person_EnrolledInSchool"
_SDG_FEMALE = "undata/sdg/SE_ADT_LITR.SEX--F"
_TOPIC = "dc/topic/sdg_4.6.1"
_TOPIC_ALONE = "dc/topic/sdg_4.6.2"
_TOPIC_BASE = "dc/topic/sdg_4.6"

FACET = {"earliestDate": "2020", "latestDate": "2022", "obsCount": 3}


# The graph's names of the literacy series, which the coverage rule reads the variable by.
_NAMES = {
    SDG: "Literacy rate, by sex",
    _WHO: "Literacy rate",
    _SDG_FEMALE: "Literacy rate, female",
    _BASE: "Literacy rate, by sex",
    _BASE_VARIANT: "Literacy rate, female",
}


def sv_node(dcid: str, *, population_type: str, meas_prop: str) -> dict:
    return {
        "label": dcid,
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": _NAMES.get(dcid, dcid)}]},
            "populationType": {"nodes": [{"dcid": population_type}]},
            "measuredProperty": {"nodes": [{"dcid": meas_prop}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
            "constraintProperties": {"nodes": []},
        },
    }


def topic_node(*leaves: str) -> dict:
    return {
        "label": "Literacy",
        "type": "Topic",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "Topic"}]},
            "relevantVariable": {
                "nodes": [{"dcid": leaf, "types": ["StatisticalVariable"]} for leaf in leaves]
            },
        },
    }


_NODES = {
    KEN: {"label": "Kenya", "type": "Country"},
    OURS: sv_node(OURS, population_type="Person", meas_prop="literacyRate"),
    _OURS_LOW: sv_node(_OURS_LOW, population_type="Person", meas_prop="enrollmentRate"),
    SDG: sv_node(SDG, population_type=SDG_SERIES, meas_prop="value"),
    _SDG_FEMALE: sv_node(_SDG_FEMALE, population_type=SDG_SERIES, meas_prop="value"),
    _WHO: sv_node(_WHO, population_type=_WHO_SERIES, meas_prop="value"),
    _BASE: sv_node(_BASE, population_type="SDG_SE_ADT_LITR", meas_prop="value"),
    _BASE_VARIANT: sv_node(_BASE_VARIANT, population_type="SDG_SE_ADT_LITR", meas_prop="value"),
    _BASE_ALONE: sv_node(_BASE_ALONE, population_type="SDG_SE_GONE", meas_prop="value"),
    _TOPIC: topic_node(_BASE, _BASE_VARIANT, _BASE_ALONE),
    _TOPIC_ALONE: topic_node(_BASE_ALONE),
    _TOPIC_BASE: topic_node(_BASE),
}


def _catalogue(*, un_system_enabled: bool = True, transfer: bool = True) -> CatalogueSnapshot:
    """`_BASE` and its variant are superseded and stand as `_SDG`; `_BASE_ALONE` is
    superseded with no successor. Without `transfer` no variable has a successor."""
    return restrictive_catalogue(
        provenances=[
            provenance_row(_WDI, BASE),
            provenance_row(SDG_ROW, UN_SYSTEM, segment="sdg"),
            provenance_row(WHO_ROW, UN_SYSTEM, segment="who"),
        ],
        base_variables={OURS: ([_WDI], [])},
        withheld_variables=[_BASE, _BASE_VARIANT, _BASE_ALONE],
        topics={
            _TOPIC: (_BASE, _BASE_VARIANT, _BASE_ALONE),
            _TOPIC_ALONE: (_BASE_ALONE,),
            _TOPIC_BASE: (_BASE,),
        },
        successors={_BASE: SDG, _BASE_VARIANT: SDG, _BASE_ALONE: None} if transfer else {},
        un_mirror=un_mirror(
            {
                SDG: un_variable(SDG_SERIES, name=_NAMES[SDG]),
                _SDG_FEMALE: un_variable(SDG_SERIES, name=_NAMES[_SDG_FEMALE]),
                _WHO: un_variable(_WHO_SERIES, name=_NAMES[_WHO]),
            }
        ),
        un_system_enabled=un_system_enabled,
    )


def _leg(*scored: tuple[str, float]) -> dict:
    return {
        "svs": [dcid for dcid, _ in scored],
        "cosine_scores": [score for _, score in scored],
        "types": {dcid: _NODES[dcid]["type"] for dcid, _ in scored},
    }


def _graph(
    *,
    ours: tuple[tuple[str, float], ...] = ((_BASE, 0.9),),
    un: tuple[tuple[str, float], ...] | None = (),
    data: tuple[str, ...] = (SDG,),
    cls: type[FakeGraph] = FakeGraph,
) -> FakeGraph:
    """Our resolve returns `ours` and the UN's `un` (`None` fails it); the variables in `data`
    have observations at Kenya."""
    return cls(
        nodes=_NODES,
        obs={f"{dcid}|{KEN}": [FACET] for dcid in data},
        detect={QUERY: _leg(*ours)},
        un_detect={QUERY: None if un is None else _leg(*un)},
        resolve={"Kenya": KEN},
    )


class ElectFirstLLM:
    """Elects the first shape on the menu with no bindings, and records each menu it saw."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        self.prompts.append(prompt)
        usage = {"input_tokens": 1, "output_tokens": 1, "cached_tokens": 0}
        return elected_reply(0), usage


async def _resolving(graph: FakeGraph, *, llm: ElectFirstLLM | None = None) -> RegionResult:
    return await resolve_variable(
        QUERY,
        identity_version="spec1",
        entities=["Kenya"],
        date_request=None,
        detect_query=QUERY,
        role_query=QUERY,
        pac=True,
        graph=graph,
        resolver=make_resolver(graph),
        sdmx=FakeSdmxClient(observations={}, availability={}),
        llm=llm or ElectFirstLLM(),
        base_timing={},
        coverage=empty_coverage_snapshot(),
        options=EngineOptions(deadline=None),
    )


def resolve(graph: FakeGraph, **kwargs) -> RegionResult:
    return asyncio.run(_resolving(graph, **kwargs))


def elected(result: RegionResult) -> list[str]:
    return [sv.ref.ref for spec in result.specs for sv in spec.resolved.members]


def _answer(result: RegionResult) -> tuple:
    return (result.status, result.no_data_reason, result.specs, result.warnings)


def _gap_fill_line(caplog: pytest.LogCaptureFixture) -> str:
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("gap_fill ")]
    return line


def names(text: str, dcid: str) -> bool:
    """Whether `text` names `dcid` itself, apart from a UN id that ends with it."""
    return re.search(rf"(?<![\w/]){re.escape(dcid)}", text) is not None


def _candidate(dcid: str, score: float) -> DetectedSV:
    return DetectedSV(dcid=dcid, score=score, type_of="StatisticalVariable", sentence=None)


# -- a superseded variable stands as its successor --


def test_a_recalled_superseded_variable_answers_from_its_successor_at_our_score(
    bind_catalogue,
) -> None:
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()

    result = resolve(_graph(ours=((_BASE, 0.9), (OURS, 0.8)), data=(SDG, _BASE, OURS)), llm=llm)

    assert result.status == "definite"
    assert elected(result) == [SDG]
    (menu,) = llm.prompts
    # The successor ranks at the recalled variable's score, 0.9, ahead of ours at 0.8.
    assert menu.index(SDG) < menu.index(OURS)
    assert not names(menu, _BASE) and not names(repr(result), _BASE)


def test_superseded_variants_with_one_successor_make_one_candidate_at_their_best_score() -> None:
    pool = [_candidate(_BASE, 0.7), _candidate(OURS, 0.8), _candidate(_BASE_VARIANT, 0.95)]

    admitted = admit_candidates(pool, catalogue=_catalogue(), detect_k=3)

    assert [(c.dcid, c.score) for c in admitted] == [(SDG, 0.95), (OURS, 0.8)]


def test_supersession_brings_in_no_candidate_the_cut_left_out() -> None:
    """Eighty hits fill the cut where no variable is superseded: 77 admitted ones around a
    replaced variable, a variant merged into it and a superseded one with no successor. The
    three admitted hits ranked after them stay out, as they do without a successor table."""
    kept = [_candidate(f"Kept_{n}", 0.9 - n / 1000) for n in range(77)]
    superseded = [
        _candidate(_BASE, 0.95),
        _candidate(_BASE_VARIANT, 0.85),
        _candidate(_BASE_ALONE, 0.84),
    ]
    below = [_candidate(f"Below_{n}", 0.5 - n / 1000) for n in range(3)]

    admitted = admit_candidates([*below, *kept, *superseded], catalogue=_catalogue(), detect_k=80)

    assert [c.dcid for c in admitted] == [SDG, *(c.dcid for c in kept)]
    assert admitted[0].score == 0.95


@dataclasses.dataclass(frozen=True)
class _SizeRefusingCatalogue(FakeCatalogue):
    """Refuses `dc/topic/Health` as a catalogue refuses a Topic past the member cap. A leaf
    of it is superseded, and the Topic itself is not: the catalogue would admit it on the
    leaves dev counted only if they fit the cap, and they do not."""

    def admit_candidate(self, dcid: str):
        return None if dcid == "dc/topic/Health" else super().admit_candidate(dcid)


def test_a_topic_refused_for_size_leaves_its_slot_to_the_next_hit() -> None:
    catalogue = _SizeRefusingCatalogue(successors={"sdg/SH_DYN_MORT": "undata/sdg/SH_DYN_MORT"})
    pool = [_candidate("dc/topic/Health", 0.9), _candidate("Count_Person", 0.8)]

    admitted = admit_candidates(pool, catalogue=catalogue, detect_k=1)

    assert [c.dcid for c in admitted] == ["Count_Person"]


def test_a_candidate_refused_for_another_reason_leaves_its_slot() -> None:
    """`undata/who/GONE` is in no UN table and is not superseded, so the next hit takes
    its slot."""
    pool = [_candidate("undata/who/GONE", 0.9), _candidate(OURS, 0.8), _candidate(_WHO, 0.7)]

    admitted = admit_candidates(pool, catalogue=_catalogue(), detect_k=2)

    assert [c.dcid for c in admitted] == [OURS, _WHO]


def test_a_live_hit_under_a_full_cut_takes_the_place_of_a_dropped_variable(
    bind_catalogue,
) -> None:
    """Our index answers a whole cut of variables that an import dropped from the graph, which
    the catalogue build recorded as absent, ahead of the one live hit."""
    dropped = [f"Dropped_{n}" for n in range(settings().detect_k)]
    bind_catalogue(
        dataclasses.replace(
            _catalogue(),
            arcs=build_arc_tables(dfo=dict.fromkeys(dropped), base={}, schema={}),
        )
    )
    graph = FakeGraph(
        nodes=_NODES,
        obs={f"{OURS}|{KEN}": [FACET]},
        detect={
            QUERY: {
                "svs": [*dropped, OURS],
                "cosine_scores": [0.9] * len(dropped) + [0.8],
                "types": dict.fromkeys([*dropped, OURS], "StatisticalVariable"),
            }
        },
        un_detect={QUERY: _leg()},
        resolve={"Kenya": KEN},
    )

    assert elected(resolve(graph)) == [OURS]


def test_a_topic_of_superseded_leaves_yields_their_successors(bind_catalogue) -> None:
    bind_catalogue(_catalogue())
    graph = FakeGraph(nodes=_NODES, obs={}, detect={}, resolve={})

    assert expand_topics([_TOPIC], graph=graph) == {SDG: _TOPIC}
    # The cap counts the three superseded leaves the graph holds, merged or dropped, as it
    # counted them when their base provenance was admitted.
    assert expand_topics([_TOPIC], graph=graph, max_members=3) == {SDG: _TOPIC}
    assert expand_topics([_TOPIC], graph=graph, max_members=2) == {}


def test_a_recalled_topic_of_superseded_leaves_answers_from_their_successor(
    bind_catalogue,
) -> None:
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()

    result = resolve(_graph(ours=((_TOPIC, 0.9), (_TOPIC_ALONE, 0.9))), llm=llm)

    assert elected(result) == [SDG]
    (menu,) = llm.prompts
    assert not names(menu, _BASE) and not names(menu, _BASE_ALONE)


def test_a_superseded_topic_holds_its_slot_in_the_cut() -> None:
    """Every leaf of `_TOPIC_ALONE` is superseded with no successor, so the Topic is dropped
    and the hit ranked after it stays out, as it does where the Topic is admitted."""
    pool = [_candidate(_TOPIC_ALONE, 0.9), _candidate(OURS, 0.8)]

    assert admit_candidates(pool, catalogue=_catalogue(), detect_k=1) == ()
    assert [c.dcid for c in admit_candidates(pool, catalogue=_catalogue(), detect_k=2)] == [OURS]


def test_a_superseded_variable_with_no_successor_is_no_candidate(bind_catalogue) -> None:
    catalogue = _catalogue()
    bind_catalogue(catalogue)
    llm = ElectFirstLLM()

    result = resolve(_graph(ours=((_BASE_ALONE, 0.95), (OURS, 0.9)), data=(_BASE_ALONE,)), llm=llm)

    assert standing_dcid(_BASE_ALONE, catalogue=catalogue) is None
    assert result.status == "no_data"
    (menu,) = llm.prompts
    assert OURS in menu and _BASE_ALONE not in menu
    assert _BASE_ALONE not in repr(result)


def test_with_the_un_origin_off_nothing_is_replaced_and_no_un_pass_runs(
    bind_catalogue, caplog
) -> None:
    bind_catalogue(_catalogue(un_system_enabled=False))
    llm = ElectFirstLLM()

    with caplog.at_level(logging.INFO, logger="search.engine.region.pipeline"):
        result = resolve(_graph(un=((SDG, 0.9), (_WHO, 0.8)), data=(SDG, _WHO, _BASE)), llm=llm)

    assert (result.status, result.specs) == ("no_data", ())
    assert llm.prompts == []
    assert "un_pass=skipped:no_un_shapes " in _gap_fill_line(caplog)
    assert [dcid for dcid in (SDG, _WHO, _BASE) if names(repr(result), dcid)] == []


# -- the passes --


def test_our_pass_holds_no_candidate_of_the_un_resolver(bind_catalogue) -> None:
    """The UN resolve returns two candidates that outscore ours, and one is the successor
    our recall also stands a variable as."""
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()

    result = resolve(
        _graph(ours=((OURS, 0.8),), un=((_WHO, 0.95), (SDG, 0.9)), data=(OURS, _WHO, SDG)),
        llm=llm,
    )

    assert elected(result) == [OURS]
    (menu,) = llm.prompts
    assert _WHO not in menu and SDG not in menu


def test_each_passs_candidates_are_scored_by_one_resolver(bind_catalogue, monkeypatch) -> None:
    """`_SDG` reaches our pass through our recall at 0.9 and the UN pass through the UN
    resolve at 0.7, and has no data, so both passes run. Each pass's shapes carry the scores
    its own resolver gave."""
    bind_catalogue(_catalogue())
    derived: list[dict[str, float]] = []
    derive = phase_intake.derive_shapes

    def recording(**kwargs):
        shapes = derive(**kwargs)
        derived.append({sv: s.representative_score for s in shapes for sv in s.sv_arc_facts or {}})
        return shapes

    monkeypatch.setattr(phase_intake, "derive_shapes", recording)

    resolve(_graph(ours=((_BASE, 0.9), (OURS, 0.8)), un=((SDG, 0.7), (_WHO, 0.6)), data=(_WHO,)))

    assert derived == [{SDG: 0.9, OURS: 0.8}, {SDG: 0.7, _WHO: 0.6}]


def test_the_un_pass_does_not_elect_the_transferred_shape_our_pass_found_empty(
    bind_catalogue,
) -> None:
    """`_SDG` has no data. Our pass elects it through our recall; the UN resolve ranks
    it first again, and the UN pass's menu holds `_WHO` alone."""
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()

    result = resolve(_graph(un=((SDG, 0.9), (_WHO, 0.8)), data=(_WHO,)), llm=llm)

    assert elected(result) == [_WHO]
    first, second = llm.prompts
    assert SDG in first
    assert _WHO in second and SDG not in second


def test_our_pass_answers_from_a_held_series_member_recall_did_not_find(
    bind_catalogue,
) -> None:
    """Our pass elects `_SDG`'s shape, which stands for the series the catalogue
    holds, so its population holds `_SDG_FEMALE`, which has data, though only the UN
    resolve recalls it. Our pass answers from it and no UN pass runs."""
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()

    result = resolve(_graph(un=((_SDG_FEMALE, 0.9),), data=(_SDG_FEMALE,)), llm=llm)

    assert elected(result) == [_SDG_FEMALE]
    (menu,) = llm.prompts
    assert SDG in menu


@pytest.mark.parametrize(
    "ours",
    [
        pytest.param(
            ((_BASE, 0.95), (_BASE_VARIANT, 0.9), (OURS, 0.8), (_OURS_LOW, 0.7)), id="merged"
        ),
        pytest.param(
            ((_BASE, 0.95), (_BASE_ALONE, 0.9), (OURS, 0.8), (_OURS_LOW, 0.7)), id="dropped"
        ),
        pytest.param(((_TOPIC, 0.95), (OURS, 0.9), (_OURS_LOW, 0.7)), id="topic-leaves"),
        pytest.param(
            ((_TOPIC, 0.95), (_TOPIC_BASE, 0.95), (OURS, 0.9), (_OURS_LOW, 0.7)),
            id="leaf-of-two-roots",
        ),
        pytest.param(
            ((_BASE_VARIANT, 0.95), (_TOPIC_BASE, 0.95), (OURS, 0.9), (_OURS_LOW, 0.7)),
            id="leaf-standing-as-a-recalled-successor",
        ),
    ],
)
def test_a_superseded_hit_is_read_only_as_its_successor(bind_catalogue, monkeypatch, ours) -> None:
    """A merged or dropped hit, recalled directly or as a Topic leaf, is never read or
    drafted under its own dcid, and every other candidate, `_OURS_LOW` included, is."""
    bind_catalogue(_catalogue())
    llm = ElectFirstLLM()
    graph = _graph(ours=ours, data=(SDG, OURS, _OURS_LOW))
    read: list[str] = []
    arcs = graph.node_arcs_batch
    monkeypatch.setattr(graph, "node_arcs_batch", lambda dcids: read.extend(dcids) or arcs(dcids))
    drafted: list[str] = []
    derive = phase_intake.derive_shapes

    def recording(**kwargs):
        shapes = derive(**kwargs)
        drafted.extend(sv for shape in shapes for sv in shape.sv_arc_facts or {})
        return shapes

    monkeypatch.setattr(phase_intake, "derive_shapes", recording)

    resolve(graph, llm=llm)

    (menu,) = llm.prompts
    assert SDG in menu
    assert _OURS_LOW in menu
    superseded = (_BASE, _BASE_VARIANT, _BASE_ALONE)
    assert [d for d in superseded if d in read or d in drafted or names(menu, d)] == []
    # The control: the reads did reach the confirmed variables.
    assert SDG in read and SDG in drafted


class _PendingUnGraph(FakeGraph):
    """Hands out a UN leg that never settles, as a resolve still running does."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.leg: Future = Future()
        self.leg.set_running_or_notify_cancel()

    def detect_svs(self, query: str) -> Detection:
        return dataclasses.replace(super().detect_svs(query), un=self.leg)


def test_a_un_resolve_that_never_answers_leaves_a_transferred_answer_intact(
    bind_catalogue,
) -> None:
    bind_catalogue(_catalogue())
    settled = resolve(_graph())
    graph = _graph(cls=_PendingUnGraph)

    async def answer() -> RegionResult:
        async with asyncio.timeout(5):
            return await _resolving(graph)

    result = asyncio.run(answer())

    assert elected(result) == [SDG]
    assert _answer(result) == _answer(settled)
    assert "un_system_unavailable" not in [w.code for w in result.warnings]
    assert isinstance(graph, _PendingUnGraph) and not graph.leg.done()


def test_the_bind_prompt_is_unchanged_when_recall_holds_no_superseded_variable(
    bind_catalogue,
) -> None:
    """The same recall under a catalogue with a successor table and a UN resolve that returns
    candidates, and under one with neither."""
    prompts = []
    for catalogue, un in (
        (_catalogue(), ((SDG, 0.95), (_WHO, 0.9))),
        (_catalogue(transfer=False, un_system_enabled=False), ()),
    ):
        bind_catalogue(catalogue)
        llm = ElectFirstLLM()
        resolve(_graph(ours=((OURS, 0.8),), un=un, data=(OURS,)), llm=llm)
        prompts.append(llm.prompts)

    assert prompts[0] == prompts[1]
    assert len(prompts[0]) == 1
