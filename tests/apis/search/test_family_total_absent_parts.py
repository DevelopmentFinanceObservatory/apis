"""A part raises `family_total_absent` only for its Specs."""

from __future__ import annotations

import asyncio

import pytest

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.stated_words_read import StatedWordsOutput
from dfo_apis.search.models.parts.warning_codes import FAMILY_TOTAL_ABSENT, ONLY_ALTERNATE_HAS_DATA
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest, dates_to_request
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.retrieval.materialise import standard_members
from search.engine.conjoin import assemble_region
from search.engine.envelope import now_ms
from search.engine.region.pipeline import resolve_variable
from tests.apis.search import test_equivalent_readings_divert as twins
from tests.apis.search import test_zero_observation_election as reelection
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._replies import NO_RATING
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_KEN = "country/KEN"
_KEN_NODE = {_KEN: {"label": "Kenya", "type": "Country"}}
_OBS = [{"earliestDate": "2015", "latestDate": "2022", "obsCount": 5}]


def _node(label: str, *, meas_prop: str, meas_qual: str | None = None, **constraints: str) -> dict:
    arcs = reelection.statvar_arcs(
        label, pop_type="MortalityEvent", meas_prop=meas_prop, meas_qual=meas_qual
    )
    if constraints:
        arcs["constraintProperties"] = {"nodes": [{"dcid": prop} for prop in constraints]}
        arcs |= {prop: {"nodes": [{"dcid": value}]} for prop, value in constraints.items()}
    return {"label": label, "type": "StatisticalVariable", "arcs": arcs}


class _BindLLM:
    def __init__(self, also_plausible: list[int] | None):
        self._also_plausible = also_plausible

    async def generate_structured(self, *, prompt, system, schema):
        if schema is StatedWordsOutput:
            return NO_RATING
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, bindings=[], also_plausible=self._also_plausible), None


def _resolve(
    query: str,
    nodes: dict[str, dict],
    *,
    binder: Binder | None = None,
    scores: list[float],
    with_data: dict[str, dict],
    also_plausible: list[int] | None = None,
):
    graph = FakeGraph(
        nodes={**_KEN_NODE, **nodes},
        detect={query: {"svs": list(nodes), "cosine_scores": scores}},
        resolve={"Kenya": _KEN},
        obs={f"{sv}|{_KEN}": [facet] for sv, facet in with_data.items()},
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
            binder=binder,
            llm=_BindLLM(also_plausible),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def _family_notes(result) -> list[str]:
    return [w.message for w in result.warnings if w.code == FAMILY_TOTAL_ABSENT]


def _sentence(result, query: str) -> str:
    response = assemble_region(
        result,
        query=query,
        extra_warnings=[],
        start_ms=now_ms(),
        engine_build="test",
        max_candidates=5,
    )
    return response.parts[0].spec.resolved.rendered_sentence or ""


def _stat_vars(spec) -> list[str]:
    return [sv.ref.ref for sv in spec.resolved.members]


@pytest.fixture
def status_reads_not_declared(monkeypatch):
    monkeypatch.setattr(
        standard_members, "absent_readings", lambda _index: {"fixtureStatus": "not_declared"}
    )


# The rate shape has a total without data, so a rate Spec names the narrower member.
_COUNT = "TESTFIXTURE/Deaths/Count"
_RATE = "TESTFIXTURE/Deaths/Rate"
_RATE_DISABLED = "TESTFIXTURE/Deaths/Rate_Disabled"
_RATE_NODES = {
    _RATE: _node("Death rate", meas_prop="fixtureRate"),
    _RATE_DISABLED: _node(
        "Death rate, disabled", meas_prop="fixtureRate", fixtureStatus="Disabled"
    ),
}
_RATE_NOTE = "No data for Death rate was found for Kenya, so the answer shows Death rate, disabled."


def test_a_definite_part_warns_and_its_sentence_does_not(status_reads_not_declared):
    result = _resolve(
        "deaths", _RATE_NODES, scores=[0.9, 0.85], with_data={_RATE_DISABLED: _OBS[0]}
    )

    assert result.status == "definite", result
    assert _stat_vars(result.specs[0]) == [_RATE_DISABLED]
    assert _family_notes(result) == [_RATE_NOTE]
    assert _RATE_NOTE not in _sentence(result, "deaths")


def _resolve_rate_in(
    date_request: DateRequest | None,
    *,
    total: tuple[int, int] = (2000, 2010),
    narrower: tuple[int, int] = (2015, 2022),
    total_years: tuple[int, ...] | None = None,
):
    obs = {
        f"{sv}|{_KEN}": [
            {"earliestDate": str(first), "latestDate": str(last), "obsCount": last - first + 1}
        ]
        for sv, (first, last) in ((_RATE, total), (_RATE_DISABLED, narrower))
    }
    if total_years is not None:
        obs[f"{_RATE}|{_KEN}"] = [
            {
                "earliestDate": str(min(total_years)),
                "latestDate": str(max(total_years)),
                "obsCount": len(total_years),
                "dates": [str(y) for y in total_years],
                "values": [1.0] * len(total_years),
            }
        ]
    graph = FakeGraph(
        nodes={**_KEN_NODE, **_RATE_NODES},
        detect={"deaths": {"svs": list(_RATE_NODES), "cosine_scores": [0.9, 0.85]}},
        resolve={"Kenya": _KEN},
        obs=obs,
    )
    return asyncio.run(
        resolve_variable(
            "deaths",
            identity_version="spec1",
            entities=["Kenya"],
            date_request=date_request,
            detect_query="deaths",
            role_query="deaths",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_BindLLM(None),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )


def _years(start: int, end: int) -> DateRequest:
    return DateRequest(window=TimeWindow(start_year=start, end_year=end), latest=False)


def test_a_total_with_data_only_outside_the_years_asked_is_said_to_lack_data_in_them(
    status_reads_not_declared,
):
    dateless = _resolve_rate_in(None)
    assert dateless.status == "definite", dateless
    assert _stat_vars(dateless.specs[0]) == [_RATE]
    assert _family_notes(dateless) == []

    inside = _resolve_rate_in(_years(2015, 2020))
    assert inside.status == "definite", inside
    assert _stat_vars(inside.specs[0]) == [_RATE_DISABLED]
    assert _family_notes(inside) == [
        "No data for Death rate was found for Kenya in the years asked, so the answer shows "
        "Death rate, disabled."
    ]

    between = _resolve_rate_in(_years(2011, 2014))
    assert (between.status, between.no_data_reason) == ("no_data", "no_observations")
    assert between.window_gap_fact is not None
    assert _family_notes(between) == []


@pytest.mark.parametrize(
    "total_years",
    [None, (*range(2000, 2019), 2030)],
    ids=["recorded", "recorded_and_projected"],
)
def test_a_trailing_span_starts_after_the_years_of_the_total_it_passed_over(
    status_reads_not_declared, total_years: tuple[int, ...] | None
):
    """The narrower member answers a trailing span, and its range must start after the total's last
    year so the stated range resolves to the same Spec.
    """
    dates, _warning = parse_time_text("the last five years", current_year=2026)
    held = {"total": (2000, 2018), "narrower": (2000, 2022), "total_years": total_years}
    trailing = _resolve_rate_in(dates_to_request(dates), **held)
    assert trailing.status == "definite", trailing
    window = trailing.specs[0].definition.identity.requested_window
    plain = _resolve_rate_in(_years(window.start_year, window.end_year), **held)

    assert trailing.specs[0] == plain.specs[0]
    assert _stat_vars(trailing.specs[0]) == [_RATE_DISABLED]
    assert (window.start_year, window.end_year) == (2019, 2022)


def test_an_alternate_candidate_whose_total_has_no_data_warns(status_reads_not_declared):
    result = _resolve(
        "deaths",
        {_COUNT: _node("Count", meas_prop="fixtureCount"), **_RATE_NODES},
        scores=[0.9, 0.85, 0.8],
        with_data={_COUNT: _OBS[0], _RATE_DISABLED: _OBS[0]},
        also_plausible=[1],
    )

    assert result.status == "candidates", result
    assert _family_notes(result) == [_RATE_NOTE]


def test_a_no_data_part_warns_for_the_alternate_it_holds_and_not_for_the_elected_member(
    status_reads_not_declared,
):
    result = _resolve(
        "deaths",
        {
            "EL_M": _node("Deaths, male", meas_prop="fixtureCount", gender="Male"),
            "EL_F": _node("Deaths, female", meas_prop="fixtureCount", gender="Female"),
            **_RATE_NODES,
        },
        scores=[0.9, 0.89, 0.85, 0.8],
        with_data={_RATE_DISABLED: _OBS[0]},
        also_plausible=[1],
        binder=ReplyBinder(),
    )

    assert result.status == "no_data", result
    assert result.gate == ONLY_ALTERNATE_HAS_DATA
    assert result.alternate_match is not None
    assert _stat_vars(result.alternate_match) == [_RATE_DISABLED]
    assert [ref.ref for ref in result.elected_stat_vars or []] == ["EL_M"]
    assert _family_notes(result) == [_RATE_NOTE]


def test_a_reelected_sibling_drops_the_first_shapes_warning_and_note():
    query = reelection.QUERY
    result = _resolve(
        query,
        {
            "EL_M": _node("Deaths, male", meas_prop="count", gender="Male"),
            "EL_F": _node("Deaths, female", meas_prop="count", gender="Female"),
            "SIB": _node("Estimated deaths", meas_prop="count", meas_qual="Estimated"),
        },
        scores=[0.90, 0.89, 0.85],
        with_data={"SIB": _OBS[0]},
    )

    assert result.status == "definite", result
    assert _stat_vars(result.specs[0]) == ["SIB"]
    assert _family_notes(result) == []
    assert "Deaths, male" not in _sentence(result, query)


# The alternate shape has a root without data and the registry twin of the elected series.
_SDG_ROOT = "sdg/SH_DYN_MORT_ROOT"
_TWIN_NODES = {
    twins.MORT_WB: twins.node("Person", "mortalityWorldBank"),
    _SDG_ROOT: {
        "label": "SDG mortality",
        "type": "StatisticalVariable",
        "arcs": twins.arcs(pop_type="Person", meas_prop="mortalitySdg"),
    },
    twins.MORT_SDG: {
        "label": "SDG under-five mortality",
        "type": "StatisticalVariable",
        "arcs": {
            **twins.arcs(pop_type="Person", meas_prop="mortalitySdg"),
            "constraintProperties": {"nodes": [{"dcid": "fixtureStatus"}]},
            "fixtureStatus": {"nodes": [{"dcid": "Y0T4"}]},
        },
    },
}
_TWIN_DATA = {
    twins.MORT_WB: twins.facet(provenance_id="source/WorldBank"),
    twins.MORT_SDG: twins.facet(provenance_id="source/SDG"),
}
_TWIN_QUERY = "indicators in Kenya"


def test_a_twin_moved_to_equivalent_readings_takes_its_warning_and_note(
    status_reads_not_declared,
):
    result = _resolve(
        _TWIN_QUERY,
        _TWIN_NODES,
        scores=[0.9, 0.88, 0.8],
        with_data=_TWIN_DATA,
        also_plausible=[1],
    )

    assert result.status == "definite", result
    (spec,) = result.specs
    assert _stat_vars(spec) == [twins.MORT_WB]
    assert [_stat_vars(twin) for twin in spec.resolved.equivalent_readings or []] == [
        [twins.MORT_SDG]
    ]
    assert _family_notes(result) == []
    assert "SDG" not in _sentence(result, _TWIN_QUERY)


def test_a_candidates_part_warns_for_its_candidates_and_not_for_a_diverted_twin(
    status_reads_not_declared,
):
    result = _resolve(
        _TWIN_QUERY,
        {**_TWIN_NODES, **_RATE_NODES},
        scores=[0.9, 0.88, 0.8, 0.79, 0.78],
        with_data={**_TWIN_DATA, _RATE_DISABLED: _OBS[0]},
        also_plausible=[1, 2],
    )

    assert result.status == "candidates", result
    assert [_stat_vars(spec) for spec in result.specs] == [[twins.MORT_WB], [_RATE_DISABLED]]
    assert _family_notes(result) == [_RATE_NOTE]
