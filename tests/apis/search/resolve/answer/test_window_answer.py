"""The window answer on every route: a population holding data at the place with no point in
the years read answers `no_observations`, and its part departs as `year_unavailable`, naming
the years read and the span the series runs (`read_plan.window_gap`,
`engine.departures.window_gap_fact`). Engine tests
pin today to 2026, so an open end reads to 2026."""

from __future__ import annotations

import asyncio
import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import pytest

import dfo_apis.search.models.terms.scope_window
import dfo_apis.search.resolve.facets.trailing as trailing_module
import dfo_apis.search.resolve.grounding.related_read as related_read_module
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.models.doors.response import Part
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.scope_window import ScopeWindowSettings
from dfo_apis.search.reading.model_reads.extracted import DateRequest, dates_to_request
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.render.plan import render_sentence
from dfo_apis.search.resolve.answer import definite_answer, phase_answer
from dfo_apis.search.resolve.facets.filters import FacetAdmission, FilteredAnswer
from dfo_apis.search.resolve.facets.trailing import settle_trailing
from dfo_apis.search.resolve.grounding.ground import requested_window_from_date_request
from dfo_apis.search.resolve.parts.conjoin import _build_part
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.materialise.results import Materialised, MemberPopulation
from dfo_apis.search.retrieval.materialise.role_resolve import zero_observation_carrier
from dfo_apis.search.retrieval.materialise.standard import newest_year_ahead, no_data_in_years
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.held_back import held_back, held_runs
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan
from dfo_apis.search.retrieval.plans.plan_series import PlanSeries
from dfo_apis.search.retrieval.plans.read_plan import plan_standard
from dfo_apis.search.retrieval.units.conversion import ConversionPeriod
from dfo_apis.search.retrieval.units.departures import DepartureFact
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from tests.apis.search.resolve.answer.candidates import (
    test_place_scope_default as place_scope_default,
)
from tests.apis.search.resolve.parts import test_role_bearing_pipeline_e2e as role_bearing
from tests.apis.search.support._binders import ReplyBinder, elected_reply
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    dev_provenance_nodes,
    documenting,
)
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PERSON = "Count_Person"
_HOUSEHOLD = "Count_Household"
_ZETA = "country/ZZZ"


def _since(year: int) -> DateRequest:
    return DateRequest(window=TimeWindow(start_year=year, end_year=None), latest=False)


def _between(start: int, end: int) -> DateRequest:
    return DateRequest(window=TimeWindow(start_year=start, end_year=end), latest=False)


def _part(result: RegionResult) -> Part:
    return _build_part(
        result,
        representative=result,
        folded=False,
        max_candidates=5,
        include_observations=False,
        include_skills=False,
        skills_index=None,
        envelope_warnings=[],
    )


def _sentence(result: RegionResult) -> str:
    sentence = _part(result).rendered_sentence
    assert sentence is not None
    return sentence


def _assert_window_answer(result: RegionResult, asked: str, data_years: tuple[int, int]) -> None:
    """The answer is `no_observations` for the window, and its part's one departure is the
    `year_unavailable` fact naming the years asked and the span the series runs."""
    assert result.status == "no_data"
    assert result.no_data_reason == "no_observations"
    assert result.gate is None
    fact = result.window_gap_fact
    assert fact is not None
    assert (fact.code, fact.asked, fact.data_years) == ("year_unavailable", asked, data_years)
    part = _part(result)
    assert [(d.code, d.binding_ref, d.asked) for d in part.departures] == [
        ("year_unavailable", "when:", asked)
    ]
    assert all(token.kind != "note" for token in part.sentence_plan or [])


class _BindLLM:
    """Elects shape 0 with no bindings, naming `also` as also plausible."""

    def __init__(self, also: list[int] | None = None) -> None:
        self.also = also

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        return elected_reply(0, also_plausible=self.also), None


def _count_arcs(population_type: str) -> dict:
    return {
        "populationType": {"nodes": [{"dcid": population_type}]},
        "measuredProperty": {"nodes": [{"dcid": "count"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
    }


def _facet(facet_id: str, years: range, method: str | None = None) -> dict:
    facet = {
        "facetId": facet_id,
        "provenanceId": "dc/base/WDI",
        "earliestDate": str(years[0]),
        "latestDate": str(years[-1]),
        "obsCount": len(years),
        "dates": [str(y) for y in years],
        "values": [1.0] * len(years),
    }
    if method:
        facet["measurementMethod"] = method
    return facet


def _standard_answer(
    person: list[dict],
    date_request: DateRequest,
    *,
    binder: Binder | None = None,
    household: list[dict] | None = None,
    also: list[int] | None = None,
) -> RegionResult:
    """Resolve "population of zeta" over the Count_Person shape, and the Count_Household
    shape too when `household` is given."""
    nodes = {
        _PERSON: {
            "label": "Population",
            "type": "StatisticalVariable",
            "arcs": _count_arcs("Person"),
        },
        _ZETA: {"label": "Zeta", "type": "Country"},
    }
    obs = {f"{_PERSON}|{_ZETA}": person}
    svs = [_PERSON]
    if household is not None:
        nodes[_HOUSEHOLD] = {
            "label": "Households",
            "type": "StatisticalVariable",
            "arcs": _count_arcs("Household"),
        }
        obs[f"{_HOUSEHOLD}|{_ZETA}"] = household
        svs.append(_HOUSEHOLD)
    graph = FakeGraph(
        nodes=nodes, obs=obs, detect={"population": {"svs": svs}}, resolve={"Zeta": _ZETA}
    )
    return asyncio.run(
        resolve_variable(
            "population of zeta",
            entities=["Zeta"],
            date_request=date_request,
            detect_query="population",
            role_query="population of zeta",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=binder,
            llm=_BindLLM(also),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=empty_coverage_snapshot(),
        )
    )


@pytest.mark.parametrize(
    ("date_request", "years"),
    [(_since(2020), "2020 to 2026"), (_between(2020, 2025), "2020 to 2025")],
    ids=["since", "closed"],
)
def test_standard_years_inside_the_span_name_the_span(date_request: DateRequest, years: str):
    """Recorded to 2019 and projected from 2028, the place holds no point in the years read.
    The note names the span of the series a dateless answer serves, the recorded facet's
    2010 to 2019, which outranks the projection."""
    projected = [_facet("fA", range(2010, 2020)), _facet("fC", range(2028, 2031), "Estimated")]
    result = _standard_answer(projected, date_request)
    _assert_window_answer(result, years, (2010, 2019))
    dateless = _standard_answer(projected, None)
    assert ", 2010 to 2019" in render_sentence(dateless.specs[0])


@pytest.mark.parametrize("also", [None, [1]], ids=["tie", "also_plausible"])
def test_a_second_shape_with_no_data_leaves_the_window_answer_standing(also: list[int] | None):
    """Two shapes recalled: Households, elected, holds 2000 to 2004 at Zeta and Population
    holds nothing there, so no alternate survives and the elected shape answers for the
    window."""
    result = _standard_answer(
        [], _since(2025), household=[_facet("fH", range(2000, 2005))], also=also
    )
    _assert_window_answer(result, "2025 to 2026", (2000, 2004))


def test_a_window_answer_showing_an_alternate_with_data_states_no_year_departure():
    """Households, elected, holds 2000 to 2004 at Zeta and Population, nominated, holds 2025
    and 2026: the answer shows Population as the reading riding on the refusal, which holds
    the years asked, so the part carries no `year_unavailable` departure for the elected
    series."""
    result = _standard_answer(
        [_facet("fP", range(2025, 2027))],
        _since(2025),
        household=[_facet("fH", range(2000, 2005))],
        also=[1],
        binder=ReplyBinder(),
    )
    assert result.no_data_reason == "no_observations"
    assert result.gate == "only_alternate_has_data"
    assert result.window_gap_fact is not None
    part = _part(result)
    assert [d.code for d in part.departures] == []
    assert _sentence(result) == (
        'No data for "population of zeta". Data exists for Zeta\'s population, 2025 to 2026. '
        "Check that it measures what you asked for."
    )


_FLOW = role_bearing.SV_DCID
_ALAND = "country/AAA"
_CREDITOR = "country/CRA"
_OTHER_CREDITOR = "country/CRB"
_FLOW_FACETS = {"f1": ("dc/base/Ids", None), "f3": ("dc/base/Ids", "Estimated")}


def _role_answer(
    monkeypatch,
    search_settings,
    held: dict[str, range],
    date_request: DateRequest,
    *,
    bulk: bool,
    discovered: bool,
    other_creditor: range = range(0),
) -> RegionResult:
    """Resolve a creditor's flows to Aland, named or discovered, per pair or bulk, over
    coverage rows holding each facet in `held` for its years, and a second creditor's
    flows under `f1` in `other_creditor`."""
    search_settings(obs_preview_max_pairs=1 if bulk else 120)
    rows = [(_FLOW, fid, _CREDITOR, _ALAND, list(years)) for fid, years in held.items()]
    if other_creditor:
        rows.append((_FLOW, "f1", _OTHER_CREDITOR, _ALAND, list(other_creditor)))
    index = patch_coverage(
        monkeypatch,
        rows,
        role_names={_FLOW: RoleNames(donor="creditor", recipient="debtor")},
        facet_metadata={
            fid: FacetMetadata(provenance_id=p, measurement_method=m)
            for fid, (p, m) in _FLOW_FACETS.items()
        },
    )
    return role_bearing.run(
        entities=[] if discovered else ["Aland"],
        sv_dcid=_FLOW,
        sv_arcs=role_bearing.declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Aland": _ALAND},
        sv_score=0.9,
        role_query="debt flows" if discovered else "debt flows to Aland",
        sdmx=FakeSdmxClient(observations={}, availability={}),
        provenance_labels={"dc/base/Ids": "IDS"},
        date_request=date_request,
        coverage=FakeCoverageService(index).snapshot(),
        variable_text="test flow",
    )


@pytest.mark.parametrize(
    ("date_request", "years"),
    [(_since(2021), "2021 to 2026"), (_between(2021, 2025), "2021 to 2025")],
    ids=["since", "closed"],
)
@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
@pytest.mark.parametrize("discovered", [False, True], ids=["named", "discovered"])
def test_role_years_inside_the_span_name_the_span(
    monkeypatch, search_settings, date_request: DateRequest, years: str, bulk, discovered
):
    """A creditor's flows to Aland are recorded 2010 to 2020 and projected 2028 to 2030.
    Named or discovered, per pair or bulk, the years read hold no point. The note names the
    span of the series a dateless answer serves, the recorded facet's 2010 to 2020."""
    held = {"f1": range(2010, 2021), "f3": range(2028, 2031)}
    result = _role_answer(
        monkeypatch, search_settings, held, date_request, bulk=bulk, discovered=discovered
    )
    _assert_window_answer(result, years, (2010, 2020))
    dateless = _role_answer(
        monkeypatch, search_settings, held, None, bulk=bulk, discovered=discovered
    )
    assert ", 2010 to 2020" in render_sentence(dateless.specs[0])


_BLAND = "country/BBB"
_ALPHA, _BETA = "dc/base/Alphaware", "dc/base/Betaware"
# What Aland and Bland hold from two sources, as (source, years) per place.
_TWO_PLACE_HOLDINGS = {
    "overlap": {
        _ALAND: [(_ALPHA, range(2010, 2021)), (_BETA, range(2015, 2025))],
        _BLAND: [(_ALPHA, range(2012, 2019)), (_BETA, range(2016, 2025))],
    },
    "split": {
        _ALAND: [(_ALPHA, range(2005, 2023)), (_BETA, range(2019, 2022))],
        _BLAND: [(_BETA, range(2000, 2024)), (_ALPHA, range(2018, 2021))],
    },
    "one_each": {_ALAND: [(_ALPHA, range(2010, 2021))], _BLAND: [(_BETA, range(2000, 2016))]},
}


def _two_place_answer(
    monkeypatch, search_settings, holdings: str, date_request: DateRequest | None, *, route: str
) -> RegionResult:
    """Aland and Bland on the standard route, or as a creditor's debtors, named or
    discovered, each read per pair."""
    held = _TWO_PLACE_HOLDINGS[holdings]
    if route == "standard":
        graph = FakeGraph(
            nodes={
                _PERSON: {
                    "label": "Population",
                    "type": "StatisticalVariable",
                    "arcs": _count_arcs("Person"),
                },
                _ALAND: {"label": "Aland", "type": "Country"},
                _BLAND: {"label": "Bland", "type": "Country"},
                _ALPHA: {"label": "Alphaware"},
                _BETA: {"label": "Betaware"},
            },
            obs={
                f"{_PERSON}|{place}": [
                    {**_facet(source, years), "provenanceId": source} for source, years in facets
                ]
                for place, facets in held.items()
            },
            detect={"population": {"svs": [_PERSON]}},
            resolve={"Aland": _ALAND, "Bland": _BLAND},
        )
        return asyncio.run(
            resolve_variable(
                "population of Aland and Bland",
                entities=["Aland", "Bland"],
                date_request=date_request,
                detect_query="population",
                role_query="population of Aland and Bland",
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=_BindLLM(),
                base_timing={},
                sdmx=FakeSdmxClient(
                    observations={}, availability={}, scope_availability=graph.scope_availability
                ),
                coverage=empty_coverage_snapshot(),
            )
        )
    search_settings(obs_preview_max_pairs=120)
    index = patch_coverage(
        monkeypatch,
        [
            (_FLOW, source, _CREDITOR, place, list(years))
            for place, facets in held.items()
            for source, years in facets
        ],
        role_names={_FLOW: RoleNames(donor="creditor", recipient="debtor")},
        facet_metadata={source: FacetMetadata(provenance_id=source) for source in (_ALPHA, _BETA)},
    )
    discovered = route == "discovered"
    return role_bearing.run(
        entities=[] if discovered else ["Aland", "Bland"],
        sv_dcid=_FLOW,
        sv_arcs=role_bearing.declaring_arcs(observation_properties=["creditor", "debtor"]),
        resolve={"Aland": _ALAND, "Bland": _BLAND},
        sv_score=0.9,
        role_query="debt flows" if discovered else "debt flows to Aland and Bland",
        sdmx=FakeSdmxClient(observations={}, availability={}),
        provenance_labels={_ALPHA: "Alphaware", _BETA: "Betaware"},
        date_request=date_request,
        coverage=FakeCoverageService(index).snapshot(),
    )


@pytest.mark.parametrize("holdings", list(_TWO_PLACE_HOLDINGS))
@pytest.mark.parametrize("route", ["standard", "named", "discovered"])
def test_at_two_places_the_window_note_names_the_span_the_dateless_answer_states(
    monkeypatch, search_settings, route: str, holdings: str
):
    """Whatever two places hold from two sources, on every route, a window past all their
    data answers `no_observations` naming the span the same answer states with the window
    removed: the years of the one source the variable serves across both places."""
    dateless = _two_place_answer(monkeypatch, search_settings, holdings, None, route=route)
    assert dateless.status == "definite", dateless.no_data_reason
    (stat_var,) = dateless.specs[0].resolved.members
    assert stat_var.data_date_range is not None
    start, end = stat_var.data_date_range.start, stat_var.data_date_range.end

    windowed = _two_place_answer(monkeypatch, search_settings, holdings, _since(2028), route=route)

    _assert_window_answer(windowed, "2028 or later", (int(start), int(end)))


# Rows to 2030 give the coverage horizon two mask words, 1960 to 2087, as production sizes it.
_ASKED_PAST_THE_HORIZON = {
    "since_2040": (_since(2040), "2040 or later"),
    "until_2005": (DateRequest(window=TimeWindow(end_year=2005), latest=False), "2005 or earlier"),
    "in_1950": (_between(1950, 1950), "1950"),
    "in_2090": (_between(2090, 2090), "2090"),
}


@pytest.mark.parametrize("asked", list(_ASKED_PAST_THE_HORIZON))
@pytest.mark.parametrize("route", ["standard", "named", "discovered", "named_bulk"])
def test_every_route_names_the_years_asked_not_the_coverage_horizon(
    monkeypatch, search_settings, asked: str, route: str
):
    """A series running 2010 to 2030: the note names the years asked, open bounds open, on
    every route. A role read's years are floored and capped at the coverage horizon, which
    the note never states, and years wholly outside it still answer for the window."""
    date_request, years = _ASKED_PAST_THE_HORIZON[asked]
    if route == "standard":
        result = _standard_answer([_facet("fA", range(2010, 2031))], date_request)
    else:
        result = _role_answer(
            monkeypatch,
            search_settings,
            {"f1": range(2010, 2031)},
            date_request,
            bulk=route == "named_bulk",
            discovered=route == "discovered",
        )
    _assert_window_answer(result, years, (2010, 2030))


_LATEST = DateRequest(window=None, latest=True)


@pytest.mark.parametrize("date_request", [_LATEST, None], ids=["latest", "dateless"])
def test_held_data_under_a_latest_or_dateless_read_makes_no_window_answer(
    date_request: DateRequest | None,
):
    """Only a range leaves data outside the years read. Handed held facets under a latest or
    every-date read, each carrier is the flagged-unavailable one, with no gap to state."""
    held = [Facet(obs_count=3, earliest_date="2010", latest_date="2012")]
    role_carrier = zero_observation_carrier(
        surviving_svs=[_FLOW],
        member_facts={},
        bound_values={},
        date_request=date_request,
        open_origin_dcids=None,
        roles_unverified=False,
        bindings_admitted=1,
        bindings_admitted_dcids=(_FLOW,),
        member_population_exact=True,
        held_outside_years={_FLOW: held},
        dateless_plan=None,
        open_axes=frozenset(),
    )
    standard_carrier = no_data_in_years(
        (_PERSON, held, None),
        dateless_plan=plan_standard(
            {}, members=[_PERSON], years=None, declared=NO_DECLARED_POLICIES
        ),
        date_request=date_request,
        default_scope_probe=False,
        member_facts={},
        population=MemberPopulation(admitted=1, admitted_dcids=(_PERSON,), confirmed=1, exact=True),
        family_total_absent=None,
    )
    for carrier in (role_carrier, standard_carrier):
        assert carrier.available_at_place is False
        assert carrier.window_gap is None


def test_a_scope_defaulted_answer_names_the_span_its_places_run():
    """With no place named, the scope defaults to every country. Two countries hold data to
    2019 and 2015, so 2022 to 2024 holds no point at any of them."""

    def facet(years: range) -> dict:
        return {
            "facetId": "fW",
            "provenanceId": place_scope_default.OBS_PROVENANCE,
            "earliestDate": str(years[0]),
            "latestDate": str(years[-1]),
            "obsCount": len(years),
            "dates": [str(y) for y in years],
            "values": [1.0] * len(years),
        }

    result = place_scope_default.run(
        graph=place_scope_default.make_graph(
            obs={
                f"{place_scope_default.SV}|country/A1": [facet(range(2010, 2020))],
                f"{place_scope_default.SV}|country/A2": [facet(range(2010, 2016))],
            }
        ),
        date_request=_between(2022, 2024),
    )

    _assert_window_answer(result, "2022 to 2024", (2010, 2019))


def _trailing(text: str) -> DateRequest:
    """The request a span counted back from 2026 reads as (`time_bind`, `dates_to_request`)."""
    dates, _warning = parse_time_text(text, current_year=2026)
    request = dates_to_request(dates)
    assert request is not None and request.trailing is not None
    return request


def _trailing_answer(monkeypatch, search_settings, route: str, years: range, text: str):
    """Resolve `text` over a series holding `years`, on the standard route or a named
    creditor's flows per pair or in bulk."""
    if route == "standard":
        return _standard_answer([_facet("fA", years)], _trailing(text))
    return _role_answer(
        monkeypatch,
        search_settings,
        {"f1": years},
        _trailing(text),
        bulk=route == "named_bulk",
        discovered=False,
    )


def _read_years(result: RegionResult) -> tuple[int | None, int | None]:
    """The range the answer's Spec states and the years its StatVar serves."""
    window = result.specs[0].definition.identity.requested_window
    assert window.kind == "range"
    served = result.specs[0].resolved.members[0].data_date_range
    assert served is not None and served.start is not None and served.end is not None
    assert (int(served.start[:4]), int(served.end[:4])) == (window.start_year, window.end_year)
    return window.start_year, window.end_year


@pytest.mark.parametrize("route", ["standard", "named", "named_bulk"])
@pytest.mark.parametrize(
    ("text", "years"),
    [
        ("the last five years", (2020, 2024)),
        ("the past year", (2024, 2024)),
        ("the last 12 months", (2024, 2024)),
    ],
)
def test_a_trailing_span_reads_the_newest_years_the_data_holds(
    monkeypatch, search_settings, route: str, text: str, years: tuple[int, int]
):
    """A series ending in 2024 answers "the last five years" with 2020 to 2024, and "the
    past year" and "the last 12 months" with 2024: the Spec states the years read as a plain
    range its sentence names, and the part departs nothing."""
    result = _trailing_answer(monkeypatch, search_settings, route, range(2000, 2025), text)
    assert result.status == "definite"
    assert _read_years(result) == years
    first, last = years
    named = f" in {last}." if first == last else f", {first} to {last}."
    assert named in render_sentence(result.specs[0])
    assert _part(result).departures == []


@pytest.mark.parametrize("route", ["standard", "named", "named_bulk"])
def test_a_stale_series_answers_a_trailing_span_with_a_departure_naming_its_newest_year(
    monkeypatch, search_settings, route: str
):
    """A series ending in 2022, four years before 2026, answers "the last five years" with
    its newest five years and departs `year_unavailable`, naming 2022."""
    result = _trailing_answer(
        monkeypatch, search_settings, route, range(2000, 2023), "the last five years"
    )
    assert result.status == "definite"
    assert _read_years(result) == (2018, 2022)
    departures = _part(result).departures
    assert [(d.code, d.binding_ref, d.asked) for d in departures] == [
        ("year_unavailable", "when:", "2022 to 2026")
    ]
    assert "ends in 2022" in departures[0].text


@pytest.mark.parametrize("route", ["standard", "named", "named_bulk"])
@pytest.mark.parametrize("last", [2010, 2016, 2018])
def test_a_series_that_ended_long_ago_holds_no_trailing_span(
    monkeypatch, search_settings, route: str, last: int
):
    """A series whose newest year lies before 2019 holds no point in "the last five years" or
    the three years before them, so the answer is the window answer, naming the years the
    words cover. One ending in 2016 or 2018 lies inside the wider years the request reads to
    confirm its members, and answers as one ending in 2010 does."""
    result = _trailing_answer(
        monkeypatch, search_settings, route, range(2000, last + 1), "the last five years"
    )
    _assert_window_answer(result, "2022 to 2026", (2000, last))


@pytest.mark.parametrize("route", ["named", "named_bulk"])
def test_the_year_cap_counts_the_years_a_trailing_span_asks_for(
    monkeypatch, search_settings, route: str
):
    """Under a five-year cap, "the last five years" reads eight years before the answer
    settles and answers its five newest."""
    monkeypatch.setattr(
        dfo_apis.search.models.terms.scope_window,
        "SETTINGS",
        ScopeWindowSettings(scope_max_window_years=5),
    )
    result = _trailing_answer(
        monkeypatch, search_settings, route, range(2000, 2025), "the last five years"
    )
    assert result.status == "definite"
    assert _read_years(result) == (2020, 2024)


@pytest.mark.parametrize("bulk", [False, True], ids=["per_pair", "bulk"])
def test_a_stale_trailing_answer_on_discovered_creditors_serves_what_its_range_serves(
    monkeypatch, search_settings, bulk: bool
):
    """Creditor A's flows to Aland run 2000 to 2022 and creditor B's hold 2018 alone.
    "The last five years" in 2026 confirms creditors over 2015 to 2026, every span ending in
    2019 to 2026, so the answer settles on 2018 to 2022 serving both. The plain range its
    Spec states resolves to the same Spec, with the same creditors, series and rows."""
    trailing = _role_answer(
        monkeypatch,
        search_settings,
        {"f1": range(2000, 2023)},
        _trailing("the last five years"),
        bulk=bulk,
        discovered=True,
        other_creditor=range(2018, 2019),
    )
    window = trailing.specs[0].definition.identity.requested_window
    plain = _role_answer(
        monkeypatch,
        search_settings,
        {"f1": range(2000, 2023)},
        DateRequest(
            window=TimeWindow(start_year=window.start_year, end_year=window.end_year),
            latest=False,
        ),
        bulk=bulk,
        discovered=True,
        other_creditor=range(2018, 2019),
    )

    assert trailing.specs[0] == plain.specs[0]
    assert (window.start_year, window.end_year) == (2018, 2022)
    assert trailing.specs[0].resolved.download is not None
    assert trailing.specs[0].resolved.download.series == 2
    assert [(d.code, d.asked, d.shown) for d in _part(trailing).departures] == [
        ("year_unavailable", "2022 to 2026", "2018 to 2022")
    ]


@pytest.mark.parametrize("bulk", [False, True], ids=["named", "named_bulk"])
def test_a_trailing_span_reaching_below_the_role_read_floor_starts_at_it(
    monkeypatch, search_settings, bulk: bool
):
    """A creditor's flows to Aland run 1961 to 1995. "The last 40 years" in 2026 settles on
    1995, whose 40 years reach back to 1956, below the 1960 a role read starts from, so the
    answer reads 1960 to 1995: the range a resubmit of its Spec reads, which resolves to the
    same Spec."""
    trailing = _role_answer(
        monkeypatch,
        search_settings,
        {"f1": range(1961, 1996)},
        _trailing("the last 40 years"),
        bulk=bulk,
        discovered=False,
    )
    assert trailing.status == "definite", (trailing.status, trailing.no_data_reason)
    window = trailing.specs[0].definition.identity.requested_window
    assert (window.start_year, window.end_year) == (1960, 1995)
    plain = _role_answer(
        monkeypatch,
        search_settings,
        {"f1": range(1961, 1996)},
        DateRequest(window=TimeWindow(start_year=1960, end_year=1995), latest=False),
        bulk=bulk,
        discovered=False,
    )
    assert trailing.specs[0] == plain.specs[0]


def test_a_trailing_answer_reads_its_related_measures_over_its_settled_years(monkeypatch):
    """The answer's related measures are read once, over the five years it settles on, and
    never over the wider years it read before settling."""
    windows: list[object] = []
    read = related_read_module.read_related

    def recording(**kwargs):
        windows.append(kwargs["window"])
        return read(**kwargs)

    monkeypatch.setattr(related_read_module, "read_related", recording)
    result = _standard_answer([_facet("fA", range(2000, 2025))], _trailing("the last five years"))

    assert result.status == "definite"
    assert windows == [TimeWindow(start_year=2020, end_year=2024)]


_FLOW_B = "TEST/Flow_B"


def _yearly(years: range) -> Facet:
    return Facet(
        obs_count=len(years),
        earliest_date=str(years[0]),
        latest_date=str(years[-1]),
        facet_id="f1",
        provenance_id="dc/base/Ids",
        unit="CurrencyEUR",
        dates=tuple(str(y) for y in years),
    )


def test_a_trailing_role_answer_keeps_a_member_its_unit_admission_empties():
    """Two flows from a creditor to Aland, each held 2000 to 2024. Unit admission leaves the
    second flow out of the answered plan. Settling "the last five years" on 2020 to 2024
    keeps both flows and counts both, as a role read of 2020 to 2024 confirms both before
    admission and lists them."""
    roles = (("creditor", _CREDITOR), ("debtor", _ALAND))
    plan = PairPlan(
        members=(_FLOW, _FLOW_B),
        years=TimeWindow(start_year=2000, end_year=2026),
        declared=NO_DECLARED_POLICIES,
        series=tuple(
            PlanSeries(
                stat_var=sv,
                role_tuple=roles,
                candidates=(_yearly(range(2000, 2025)),),
                group=(_yearly(range(2000, 2025)),),
            )
            for sv in (_FLOW, _FLOW_B)
        ),
    )
    mat = Materialised(
        sv_dcids=[_FLOW, _FLOW_B],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=plan,
        population=MemberPopulation(
            admitted=2, admitted_dcids=(_FLOW, _FLOW_B), confirmed=2, exact=True
        ),
    )
    # As `facets.filter_answer` narrows a plan to a unit elected for the first flow alone.
    admitted = plan.narrowed(lambda sv, _facet: sv == _FLOW).leaving_out({_FLOW_B})
    request = _trailing("the last five years")
    filtered = FilteredAnswer(mat.coverage, None, admitted, request)

    settled = settle_trailing(
        mat, filtered, date_request=request, coverage_index=empty_coverage_snapshot().index
    )

    assert settled is not None
    assert settled.date_request.window == TimeWindow(start_year=2020, end_year=2024)
    assert settled.mat.sv_dcids == [_FLOW, _FLOW_B]
    assert settled.mat.population is not None and settled.mat.population.confirmed == 2


def test_a_trailing_span_settles_on_the_newest_year_before_a_partial_period():
    """A CRS flow held 2000 to 2025, with CRS marking 2025 partial, settles "the last two
    years" on 2023 to 2024, as a mint of the range holds back 2025's rows."""
    crs = "provenance/OECDCreditorReportingSystem"
    facet = dataclasses.replace(_yearly(range(2000, 2026)), provenance_id=crs)
    plan = PairPlan(
        members=(_FLOW,),
        years=TimeWindow(start_year=2000, end_year=2026),
        declared=NO_DECLARED_POLICIES,
        series=(
            PlanSeries(
                stat_var=_FLOW,
                role_tuple=(("creditor", _CREDITOR), ("debtor", _ALAND)),
                candidates=(facet,),
                group=(facet,),
            ),
        ),
    )
    mat = Materialised(
        sv_dcids=[_FLOW],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=plan,
        population=MemberPopulation(admitted=1, admitted_dcids=(_FLOW,), confirmed=1, exact=True),
    )

    request = _trailing("the last two years")
    with bound_catalogue(documenting({crs: dev_provenance_nodes()[crs]})):
        settled = settle_trailing(
            mat,
            FilteredAnswer(mat.coverage, None, plan, request),
            date_request=request,
            coverage_index=empty_coverage_snapshot().index,
        )

    assert settled is not None
    assert settled.date_request.window == TimeWindow(start_year=2023, end_year=2024)


_EVERY_KIND = frozenset({"partial", "projected"})


@pytest.mark.parametrize(
    ("reads_held", "deflators", "include", "served"),
    [
        pytest.param(_EVERY_KIND, (2012, 2025), ["partial"], True, id="keeping-the-partial-year"),
        pytest.param(_EVERY_KIND, (2012, 2024), None, False, id="before-the-partial-year"),
        pytest.param(
            frozenset({"projected"}), (2012, 2025), None, False, id="posted-without-partial"
        ),
    ],
)
def test_a_conversion_narrowing_a_named_window_settles_its_opt_in_again(
    reads_held: frozenset[HeldKind],
    deflators: tuple[int, int],
    include: list[str] | None,
    served: bool,
):
    """ "Aid 2010 to 2025 in constant prices" over a CRS flow held 2000 to 2025, with CRS
    marking 2025 partial. Deflators from 2012 narrow the answer, and the narrowed request
    and plan state the same opt-in, so the identity and the plan both serve 2025. Deflators
    ending in 2024 narrow it past the partial year, and the identity carries no opt-in. A
    resubmitted identity whose `include` leaves out `partial` keeps 2025 held back."""
    crs = "provenance/OECDCreditorReportingSystem"
    facet = dataclasses.replace(_yearly(range(2000, 2026)), provenance_id=crs)
    request = DateRequest(
        window=TimeWindow(start_year=2010, end_year=2025), latest=False, reads_held=reads_held
    )
    assert request.read is not None
    plan = PairPlan(
        members=(_FLOW,),
        years=request.read,
        declared=NO_DECLARED_POLICIES,
        series=(
            PlanSeries(
                stat_var=_FLOW,
                role_tuple=(("creditor", _CREDITOR), ("debtor", _ALAND)),
                candidates=(facet,),
                group=(facet,),
            ),
        ),
    )
    mat = Materialised(
        sv_dcids=[_FLOW],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=plan,
        population=MemberPopulation(admitted=1, admitted_dcids=(_FLOW,), confirmed=1, exact=True),
    )
    period = ConversionPeriod(served=(2010, 2025), years=deflators, limited_by="deflators")
    state = SimpleNamespace(
        unit_request=object(),
        unit_elected_selections={},
        date_request=request,
        mat_result=mat,
        coverage=SimpleNamespace(index=empty_coverage_snapshot().index),
        depart=lambda _warning, _fact: None,
    )

    with (
        bound_catalogue(documenting({crs: dev_provenance_nodes()[crs]})),
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(phase_answer, "current_conversion_catalogue", lambda: None)
        patch.setattr(definite_answer, "current_conversion_catalogue", lambda: None)
        patch.setattr(phase_answer, "survivor_declared_roles", lambda _mat: None)
        patch.setattr(definite_answer, "survivor_declared_roles", lambda _mat: None)
        patch.setattr(definite_answer, "unit_request_period", lambda *_a, **_k: period)
        patch.setattr(definite_answer, "deflator_omission_departure", lambda *_a, **_k: None)
        _mat, filtered = definite_answer._over_conversion_period(
            state,
            mat,
            FilteredAnswer(mat.coverage, None, plan, request),
            FacetAdmission(),
            settled=None,
        )
        assert filtered.plan is not None
        runs = held_back(filtered.plan, held_runs(filtered.plan, coverage_index=None))

    window = TimeWindow(start_year=deflators[0], end_year=deflators[1], include=include)
    assert state.date_request.window == window
    assert filtered.date_request == state.date_request
    assert filtered.plan is not None and filtered.plan.years == window
    assert [(run.kind, run.served) for run in runs] == [("partial", served)]


@pytest.mark.parametrize(
    ("now", "plan_first", "passed_over", "window", "limited_by", "data_years"),
    [
        pytest.param(2025, 2000, 2018, (2019, 2022), "passed_over", None, id="shortened"),
        pytest.param(
            2026, 2000, 2018, (2019, 2022), "passed_over", (2000, 2022), id="shortened-and-stale"
        ),
        pytest.param(2026, 2000, 2016, (2018, 2022), None, (2000, 2022), id="full-span"),
        pytest.param(
            2026, 2019, 2018, (2019, 2022), None, (2000, 2022), id="floored-by-the-plan-too"
        ),
    ],
)
def test_a_trailing_span_a_passed_over_member_shortens_says_so(
    monkeypatch,
    now: int,
    plan_first: int,
    passed_over: int,
    window: tuple[int, int],
    limited_by: str | None,
    data_years: tuple[int, int] | None,
):
    """Flows held 2000 to 2022 answer "the last five years" with 2018 to 2022, past a member
    passed over in election that holds 2016 at the latest; in 2026 that newest year is
    stale, and the year fact names the data's years. One that holds 2018 floors the range at
    2019, so it shows four years, and the year fact says an earlier start would read another
    series. It names no data years, which 2018 holds, unless the newest year is stale. A
    plan whose years start in 2019 floors the range there with or without the member, so
    the range is not the member's doing and only the stale fact departs."""
    monkeypatch.setattr(trailing_module, "current_year", lambda: now)
    flows = _two_flows(range(2000, 2023))
    assert flows.read_plan is not None
    plan = dataclasses.replace(
        flows.read_plan, years=TimeWindow(start_year=plan_first, end_year=2026)
    )
    mat = dataclasses.replace(flows, read_plan=plan, passed_over_newest_year=passed_over)
    assert mat.read_plan is not None

    request = _trailing("the last five years")
    settled = settle_trailing(
        mat,
        FilteredAnswer(mat.coverage, None, mat.read_plan, request),
        date_request=request,
        coverage_index=empty_coverage_snapshot().index,
    )

    assert settled is not None and settled.departure is not None
    assert settled.date_request.window == TimeWindow(start_year=window[0], end_year=window[1])
    _warning, fact = settled.departure
    assert (fact.code, fact.binding_ref, fact.requested_years) == (
        "year_unavailable",
        "when:",
        (2022, 2026),
    )
    assert (fact.shown, fact.limited_by, fact.data_years) == (
        f"{window[0]} to {window[1]}",
        limited_by,
        data_years,
    )


@pytest.mark.parametrize(
    ("facet", "newest"),
    [
        pytest.param(
            Facet(
                obs_count=3,
                earliest_date="2000",
                latest_date="2030",
                dates=("2000", "2015", "2030"),
            ),
            2015,
            id="complete-dates",
        ),
        pytest.param(
            Facet(obs_count=9, earliest_date="2000", latest_date="2016", dates_complete=False),
            2016,
            id="incomplete-ending-before",
        ),
        pytest.param(
            Facet(obs_count=9, earliest_date="2000", latest_date="2030", dates_complete=False),
            2018,
            id="incomplete-reaching-past",
        ),
        pytest.param(
            Facet(obs_count=9, earliest_date="2025", latest_date="2030", dates_complete=False),
            None,
            id="incomplete-starting-after",
        ),
    ],
)
def test_the_newest_year_a_passed_over_member_holds_before_the_judged_years(
    facet: Facet, newest: int | None
):
    """The floor a member passed over in election sets for a span whose judged years start
    in 2019 (`standard.newest_year_ahead`): its newest year before 2019 where its dates
    are complete or its last year lies before 2019, else 2018, the latest such a year can
    be, unless its first year lies after them."""
    data = {"AHEAD": ("AHEAD", [facet], None), "WINNER": ("WINNER", [], None)}

    assert newest_year_ahead(["AHEAD", "WINNER"], "WINNER", data, before=2019) == newest


def _two_flows(years: range) -> Materialised:
    """Two flows from a creditor to Aland, each held in `years`, read over 2000 to 2026."""
    roles = (("creditor", _CREDITOR), ("debtor", _ALAND))
    plan = PairPlan(
        members=(_FLOW, _FLOW_B),
        years=TimeWindow(start_year=2000, end_year=2026),
        declared=NO_DECLARED_POLICIES,
        series=tuple(
            PlanSeries(
                stat_var=sv, role_tuple=roles, candidates=(_yearly(years),), group=(_yearly(years),)
            )
            for sv in (_FLOW, _FLOW_B)
        ),
    )
    return Materialised(
        sv_dcids=[_FLOW, _FLOW_B],
        has_data=True,
        coverage=CoverageBare(has_data=True),
        read_plan=plan,
        population=MemberPopulation(
            admitted=2, admitted_dcids=(_FLOW, _FLOW_B), confirmed=2, exact=True
        ),
    )


@pytest.mark.parametrize(
    ("held", "passed_over", "deflators", "facts"),
    [
        (range(2000, 2025), None, 2023, [("2020 to 2023", "deflators")]),
        (range(2000, 2022), None, 2020, [("2017 to 2020", "deflators")]),
        (range(2000, 2022), None, None, [("2017 to 2021", None)]),
        (
            range(2000, 2025),
            2020,
            (2021, 2023),
            [("2021 to 2023", "deflators"), ("2021 to 2023", "passed_over")],
        ),
        (range(2000, 2025), 2020, (2022, 2024), [("2022 to 2024", "deflators")]),
    ],
    ids=[
        "converted",
        "stale_and_converted",
        "stale",
        "shortened_and_converted",
        "shortened_and_converted_from_a_later_year",
    ],
)
def test_a_trailing_answer_states_the_years_its_words_cover_once(
    monkeypatch,
    held: range,
    passed_over: int | None,
    deflators: int | tuple[int, int] | None,
    facts: list[tuple[str, str | None]],
):
    """ "The last five years" in constant dollars, in 2026, settles on the newest five years
    the flows hold. Deflators ending before them narrow the answer again, and its one year
    fact names 2022 to 2026, the years the words cover, as asked: for flows to 2024 and
    deflators to 2023, and for stale flows to 2021 and deflators to 2020, whose fact the
    conversion's replaces. Stale flows the deflators cover keep the stale fact alone. A span
    a member passed over in election shortened to 2021 to 2024 keeps saying so beside the
    conversion's fact, over the years the narrowed answer shows, while the deflators still
    start in 2021; deflators from 2022 set the first year, and only their fact stands."""
    monkeypatch.setattr(trailing_module, "current_year", lambda: 2026)
    mat = dataclasses.replace(_two_flows(held), passed_over_newest_year=passed_over)
    assert mat.read_plan is not None
    request = _trailing("the last five years")
    settled = settle_trailing(
        mat,
        FilteredAnswer(mat.coverage, None, mat.read_plan, request),
        date_request=request,
        coverage_index=empty_coverage_snapshot().index,
    )
    assert settled is not None
    first, last = settled.date_request.window.start_year, settled.date_request.window.end_year
    assert first is not None and last is not None
    years = (first, deflators) if isinstance(deflators, int) else deflators
    period = (
        None
        if years is None
        else ConversionPeriod(served=(first, last), years=years, limited_by="deflators")
    )
    monkeypatch.setattr(phase_answer, "current_conversion_catalogue", lambda: None)
    monkeypatch.setattr(definite_answer, "current_conversion_catalogue", lambda: None)
    monkeypatch.setattr(phase_answer, "survivor_declared_roles", lambda _mat: None)
    monkeypatch.setattr(definite_answer, "survivor_declared_roles", lambda _mat: None)
    monkeypatch.setattr(definite_answer, "unit_request_period", lambda *_a, **_k: period)
    monkeypatch.setattr(definite_answer, "deflator_omission_departure", lambda *_a, **_k: None)
    departed: list[DepartureFact] = []
    state = SimpleNamespace(
        unit_request=object(),
        unit_elected_selections={},
        date_request=settled.date_request,
        mat_result=settled.mat,
        coverage=SimpleNamespace(index=empty_coverage_snapshot().index),
        depart=lambda _warning, fact: departed.append(fact),
    )

    definite_answer._over_conversion_period(
        state, settled.mat, settled.filtered, FacetAdmission(), settled=settled
    )

    assert [(f.code, f.requested_years, f.shown, f.limited_by) for f in departed] == [
        ("year_unavailable", (2022, 2026), shown, limited_by) for shown, limited_by in facts
    ]


def test_a_narrowed_answer_starts_one_related_read_over_its_final_years(monkeypatch):
    """ "The last five years" in constant dollars, in 2026, settles on 2020 to 2024, and
    deflators ending in 2023 narrow it to 2020 to 2023. The answer starts its one
    related-measures read once, over 2020 to 2023."""
    monkeypatch.setattr(trailing_module, "current_year", lambda: 2026)
    mat = _two_flows(range(2000, 2025))
    assert mat.read_plan is not None
    period = ConversionPeriod(served=(2020, 2024), years=(2020, 2023), limited_by="deflators")
    monkeypatch.setattr(phase_answer, "current_conversion_catalogue", lambda: None)
    monkeypatch.setattr(definite_answer, "current_conversion_catalogue", lambda: None)
    monkeypatch.setattr(phase_answer, "survivor_declared_roles", lambda _mat: None)
    monkeypatch.setattr(definite_answer, "survivor_declared_roles", lambda _mat: None)
    monkeypatch.setattr(definite_answer, "unit_request_period", lambda *_a, **_k: period)
    monkeypatch.setattr(definite_answer, "deflator_omission_departure", lambda *_a, **_k: None)
    windows: list[TimeWindow | None] = []

    def start(_state: SimpleNamespace, *, date_request: DateRequest, **_kwargs: object) -> None:
        windows.append(date_request.window)

    monkeypatch.setattr(related_read_module, "_elected_measure_family", lambda *_a: (None, ()))
    monkeypatch.setattr(related_read_module, "start_related_read", start)
    state = SimpleNamespace(
        unit_request=object(),
        unit_elected_selections={},
        date_request=_trailing("the last five years"),
        mat_result=mat,
        coverage=SimpleNamespace(index=empty_coverage_snapshot().index),
        depart=lambda _warning, _fact: None,
        related_read=None,
        measure_family=None,
        place=SimpleNamespace(roles=SimpleNamespace(roles=())),
        shape_draft=SimpleNamespace(sv_arc_facts=None),
    )

    definite_answer._over_answer_years(
        state,
        mat,
        FilteredAnswer(mat.coverage, None, mat.read_plan, state.date_request),
        FacetAdmission(),
    )

    assert windows == [TimeWindow(start_year=2020, end_year=2023)]


@pytest.mark.parametrize(
    ("request_text", "order"),
    [("2015 to 2020", ["related", "unit"]), ("the last five years", ["unit"])],
    ids=["fixed-years", "trailing"],
)
def test_an_answer_with_fixed_years_starts_its_related_read_before_the_unit_decision(
    monkeypatch, request_text: str, order: list[str]
):
    """An answer whose years no trailing span settles starts its related-measures read
    before the bound-unit decision reads the graph, so the two run side by side. A trailing
    answer starts it only once its years have settled (`_over_answer_years`)."""
    calls: list[str] = []
    stop = cast(RegionResult, object())

    async def decide(_state: object, _mat: object) -> RegionResult:
        calls.append("unit")
        return stop

    monkeypatch.setattr(phase_answer, "_decide_bound_unit_convertibility", decide)
    monkeypatch.setattr(
        phase_answer, "start_answer_related_read", lambda *_a: calls.append("related")
    )
    monkeypatch.setattr(
        definite_answer, "start_answer_related_read", lambda *_a: calls.append("related")
    )
    request = (
        _trailing(request_text)
        if request_text.startswith("the last")
        else DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    )
    state = SimpleNamespace(
        mat_result=_two_flows(range(2000, 2025)),
        date_request=request,
        related_read=None,
    )

    assert asyncio.run(phase_answer._ground_elected_answer(cast(Any, state))) is stop
    assert calls == order


class _HeldTask:
    """A related read's task that records whether it was cancelled."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


def test_a_refused_unit_decision_stops_the_related_read_the_pass_already_started(monkeypatch):
    """An answer whose related read the pass already started over its years, for its one
    flow, reads no second one before the bound-unit decision. The decision refuses, so the
    answer states no related measures and that read is cancelled."""
    request = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
    held = related_read_module.RelatedRead(
        stat_var=_FLOW,
        window=requested_window_from_date_request(request),
        task=cast(Any, _HeldTask()),
    )
    started: list[object] = []
    stop = cast(RegionResult, object())

    async def decide(_state: object, _mat: object) -> RegionResult:
        return stop

    monkeypatch.setattr(phase_answer, "_decide_bound_unit_convertibility", decide)
    monkeypatch.setattr(related_read_module, "_elected_measure_family", lambda *_a: (None, ()))
    monkeypatch.setattr(
        related_read_module, "start_related_read", lambda *_a, **_k: started.append(_k)
    )
    state = SimpleNamespace(
        mat_result=dataclasses.replace(_two_flows(range(2000, 2025)), sv_dcids=[_FLOW]),
        date_request=request,
        related_read=held,
        measure_family=None,
        place=SimpleNamespace(roles=SimpleNamespace(roles=())),
        shape_draft=SimpleNamespace(sv_arc_facts=None),
    )

    assert asyncio.run(phase_answer._ground_elected_answer(cast(Any, state))) is stop
    assert (started, cast(_HeldTask, held.task).cancelled, state.related_read) == ([], True, None)
