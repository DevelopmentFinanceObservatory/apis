"""One election under a year range, whoever runs it.

`dfo_data_tools.materialise.facets.facets.rank_candidates` ranks a candidate by the places it holds a point at in
the window, then by the window years its span covers, from `earliest_date` and
`latest_date`, which a dated facet read, an undated probe and a coverage candidate all
carry, then by its count. So the search answer, a mint of its unpinned Spec, a datasets read
of its identity and the unit decision behind a converting preview name the same facet, at
one place and across several.

Zeta holds a long series for 1970 to 2021 (52 points) and a short one for 2020 to 2022 (3
points). Inside 2020 to 2022 the short series covers three years and the long one two.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from dfo_apis.datasets.identities.adapter import to_materialisation_request
from dfo_apis.datasets.identities.shape import StatVarShape
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.read_plan import facets_served, plan_standard
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.run.pipeline import materialise_preview
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.region.convertibility import decide_spec_unit
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import materialise_double_from_obs
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    conversion_arcs,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_PERSON, _ZETA = "Count_Person", "country/ZZZ"
_LONG, _SHORT = "dc/base/WindowElectionLong", "dc/base/WindowElectionShort"
_LONG_YEARS = [str(year) for year in range(1970, 2022)]
_SHORT_YEARS = ["2020", "2021", "2022"]
_WINDOW = TimeWindow(start_year=2020, end_year=2022)


def _obs_facet(facet_id: str, provenance: str, years: list[str]) -> dict:
    return {
        "facetId": facet_id,
        "provenanceId": provenance,
        "earliestDate": years[0],
        "latestDate": years[-1],
        "obsCount": len(years),
        "dates": years,
        "values": [1.0] * len(years),
    }


_OBS = {
    f"{_PERSON}|{_ZETA}": [
        _obs_facet("f-long", _LONG, _LONG_YEARS),
        _obs_facet("f-short", _SHORT, _SHORT_YEARS),
    ]
}


class _Bind:
    async def generate_structured(self, *, prompt, system, schema):
        return elected_reply(0, also_plausible=[]), None


def _search_answer() -> Spec:
    graph = FakeGraph(
        nodes={
            _PERSON: {
                "label": "Population",
                "type": "StatisticalVariable",
                "arcs": {
                    "populationType": {"nodes": [{"dcid": "Person"}]},
                    "measuredProperty": {"nodes": [{"dcid": "count"}]},
                    "statType": {"nodes": [{"dcid": "measuredValue"}]},
                },
            },
            _ZETA: {"label": "Zeta", "type": "Country"},
            _LONG: {"label": "Long Source"},
            _SHORT: {"label": "Short Source"},
        },
        obs=_OBS,
        detect={"population": {"svs": [_PERSON]}},
        resolve={"Zeta": _ZETA},
    )
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_OBS)
    result = asyncio.run(
        resolve_variable(
            "population of Zeta",
            identity_version="spec1",
            entities=["Zeta"],
            date_request=DateRequest(window=_WINDOW, latest=False),
            detect_query="population",
            role_query="population of Zeta",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_Bind(),
            base_timing={},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(
                include_observations=True,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=RateTableCache(),
            ),
        )
    )
    assert result.status == "definite", (result.status, result.no_data_reason)
    return result.specs[0]


def test_a_search_answer_and_a_mint_of_its_spec_serve_the_same_source() -> None:
    """The answer cites the short series, and a preview of its unpinned identity, the
    selection a mint runs, elects the short series too. A probe reads no dates unless it
    asks, and the preview's range window asks."""
    spec = _search_answer()
    identity = spec.definition.identity

    assert identity.facets is None
    assert [ref.ref for ref in spec.resolved.trace.resolved_sources] == [_SHORT]
    assert spec.resolved.facets["provenance"].ref == _SHORT
    observations = spec.resolved.observations
    assert observations is not None
    assert [s.facet["provenance"].ref for s in observations.series] == [_SHORT]

    materialise_graph, materialise_sdmx = materialise_double_from_obs(_OBS)
    probed = materialise_graph.variable_facets_batch(stat_var=_PERSON, entities=[_ZETA])[_ZETA]
    assert all(facet.dates == () for facet in probed)
    preview = materialise_preview(
        MaterialisationRequest(
            stat_var=f"dcid:{_PERSON}",
            role_bindings={"observationAbout": list(identity.entities["observationAbout"])},
            declared_roles=("observationAbout",),
            facet_bindings={},
            window=RequestedWindow(kind="range", start_year=2020, end_year=2022),
        ),
        sdmx=materialise_sdmx,
        graph=materialise_graph,
        limit=100,
    )

    assert preview.selections["provenance"].ref == _SHORT
    assert preview.selections["provenance"].dispatch_facet_id == "f-short"


def test_a_datasets_read_with_a_range_elects_as_the_answer_does() -> None:
    """A datasets read builds its request from the identity alone
    (`dfo_apis.datasets.identities.adapter.to_materialisation_request`), window included, and its preview
    elects the short series. With no window it elects the long one on count."""
    materialise_graph, materialise_sdmx = materialise_double_from_obs(_OBS)
    shape = StatVarShape(
        stat_var=f"dcid:{_PERSON}",
        declared_roles=("observationAbout",),
        slots=(),
        measured_property="count",
        population_type="Person",
        stat_type="measuredValue",
        measurement_denominator=None,
    )

    def elected(requested_window: dict) -> str | None:
        request = to_materialisation_request(
            MemberQuery(
                {
                    "identity_version": "spec1",
                    "shape": {"kind": "stat_var", "id": _PERSON},
                    "slots": [],
                    "entities": {"observationAbout": [_ZETA]},
                    "requested_window": requested_window,
                }
            ),
            shape=shape,
            code_index=get_index(),
        )
        preview = materialise_preview(
            request, sdmx=materialise_sdmx, graph=materialise_graph, limit=100
        )
        return preview.selections["provenance"].ref

    assert elected({"kind": "range", "start_year": 2020, "end_year": 2022}) == _SHORT
    assert elected({"kind": "all"}) == _LONG


_AMOUNT, _KEN = "TESTFIXTURE/WindowElection/Amount", "country/KEN"
_UNIT_ARCS = {
    _AMOUNT: dict(CONVERTIBLE_STAT_VAR_ARCS),
    **{
        node: node_arcs
        for source in (_LONG, _SHORT)
        for node, node_arcs in conversion_arcs(
            recipe_id="ConversionRecipeDAC",
            provenance_id=source,
            currencies=["CurrencyUSD", "CurrencyEUR"],
        ).items()
    },
}


def _dollar_facet(facet_id: str, provenance: str, years: list[str], *, dated: bool) -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id=provenance,
        unit="CurrencyUSD",
        obs_count=len(years),
        earliest_date=years[0],
        latest_date=years[-1],
        dates=tuple(years) if dated else (),
    )


@pytest.mark.parametrize("from_answer", [False, True], ids=["probe", "answer_facets"])
def test_a_converting_unit_decision_dispatches_the_facet_the_plan_cites(from_answer: bool) -> None:
    """Kenya holds the long and the short series in US dollars, and the request asks for
    euros over 2020 to 2022. The plan cites the short series, and the unit decision the
    converting preview dispatches elects it too: over an undated probe, and over the dated
    facets the answer read, where it makes no probe at all."""
    dated = [
        _dollar_facet("f-long", _LONG, _LONG_YEARS, dated=True),
        _dollar_facet("f-short", _SHORT, _SHORT_YEARS, dated=True),
    ]
    plan = plan_standard(
        {(_AMOUNT, _KEN): dated},
        share_latest_year=False,
        members=[_AMOUNT],
        years=_WINDOW,
        declared=NO_DECLARED_POLICIES,
    )
    assert [f.provenance_id for f in facets_served(plan)] == [_SHORT]

    materialise_graph = FakeGraphReader(
        facets={
            (_AMOUNT, _KEN): [
                _dollar_facet("f-long", _LONG, _LONG_YEARS, dated=False),
                _dollar_facet("f-short", _SHORT, _SHORT_YEARS, dated=False),
            ]
        },
        arcs=_UNIT_ARCS,
    )
    _unused_graph, materialise_sdmx = materialise_double_from_obs({})
    elected = decide_spec_unit(
        [_AMOUNT],
        unit_request=IdentityUnitRequest.model_validate({"currency": "EUR", "prices": "current"}),
        role_bindings={"observationAbout": [_KEN]},
        declared_roles=("observationAbout",),
        years=_WINDOW,
        graph=materialise_graph,
        sdmx=materialise_sdmx,
        coverage=empty_coverage_snapshot().index,
        probes=plan.probes if from_answer else None,
    )

    (selections,) = elected[_AMOUNT]
    assert selections["provenance"].ref == _SHORT
    assert selections["unit"].ref == "CurrencyUSD"
    assert materialise_graph.calls["variable_facets_batch"] == (0 if from_answer else 1)


_GHA = "country/GHA"
# What one place holds: each facet's id, source and years. The fifth row's long series
# holds nothing from 2011 to 2021, a gap across the 2015 to 2020 window its span covers.
_HELD: list[tuple[tuple[str, str, Sequence[int]], ...]] = [
    (("f-long", _LONG, range(2005, 2023)), ("f-short", _SHORT, range(2019, 2022))),
    (("f-short", _SHORT, range(2000, 2024)), ("f-long", _LONG, range(2018, 2021))),
    (("f-long", _LONG, range(2010, 2021)), ("f-short", _SHORT, range(2015, 2025))),
    (("f-long", _LONG, range(2010, 2021)),),
    (("f-short", _SHORT, range(2015, 2025)),),
    (
        ("f-long", _LONG, (*range(2005, 2011), *range(2022, 2025))),
        ("f-short", _SHORT, range(2015, 2019)),
    ),
    (),
]
_TWO_PLACE_WINDOWS: dict[str, tuple[TimeWindow | str | None, dict]] = {
    "dateless": (None, {"kind": "all"}),
    "latest": ("latest", {"kind": "latest"}),
    "2015_to_2020": (
        TimeWindow(start_year=2015, end_year=2020),
        {"kind": "range", "start_year": 2015, "end_year": 2020},
    ),
    "2019_to_2021": (
        TimeWindow(start_year=2019, end_year=2021),
        {"kind": "range", "start_year": 2019, "end_year": 2021},
    ),
    "2006_to_2017": (
        TimeWindow(start_year=2006, end_year=2017),
        {"kind": "range", "start_year": 2006, "end_year": 2017},
    ),
}


@pytest.mark.parametrize("window", list(_TWO_PLACE_WINDOWS))
@pytest.mark.parametrize("ghana", range(len(_HELD)))
@pytest.mark.parametrize("kenya", range(len(_HELD) - 1))
def test_at_two_places_every_election_names_the_answers_one_group(
    kenya: int, ghana: int, window: str
) -> None:
    """Whatever Kenya and Ghana hold and whatever the window, the answer's plan elects one
    group for the variable across both places, and a mint of its unpinned identity, a
    datasets read of that identity and the unit decision, over their own probe, which reads
    dates under a range alone, and over the plan's own probes, all select that group."""
    years, requested_window = _TWO_PLACE_WINDOWS[window]
    held = {_KEN: _HELD[kenya], _GHA: _HELD[ghana]}

    def facets(place: str) -> list[Facet]:
        return [
            _dollar_facet(facet_id, provenance, [str(y) for y in span], dated=True)
            for facet_id, provenance, span in held[place]
        ]

    plan = plan_standard(
        {(_AMOUNT, place): facets(place) for place in held if held[place]},
        share_latest_year=False,
        members=[_AMOUNT],
        years=years,
        declared=NO_DECLARED_POLICIES,
    )
    groups = {s.group_ids for s in plan.series if s.group}
    sources = {f.provenance_id for s in plan.series for f in s.group}
    assert len(sources) == 1, "one group, one source, across both places"
    (source,) = sources
    group_ids = frozenset().union(*groups)

    materialise_graph = FakeGraphReader(
        facets={(_AMOUNT, place): facets(place) for place in held},
        arcs=_UNIT_ARCS,
    )
    _unused_graph, materialise_sdmx = materialise_double_from_obs({})
    request = to_materialisation_request(
        MemberQuery(
            {
                "identity_version": "spec1",
                "shape": {"kind": "stat_var", "id": _AMOUNT},
                "slots": [],
                "entities": {"observationAbout": sorted(held)},
                "requested_window": requested_window,
            }
        ),
        shape=StatVarShape(
            stat_var=f"dcid:{_AMOUNT}",
            declared_roles=("observationAbout",),
            slots=(),
            measured_property="amount",
            population_type="EconomicActivity",
            stat_type="measuredValue",
            measurement_denominator=None,
        ),
        code_index=get_index(),
    )
    minted = materialise_preview(
        request, sdmx=materialise_sdmx, graph=materialise_graph, limit=100
    ).selections["provenance"]
    assert (minted.ref, minted.dispatch_facet_id in group_ids) == (source, True)

    for probes in (None, plan.probes):
        (selections,) = decide_spec_unit(
            [_AMOUNT],
            unit_request=IdentityUnitRequest.model_validate(
                {"currency": "EUR", "prices": "current"}
            ),
            role_bindings={"observationAbout": sorted(held)},
            declared_roles=("observationAbout",),
            years=years,
            graph=materialise_graph,
            sdmx=materialise_sdmx,
            coverage=empty_coverage_snapshot().index,
            probes=probes,
        )[_AMOUNT]
        decided = selections["provenance"]
        assert (decided.ref, decided.dispatch_facet_id in group_ids) == (source, True)


_GAP, _RECENT = "dc/base/WindowElectionGap", "dc/base/WindowElectionRecent"
_GAP_YEARS = [str(year) for year in (*range(2010, 2016), *range(2027, 2031))]
_RECENT_YEARS = ["2021", "2022"]
_GAP_OBS = {
    f"{_PERSON}|{_ZETA}": [
        _obs_facet("f-gap", _GAP, _GAP_YEARS),
        _obs_facet("f-recent", _RECENT, _RECENT_YEARS),
    ]
}


def test_a_mint_passes_over_a_facet_with_a_gap_across_the_window_as_the_answer_does() -> None:
    """One facet is recorded to 2015 and projected from 2027, another holds 2021 and 2022,
    and the request asks for 2018 to 2026. Search reads dates, sees the gapped facet holds
    no point there, and serves the recent one. A mint's probe reads dates under a range
    window too, so it passes over the gapped facet, whose span covers all nine years, elects
    the recent one and reads its two rows."""
    window = TimeWindow(start_year=2018, end_year=2026)
    dated = [
        Facet(
            facet_id=f["facetId"],
            provenance_id=f["provenanceId"],
            obs_count=f["obsCount"],
            earliest_date=f["earliestDate"],
            latest_date=f["latestDate"],
            dates=tuple(f["dates"]),
        )
        for f in _GAP_OBS[f"{_PERSON}|{_ZETA}"]
    ]
    plan = plan_standard(
        {(_PERSON, _ZETA): dated},
        share_latest_year=False,
        members=[_PERSON],
        years=window,
        declared=NO_DECLARED_POLICIES,
    )
    assert [f.provenance_id for f in facets_served(plan)] == [_RECENT]

    materialise_graph, materialise_sdmx = materialise_double_from_obs(_GAP_OBS)
    preview = materialise_preview(
        MaterialisationRequest(
            stat_var=f"dcid:{_PERSON}",
            role_bindings={"observationAbout": [_ZETA]},
            declared_roles=("observationAbout",),
            facet_bindings={},
            window=RequestedWindow(kind="range", start_year=2018, end_year=2026),
        ),
        sdmx=materialise_sdmx,
        graph=materialise_graph,
        limit=100,
    )

    assert preview.selections["provenance"].ref == _RECENT
    assert preview.selections["provenance"].dispatch_facet_id == "f-recent"
    assert preview.total_rows == 2
