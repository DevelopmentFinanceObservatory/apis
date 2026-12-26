"""The bulk role preview and the per-pair preview elect the same facet for one scope.

Both rank with `dfo_data_tools.materialise.facets.selection.rank_pool`. The bulk read leads with the number of role
pairs a facet covers, after `dfo_precedence`, so where every candidate covers the same pairs
the two paths agree pair by pair.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from dataclasses import replace
from types import MappingProxyType

import httpx
import pytest

from dfo_apis.search.families.series.member_facts import IndexMemberFacts
from dfo_apis.search.models.parts.warning_codes import OBSERVATIONS_SCOPE_PARTIAL
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.materialise import role_resolve
from dfo_apis.search.retrieval.materialise.role_scope import member_probes
from dfo_apis.search.retrieval.plans.facet_policy import (
    NO_DECLARED_POLICIES,
    read_declared_policies,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
    plan_pairs,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanSeries,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    in_elected_datasets,
    role_years,
    series_facets,
    serves_continuation,
)
from dfo_apis.search.retrieval.units.departures import spec_departure_facts
from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.facets import probe_facets
from dfo_data_tools.materialise.facets.group_facets import select_group_facets
from dfo_data_tools.materialise.facets.selection import joint_dispatch_facet_ids
from dfo_data_tools.materialise.run.pipeline import materialise_preview
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.run.served_rows import select_member_facets
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.region.pipeline import resolve_variable
from search.engine.region.state import EngineOptions
from tests.apis.search import test_latest_projection_facet as latest_projection
from tests.apis.search import test_place_scope_default as place_scope
from tests.apis.search import test_role_bearing_pipeline_e2e as role_bearing
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
    patch_coverage,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    SDMX_CSV_CONTENT_TYPE,
    ObsFacetFixture,
    bulk_plan,
    csv_header,
    csv_row,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.materialise._scope_availability import NO_SCOPE_READ
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "TESTFIXTURE/ElectionAgreement/Flow"
_DONOR = "TESTFIXTURE/ElectionAgreement/UnboundDonor"
KEN, NOR = "country/KEN", "country/NOR"
_ROLES = ("creditor", "debtor")
_ROLE_NAMES = {_SV: RoleNames(donor="creditor", recipient="debtor")}
_DFO_PROVENANCE = "provenance/DfoImport"
_BASE_PROVENANCE = "dc/base/WorldBankIDS"


def _rows(facets: dict[str, list[int]]) -> list:
    return [
        (_SV, facet_id, _DONOR, recipient, years)
        for facet_id, years in facets.items()
        for recipient in (KEN, NOR)
    ]


def _elections(
    facets: dict[str, list[int]], metadata: dict[str, FacetMetadata]
) -> tuple[str, dict[str, str]]:
    """The bulk preview's facet for the Kenya-and-Norway scope, and each pair's facet from
    materialise's per-pair selection under a `latest` window."""
    index = build_coverage_index(_rows(facets), role_names=_ROLE_NAMES, facet_metadata=metadata)
    bulk = bulk_plan(
        [_SV], {"debtor": [KEN, NOR]}, coverage=FakeCoverageService(index).snapshot()
    ).elected
    assert bulk is not None
    per_pair: dict[str, str] = {}
    for recipient in (KEN, NOR):
        request = MaterialisationRequest(
            stat_var=f"dcid:{_SV}",
            role_bindings={"debtor": [recipient]},
            declared_roles=_ROLES,
            facet_bindings={},
            window=RequestedWindow(kind="latest"),
        )
        probe = probe_facets(
            availability=NO_SCOPE_READ,
            stat_var=_SV,
            bound_entities=[recipient],
            settle=False,
            graph=FakeGraphReader(),
            declared_roles=_ROLES,
            role_bindings=request.role_bindings,
            coverage=index,
        )
        selection = select_member_facets(
            request, probe.candidates, graph=FakeGraphReader()
        ).selections
        dispatch_facet_id = selection["provenance"].dispatch_facet_id
        assert dispatch_facet_id is not None
        per_pair[recipient] = dispatch_facet_id
    return bulk.facet_id, per_pair


def test_a_recorded_facet_wins_on_both_paths_over_a_projection_covering_the_same_pairs():
    bulk, per_pair = _elections(
        {"f-rec": list(range(2010, 2025)), "f-est": list(range(2025, 2033))},
        {
            "f-rec": FacetMetadata(provenance_id=_BASE_PROVENANCE),
            "f-est": FacetMetadata(provenance_id=_BASE_PROVENANCE, measurement_method="Estimated"),
        },
    )

    assert bulk == "f-rec"
    assert per_pair == {KEN: "f-rec", NOR: "f-rec"}


def test_dfo_precedence_elects_the_dfo_facet_on_both_paths(
    bind_catalogue: Callable[[Catalogue], None],
):
    """The base facet covers the same pairs with more observations. Precedence ranks DFO's
    first on the per-pair path, and the bulk path ranks the same way."""
    bind_catalogue(
        restrictive_catalogue(
            provenances=[
                provenance_row(_DFO_PROVENANCE, DFO),
                provenance_row(_BASE_PROVENANCE, BASE),
            ],
            dfo_variables=[_SV],
            base_variables={_SV: ([_BASE_PROVENANCE], [])},
        )
    )

    bulk, per_pair = _elections(
        {"f-dfo": list(range(2019, 2024)), "f-base": list(range(1970, 2024))},
        {
            "f-dfo": FacetMetadata(provenance_id=_DFO_PROVENANCE),
            "f-base": FacetMetadata(provenance_id=_BASE_PROVENANCE),
        },
    )

    assert bulk == "f-dfo"
    assert per_pair == {KEN: "f-dfo", NOR: "f-dfo"}


# ---------------------------------------------------------------------------
# Coverage names the years the preview serves, on every preview path
# ---------------------------------------------------------------------------


def _assert_dated_by_served_points(spec: Spec) -> None:
    """Coverage, the `when` slot and any headline name the years the delivered points fall
    in: the window spans them and the headline takes the latest."""
    observations = spec.resolved.observations
    assert observations is not None
    years = [int(p.date[:4]) for s in observations.series for p in s.points]
    assert years, "the preview must deliver a point, or the comparison is vacuous"
    served = TimeWindow(start_year=min(years), end_year=max(years))
    assert spec.resolved.coverage.window == served
    when_slot = next(slot for slot in spec.resolved.slots if slot.key.axis == "when")
    assert when_slot.binding.value.time_window == served
    if spec.resolved.headline is not None:
        assert spec.resolved.headline.year == served.end_year


def test_pair_path_names_the_variables_latest_period():
    """Standard per-pair preview: Kenya's recorded 2024, the variable's latest period, which
    Ethiopia's 2019 does not reach, never Kenya's 2032 projection."""
    spec = latest_projection.resolve_buffered("Kenya", "Ethiopia")

    _assert_dated_by_served_points(spec)
    assert spec.resolved.coverage.window == TimeWindow(start_year=2024, end_year=2024)


@pytest.mark.parametrize(
    ("a2_indexed_to", "a2_read"),
    [
        pytest.param(2021, "2021", id="index-agrees"),
        pytest.param(2024, "2021", id="index-ahead"),
        pytest.param(2021, "2025", id="unserved-place-read-newer"),
    ],
)
def test_scope_bulk_path_names_the_served_facets_latest_period(
    a2_indexed_to: int, a2_read: str, caplog: pytest.LogCaptureFixture
):
    """Scope-defaulted preview: `f-rec` covers both places and wins on places covered over the
    projection `f-est`, which only A1 carries. The variable serves `f-rec`'s latest period,
    2024, which A1 holds and A2, whose read ends in 2021, does not, even where A2's facet
    states it runs to 2024 and the plan reads A2 too. Where A2's facet ends in 2021 the plan
    serves only A1, and a newer A2 point the read returns cannot set the period. A2 is
    unserved on every row, so the scope-partial warning counts one of two places. Only where
    the index dates A2 past its read is the drop logged as a disagreement."""
    graph = place_scope.make_graph(
        obs={
            f"{place_scope.SV}|country/A1": [
                {
                    "facetId": "f-rec",
                    "earliestDate": "2010",
                    "latestDate": "2024",
                    "obsCount": 15,
                    "dates": [str(y) for y in range(2010, 2025)],
                    "values": [1.0] * 15,
                },
                {
                    "facetId": "f-est",
                    "earliestDate": "2025",
                    "latestDate": "2032",
                    "obsCount": 8,
                    "measurementMethod": "Estimated",
                    "dates": [str(y) for y in range(2025, 2033)],
                    "values": [1.0] * 8,
                },
            ],
            f"{place_scope.SV}|country/A2": [
                {
                    "facetId": "f-rec",
                    "earliestDate": "2010",
                    "latestDate": str(a2_indexed_to),
                    "obsCount": a2_indexed_to - 2009,
                    "dates": [str(y) for y in range(2010, a2_indexed_to + 1)],
                    "values": [1.0] * (a2_indexed_to - 2009),
                },
            ],
        }
    )
    sdmx = FakeSdmxClient(
        observations={},
        availability={},
        subject_observations={
            place_scope.SV: {
                "country/A1": [_scope_row("country/A1", "f-rec", "2024")],
                "country/A2": [_scope_row("country/A2", "f-rec", a2_read)],
            }
        },
        scope_availability=graph.scope_availability,
    )
    with caplog.at_level(logging.WARNING):
        result = asyncio.run(
            resolve_variable(
                place_scope.DETECT_QUERY,
                identity_version="spec1",
                entities=[],
                date_request=DateRequest(window=None, latest=True),
                detect_query=place_scope.DETECT_QUERY,
                role_query=place_scope.DETECT_QUERY,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                llm=place_scope.FixedBindLLM(),
                base_timing={},
                sdmx=sdmx,
                coverage=empty_coverage_snapshot(),
                options=EngineOptions(include_observations=True),
            )
        )

    assert result.status == "definite", result
    spec = result.specs[0]
    assert [call["facet_ids"] for call in sdmx.subject_observations_calls] == [["f-rec"]]
    _assert_dated_by_served_points(spec)
    assert spec.resolved.coverage.window == TimeWindow(start_year=2024, end_year=2024)
    assert [w.message for w in result.warnings if w.code == OBSERVATIONS_SCOPE_PARTIAL] == [
        "series for 1 of 2 places in the resolved scope; 1 place has no data on the "
        "selected observation facet in its latest period."
    ]
    dropped = [r for r in caplog.records if "the scope read disagree" in r.getMessage()]
    assert [r.args for r in dropped] == (
        [(1, [(place_scope.SV, "country/A2")])] if a2_indexed_to > int(a2_read) else []
    )


def _scope_row(entity: str, facet_id: str, year: str) -> SdmxObservation:
    return SdmxObservation(
        variable=place_scope.SV,
        role_values={"observationAbout": entity},
        unit=None,
        measurement_method=None,
        observation_period=None,
        provenance=None,
        time_period=year,
        value="1.0",
        scaling_factor=None,
        facet_id=facet_id,
    )


def role_row(recipient: str, facet_id: str, years: range) -> tuple:
    return (role_bearing.SV_DCID, facet_id, ABSENT_ENTITY, recipient, list(years))


# A one-role debtor variable, as IDS totals are. Kenya holds recorded `f-rec` values to 2024
# and an `Estimated` projection `f-est` to 2032; Norway holds only `f-old`, which ends in 2019
# and has the most observations of any facet.
_ROLE_FACETS: dict[str, list[tuple[str, range, str | None]]] = {
    KEN: [("f-rec", range(2010, 2025), None), ("f-est", range(2025, 2033), "Estimated")],
    NOR: [("f-old", range(1990, 2020), None)],
}
type _RoleFacets = dict[str, list[tuple[str, range, str | None]]]


def _role_metadata(
    role_facets: _RoleFacets, provenances: Mapping[str, str] = MappingProxyType({})
) -> dict[str, FacetMetadata]:
    # Every DFO import states `P1Y`; a coverage facet stating no period is a cadence of its
    # own (`dfo_data_tools.materialise.facets.facets.cadences_by_member`).
    return {
        facet_id: FacetMetadata(
            provenance_id=provenances.get(facet_id, _BASE_PROVENANCE),
            measurement_method=method,
            observation_period="P1Y",
        )
        for facets in role_facets.values()
        for facet_id, _years, method in facets
    }


def role_materialise_sdmx(
    role_facets: _RoleFacets, provenances: Mapping[str, str] = MappingProxyType({})
) -> MaterialiseSdmxClient:
    """Serve each dispatched facet's rows for the bound debtors, or its latest row under
    `LATEST`, as the service does."""

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        body = csv_header(["debtor"])
        recipients = params.get("c[debtor]", "").split(",")
        facet_ids = params.get("c[facetId]")
        latest = params.get("c[TIME_PERIOD]") == "LATEST"
        for recipient, (facet_id, years, method) in (
            (bound, facet) for bound in recipients for facet in role_facets.get(bound, [])
        ):
            if facet_ids is not None and facet_id not in facet_ids.split(","):
                continue
            fixture = ObsFacetFixture(
                facet_id=facet_id,
                provenance_id=provenances.get(facet_id, _BASE_PROVENANCE),
                measurement_method=method,
            )
            for year in [years[-1]] if latest else years:
                body += csv_row(
                    stat_var=role_bearing.SV_DCID,
                    role_dcids=[recipient],
                    fixture=fixture,
                    date_str=str(year),
                    value=float(year),
                )
        return httpx.Response(200, text=body, headers={"content-type": SDMX_CSV_CONTENT_TYPE})

    return MaterialiseSdmxClient(
        base_url=MATERIALISE_BASE_URL, transport=httpx.MockTransport(handler)
    )


def _role_answer(
    monkeypatch,
    search_settings,
    *,
    max_pairs: int,
    role_facets: _RoleFacets = _ROLE_FACETS,
    discovered: bool = False,
    provenances: Mapping[str, str] | None = None,
    date_request: DateRequest | None = None,
    include_observations: bool = True,
) -> Spec:
    """Kenya's and Norway's debt flows in `date_request`'s years (by default their latest),
    named as destinations, or with `discovered` found on the open destination axis.
    `provenances` names a facet's source where it is not the base one."""
    provenances = provenances or {}
    search_settings(obs_preview_max_pairs=max_pairs)
    rows = [
        role_row(recipient, facet_id, years)
        for recipient, facets in role_facets.items()
        for facet_id, years, _method in facets
    ]
    index = patch_coverage(
        monkeypatch,
        rows,
        role_names={role_bearing.SV_DCID: RoleNames(donor=None, recipient="debtor")},
        facet_metadata=_role_metadata(role_facets, provenances),
    )
    sdmx = FakeSdmxClient(
        observations={
            role_bearing.SV_DCID: {
                (("debtor", recipient),): [
                    Facet(
                        facet_id=facet_id,
                        earliest_date=str(years[0]),
                        latest_date=str(years[-1]),
                        obs_count=len(years),
                        dates=[str(y) for y in years],
                        values=[float(y) for y in years],
                    )
                    for facet_id, years, _method in facets
                ]
                for recipient, facets in role_facets.items()
            }
        },
        availability={},
    )
    result = role_bearing.run(
        entities=[] if discovered else ["Kenya", "Norway"],
        sv_dcid=role_bearing.SV_DCID,
        sv_arcs=role_bearing.declaring_arcs(observation_properties=["debtor"]),
        resolve={"Kenya": KEN, "Norway": NOR},
        sv_score=0.9,
        role_query="debt flows" if discovered else "debt flows to Kenya and Norway",
        sdmx=sdmx,
        include_observations=include_observations,
        materialise_graph=FakeGraphReader(),
        materialise_sdmx=role_materialise_sdmx(role_facets, provenances),
        date_request=date_request or DateRequest(window=None, latest=True),
        coverage=FakeCoverageService(index).snapshot(),
    )
    assert result.status == "definite", result
    return result.specs[0]


def test_role_pair_path_elects_each_recipients_facet_as_the_preview_does(
    monkeypatch, search_settings
):
    """Per-pair role preview: Kenya's pair elects `f-rec` (2024) and Norway's `f-old`
    (2019), so the variable's latest period is Kenya's 2024, which Norway does not reach. A
    variable-wide election would pick `f-old` for both and date the answer 2019."""
    spec = _role_answer(monkeypatch, search_settings, max_pairs=120)

    observations = spec.resolved.observations
    assert observations is not None
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): [p.date for p in s.points]
        for s in observations.series
    }
    assert served == {KEN: ["2024"]}
    _assert_dated_by_served_points(spec)


def test_role_pair_path_dates_each_pair_by_its_joint_dispatch_group(monkeypatch, search_settings):
    """Kenya holds `f-a` (1990-2019) and `f-b` (2015-2024) from one import. The per-pair
    preview dispatches both and serves Kenya's 2024 point, the variable's latest period, which
    Norway's `f-a`, ending in 2022, does not reach, so coverage names 2024. Electing `f-a`
    alone would date Kenya 2019 and serve Norway's 2022."""
    spec = _role_answer(
        monkeypatch,
        search_settings,
        max_pairs=120,
        role_facets={
            KEN: [("f-a", range(1990, 2020), None), ("f-b", range(2015, 2025), None)],
            NOR: [("f-a", range(1990, 2023), None)],
        },
    )

    observations = spec.resolved.observations
    assert observations is not None
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): [p.date for p in s.points]
        for s in observations.series
    }
    assert served == {KEN: ["2024"]}
    _assert_dated_by_served_points(spec)
    assert spec.resolved.coverage.window == TimeWindow(start_year=2024, end_year=2024)
    headline = spec.resolved.headline
    assert headline is not None
    assert (headline.year, headline.series) == (2024, 1)


def test_discovered_pair_path_serves_the_variables_latest_period(monkeypatch, search_settings):
    """Two discovered debtors fit the pair cap, so the preview reads each pair on its own:
    Kenya's series ends in 2020 and Norway's in 2021, so the variable serves 2021 from Norway
    alone, and coverage, the `when` slot and the headline name it."""
    spec = _role_answer(
        monkeypatch,
        search_settings,
        max_pairs=120,
        role_facets={
            KEN: [("f-a", range(2010, 2021), None)],
            NOR: [("f-a", range(2012, 2022), None)],
        },
        discovered=True,
    )

    observations = spec.resolved.observations
    assert observations is not None
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): [p.date for p in s.points]
        for s in observations.series
    }
    assert served == {NOR: ["2021"]}
    _assert_dated_by_served_points(spec)
    assert spec.resolved.coverage.window == TimeWindow(start_year=2021, end_year=2021)


def test_role_bulk_path_names_the_served_facets_pairs(monkeypatch, search_settings):
    """Bulk role preview: one facet serves every pair. `f-old` leads on observations among
    facets covering one pair each, so Norway's 2019 point is the answer."""
    spec = _role_answer(monkeypatch, search_settings, max_pairs=1)

    _assert_dated_by_served_points(spec)


# Kenya's recorded `f-rec` runs to 2024 and Norway's to 2022, and an `Estimated` facet of the
# same source projects both to 2032 from the year each record ends.
_CONTINUED_FACETS: _RoleFacets = {
    KEN: [("f-rec", range(2010, 2025), None), ("f-est", range(2024, 2033), "Estimated")],
    NOR: [("f-rec", range(2010, 2023), None), ("f-est", range(2022, 2033), "Estimated")],
}


def _minted_periods(role_facets: _RoleFacets, *, start: int, end: int) -> dict[str, list[str]]:
    """The periods a mint of Kenya's and Norway's debt flows from `start` to `end` serves
    at each debtor, over the coverage and SDMX doubles a Search answer reads."""
    index = build_coverage_index(
        [
            role_row(recipient, facet_id, years)
            for recipient, facets in role_facets.items()
            for facet_id, years, _method in facets
        ],
        role_names={role_bearing.SV_DCID: RoleNames(donor=None, recipient="debtor")},
        facet_metadata=_role_metadata(role_facets),
    )
    result = materialise_preview(
        MaterialisationRequest(
            stat_var=f"dcid:{role_bearing.SV_DCID}",
            role_bindings={"debtor": [KEN, NOR]},
            declared_roles=("debtor",),
            facet_bindings={},
            window=RequestedWindow(kind="range", start_year=start, end_year=end),
        ),
        sdmx=role_materialise_sdmx(role_facets),
        graph=FakeGraphReader(),
        limit=1000,
        coverage=index,
    )
    debtor, period = result.frame.columns.index("debtor"), result.frame.columns.index("time_period")
    minted: dict[str, list[str]] = {}
    for row in result.frame.rows:
        minted.setdefault(str(row[debtor]), []).append(str(row[period]))
    return {place: sorted(periods) for place, periods in minted.items()}


_CONTINUED_WINDOWS = pytest.mark.parametrize(
    ("start", "end", "estimated"),
    [
        pytest.param(2020, 2027, {KEN, NOR}, id="past-every-series"),
        # Kenya's recorded series reaches 2024 and Norway's ends in 2022, so only Norway's
        # 2023 and 2024 come from the estimates.
        pytest.param(2020, 2024, {NOR}, id="past-one-series"),
        # Norway's recorded series ends before the window opens, and still ends the
        # selection's first series, as the mint reads every year.
        pytest.param(2023, 2024, {NOR}, id="window-opens-after-one-series-ends"),
        pytest.param(2020, 2022, set(), id="control-every-series-reaches-the-end"),
    ],
)


@_CONTINUED_WINDOWS
@pytest.mark.parametrize("max_pairs", [120, 1], ids=["per-pair", "bulk"])
def test_search_serves_the_periods_a_mint_of_its_spec_continues(
    monkeypatch, search_settings, max_pairs, start, end, estimated
):
    """An answer elects the recorded `f-rec` joined to its estimates on the per-pair and
    the bulk role path wherever the window runs past a debtor's recorded series, and serves
    at each debtor the recorded years, then the estimates after them: the periods a mint of
    the same request serves. A series holding estimates states `modelled_values`."""
    spec = _role_answer(
        monkeypatch,
        search_settings,
        max_pairs=max_pairs,
        role_facets=_CONTINUED_FACETS,
        date_request=DateRequest(window=TimeWindow(start_year=start, end_year=end), latest=False),
    )

    observations = spec.resolved.observations
    assert observations is not None
    served = {
        next(e.ref for e in s.entities if e.role == "destination"): [p.date for p in s.points]
        for s in observations.series
    }
    years = [str(year) for year in range(start, end + 1)]
    assert served == {KEN: years, NOR: years}
    assert served == _minted_periods(_CONTINUED_FACETS, start=start, end=end)
    assert {
        next(e.ref for e in s.entities if e.role == "destination")
        for s in observations.series
        if s.holds_estimates
    } == estimated


@_CONTINUED_WINDOWS
@pytest.mark.parametrize("max_pairs", [120, 1], ids=["per-pair", "bulk"])
def test_an_answer_without_observations_marks_its_continued_estimates(
    monkeypatch, search_settings, max_pairs, start, end, estimated
):
    """An answer reading coverage alone states `modelled_values` as partial wherever it
    serves estimates continuing a debtor's recorded series, on the per-pair and the bulk
    role path, and nothing where every recorded series reaches the window's end."""
    spec = _role_answer(
        monkeypatch,
        search_settings,
        max_pairs=max_pairs,
        role_facets=_CONTINUED_FACETS,
        date_request=DateRequest(window=TimeWindow(start_year=start, end_year=end), latest=False),
        include_observations=False,
    )

    assert spec.resolved.observations is None
    modelled = [f for f in spec_departure_facts(spec, operations=()) if f.code == "modelled_values"]
    expected = DepartureFact(code="modelled_values", binding_ref=None, some_series=True)
    assert modelled == ([expected] if estimated else [])


# ---------------------------------------------------------------------------
# A member of an index-resolved family is read from its elected dataset alone.
# ---------------------------------------------------------------------------

_ELECTED, _OTHER = "provenance/Elected", "provenance/Other"


def _dataset_member(dataset: str | None) -> IndexMemberFacts:
    """The role variable as an index row recorded under two datasets, read into the family
    `dataset` was elected for."""
    return IndexMemberFacts(
        row=StatVarRow(
            dcid=role_bearing.SV_DCID,
            population_type="EconomicActivity",
            measured_property="amount",
            stat_type="measuredValue",
            measurement_qualifier=None,
            measurement_denominator=None,
            observation_properties=("debtor",),
            constraint_properties={},
            datasets=(_ELECTED, _OTHER),
        ),
        dataset=dataset,
    )


def test_a_plan_and_a_mint_keep_a_member_by_one_dataset_test_before_they_rank():
    """The other dataset's facet covers more series and holds more points. A mint of the
    member keeps the elected dataset's facet (`dataset_candidates`), and a per-series plan
    and a bulk plan passed through `in_elected_datasets` elect that facet too."""

    def facet(provenance: str, obs: int) -> MaterialiseFacet:
        return MaterialiseFacet(
            facet_id=f"facet-{provenance}",
            provenance_id=provenance,
            measurement_method="METH",
            unit="UNIT",
            obs_count=obs,
            earliest_date="2015",
            latest_date="2020",
        )

    sv = role_bearing.SV_DCID
    candidates = [facet(_OTHER, 9), facet(_ELECTED, 1)]
    request = MaterialisationRequest(
        stat_var=f"dcid:{sv}",
        role_bindings={"debtor": [KEN]},
        declared_roles=("debtor",),
        facet_bindings={},
        window=RequestedWindow(kind="all"),
        dataset=_dataset_member(_ELECTED).read_dataset(),
    )
    mint = select_member_facets(request, candidates, graph=FakeGraphReader()).selections
    assert mint["provenance"].ref == _ELECTED

    series = [
        PlanSeries(stat_var=sv, role_tuple=(("debtor", place),), candidates=tuple(candidates))
        for place in (KEN, NOR)
    ]
    members = {sv: _dataset_member(_ELECTED)}
    pairs = in_elected_datasets(
        plan_pairs(
            series, share_latest_year=False, members=[sv], years=None, declared=NO_DECLARED_POLICIES
        ),
        members,
    )
    assert isinstance(pairs, PairPlan)
    assert {f.provenance_id for s in pairs.served for f in s.group} == {_ELECTED}
    assert {f.provenance_id for f in pairs.probes[sv].candidates} == {_ELECTED}

    unelected = plan_pairs(
        series, share_latest_year=False, members=[sv], years=None, declared=NO_DECLARED_POLICIES
    )
    assert in_elected_datasets(unelected, {sv: _dataset_member(None)}) is unelected
    assert {f.provenance_id for s in unelected.served for f in s.group} == {_OTHER}


def test_a_role_answer_serves_an_index_member_from_its_elected_dataset(
    monkeypatch, search_settings
):
    """Kenya's and Norway's flows hold `f-other` from 1990 and `f-elected` from 2015, so
    ranking alone serves `f-other`. Read into a family that elected the second dataset, the
    member is served from `f-elected` per pair and in bulk, at named and at discovered
    destinations."""
    role_facets: _RoleFacets = {
        place: [("f-other", range(1990, 2025), None), ("f-elected", range(2015, 2025), None)]
        for place in (KEN, NOR)
    }
    provenances = {"f-other": _OTHER, "f-elected": _ELECTED}

    def answer(dataset: str | None, *, max_pairs: int, discovered: bool) -> Spec:
        monkeypatch.setattr(
            role_resolve,
            "shape_member_facts",
            lambda shape, query: ({role_bearing.SV_DCID: _dataset_member(dataset)}, True),
        )
        return _role_answer(
            monkeypatch,
            search_settings,
            max_pairs=max_pairs,
            role_facets=role_facets,
            provenances=provenances,
            discovered=discovered,
        )

    for max_pairs, discovered in ((120, False), (1, False), (120, True), (1, True)):
        elected = answer(_ELECTED, max_pairs=max_pairs, discovered=discovered)
        assert elected.resolved.facets["provenance"].ref == _ELECTED
        observations = elected.resolved.observations
        assert observations is not None and observations.series
        assert {s.facet["provenance"].ref for s in observations.series} == {_ELECTED}

        ranked = answer(None, max_pairs=max_pairs, discovered=discovered)
        assert ranked.resolved.facets["provenance"].ref == _OTHER


_ONE_CLIMATE = "provenance/ONEClimateFinance"
_ONE_WEIGHTING = "ONEClimateFinanceWeighting"
_FULL_VALUE = "OECDClimateFinanceFullValue"
_RECEIVED = ("TESTFIXTURE/ElectionAgreement/ReceivedA", "TESTFIXTURE/ElectionAgreement/ReceivedB")
_METHODS = {"fFull": _FULL_VALUE, "fWeighting": _ONE_WEIGHTING}
_EMPTY_SIBLING = "TESTFIXTURE/ElectionAgreement/ReceivedEmpty"


@pytest.mark.parametrize(
    ("max_pairs", "plan_type"),
    [pytest.param(1, BulkPlan, id="bulk"), pytest.param(1_000, PairPlan, id="pair")],
)
@pytest.mark.parametrize(
    ("years", "window"),
    [
        pytest.param(
            {"fFull": range(2010, 2021), "fWeighting": range(2015, 2021)},
            (2010, 2020),
            id="both-methods-in-the-window",
        ),
        # The weighting holds only years before the window, so only the full value reaches
        # it: the declaration still decides the method, and the window the rows served.
        pytest.param(
            {"fFull": range(2015, 2021), "fWeighting": range(1990, 2001)},
            (2015, 2020),
            id="declared-method-outside-the-window",
        ),
    ],
)
@pytest.mark.parametrize(
    "sibling",
    [
        pytest.param((), id="declaring-members"),
        pytest.param((_EMPTY_SIBLING,), id="with-an-empty-undeclaring-sibling"),
    ],
)
@pytest.mark.parametrize(
    ("declared", "served"),
    [
        pytest.param(_ONE_WEIGHTING, _ONE_WEIGHTING, id="declared"),
        pytest.param("NoSuchMethod", _FULL_VALUE, id="declared-missing"),
    ],
)
def test_a_member_mint_a_group_mint_and_a_plan_serve_one_declared_method(
    search_settings,
    declared: str,
    served: str,
    sibling: tuple[str, ...],
    years: dict[str, range],
    window: tuple[int, int],
    max_pairs: int,
    plan_type: type[BulkPlan | PairPlan],
):
    """Two members of an index-resolved family hold Kenya and Norway under two methods over
    `years`, read over `window`. Both declare `declared` their default method in the graph,
    and `sibling` declares nothing and holds no data. Given the same candidates and
    declarations, each member's mint, the group's mint and the plan's own election, bulk or
    per series by `max_pairs`, serve one method: the declared one, or the ranking's where no
    candidate carries it. Each elects over the members' candidates in every year, so a
    declared method holding no point in the window still wins and the window then limits
    the rows. The sibling holds nothing, so neither the mint nor the plan counts it against
    the declaration."""
    search_settings(obs_preview_max_pairs=max_pairs)
    declaring = list(_RECEIVED)
    members = [*declaring, *sibling]
    index = build_coverage_index(
        [
            (sv, facet_id, ABSENT_ENTITY, recipient, list(held))
            for sv in declaring
            for facet_id, held in years.items()
            for recipient in (KEN, NOR)
        ],
        role_names=dict.fromkeys(members, RoleNames(donor=None, recipient="debtor")),
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=_ONE_CLIMATE,
                measurement_method=method,
                unit="USDollar",
                observation_period="P1Y",
            )
            for facet_id, method in _METHODS.items()
        },
    )
    policy = FacetDefaultPolicy(
        resolved_ref=declared,
        policy_node="defaultMeasurementMethod",
        policy_version="1",
        selection_reason="graph_declared",
    )
    graph = FakeGraphReader(
        policies={(f"dcid:{sv}", "measurementMethod"): policy for sv in declaring}
    )
    bound: BoundRoles = {"recipient": frozenset({KEN, NOR})}
    probes = member_probes(index, variables=members, bound=bound)
    candidates = [probes[sv].candidates if sv in probes else [] for sv in members]
    requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{sv}",
            role_bindings={"debtor": [KEN, NOR]},
            declared_roles=("debtor",),
            facet_bindings={},
            window=RequestedWindow(kind="range", start_year=window[0], end_year=window[1]),
            index_sourced=True,
        )
        for sv in members
    ]

    by_member = {
        select_member_facets(request, probes[sv].candidates, graph=graph)
        .selections["measurementMethod"]
        .ref
        for sv, request in zip(declaring, requests[: len(declaring)], strict=True)
    }
    group = select_group_facets(requests, candidates, graph=graph)
    plan = role_resolve.role_plan(
        members,
        member_facts=dict.fromkeys(members, _dataset_member(_ONE_CLIMATE)),
        names={"destination": "debtor"},
        subject_dcids=[KEN, NOR],
        origin_dcids=[],
        bound_roles=bound,
        years=role_years(
            DateRequest(window=TimeWindow(start_year=window[0], end_year=window[1]), latest=False),
            index.horizon,
        ),
        coverage_index=index,
        declared=read_declared_policies(
            FakeGraph(default_methods=dict.fromkeys(declaring, declared)), members, deadline=None
        ),
    )
    assert isinstance(plan, plan_type) and plan.index_sourced
    elected = plan.selected if isinstance(plan, BulkPlan) else plan.selections

    assert by_member == {served}
    assert group.election.selections["measurementMethod"].ref == served
    assert plan.declared_defaults == {"measurementMethod": policy}
    assert {_METHODS[facet_id] for ids in elected.values() for facet_id in ids} == {served}


_ESTIMATED = "Estimated"
_RANGE = DateRequest(window=TimeWindow(start_year=2015, end_year=2020), latest=False)
_LATEST = DateRequest(window=None, latest=True)


def _method_plan(
    members: list[str],
    *,
    held: Mapping[str, tuple[str, range]],
    declared: str | None,
    date_request: DateRequest = _RANGE,
) -> tuple[ReadPlan, list[MaterialiseFacet]]:
    """The plan for `members` of an index-resolved family, each holding every facet id of
    `held` under its method over its years at Kenya and Norway, read under `date_request`
    and `declared`, with the first member's candidates as a mint probes them."""
    index = build_coverage_index(
        [
            (sv, facet_id, ABSENT_ENTITY, recipient, list(years))
            for sv in members
            for facet_id, (_method, years) in held.items()
            for recipient in (KEN, NOR)
        ],
        role_names=dict.fromkeys(members, RoleNames(donor=None, recipient="debtor")),
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id=_ONE_CLIMATE,
                measurement_method=method,
                unit="USDollar",
                observation_period="P1Y",
            )
            for facet_id, (method, _years) in held.items()
        },
    )
    bound: BoundRoles = {"recipient": frozenset({KEN, NOR})}
    plan = role_resolve.role_plan(
        members,
        member_facts=dict.fromkeys(members, _dataset_member(_ONE_CLIMATE)),
        names={"destination": "debtor"},
        subject_dcids=[KEN, NOR],
        origin_dcids=[],
        bound_roles=bound,
        years=role_years(date_request, index.horizon),
        coverage_index=index,
        declared=read_declared_policies(
            FakeGraph(default_methods={} if declared is None else dict.fromkeys(members, declared)),
            members,
            deadline=None,
        ),
    )
    assert plan is not None and plan.index_sourced
    return plan, member_probes(index, variables=members[:1], bound=bound)[members[0]].candidates


def _held(weighting: range) -> dict[str, tuple[str, range]]:
    """The full value over 2015-2020 and ONE's weighting over `weighting`."""
    return {"fFull": (_FULL_VALUE, range(2015, 2021)), "fWeighting": (_ONE_WEIGHTING, weighting)}


_ACTUAL_AND_ESTIMATES = {
    "fFull": (_FULL_VALUE, range(2015, 2021)),
    "fEstimated": (_ESTIMATED, range(2020, 2025)),
}
"""The full value over 2015-2020 and projections from 2020 to 2024."""


@pytest.mark.parametrize(
    ("max_pairs", "plan_type"),
    [pytest.param(1, BulkPlan, id="bulk"), pytest.param(1_000, PairPlan, id="pair")],
)
@pytest.mark.parametrize(
    ("held", "date_request", "declared", "served", "continued"),
    [
        pytest.param(_held(range(1990, 2001)), _RANGE, None, _FULL_VALUE, None, id="undeclared"),
        pytest.param(
            _held(range(2010, 2021)), _RANGE, _ONE_WEIGHTING, _ONE_WEIGHTING, None, id="declared"
        ),
        # Both methods hold points in the window, the weighting fewer years of it.
        pytest.param(
            _held(range(2018, 2021)), _RANGE, None, _FULL_VALUE, None, id="two-methods-in-window"
        ),
        # Projections beside the actual series, read for the latest year.
        pytest.param(
            _ACTUAL_AND_ESTIMATES,
            _LATEST,
            None,
            _FULL_VALUE,
            None,
            id="estimates-under-latest",
        ),
        # The window runs past the actual series, so the projections continue it.
        pytest.param(
            _ACTUAL_AND_ESTIMATES,
            DateRequest(window=TimeWindow(start_year=2018, end_year=2025), latest=False),
            None,
            _FULL_VALUE,
            _ESTIMATED,
            id="estimates-continue-a-range",
        ),
    ],
)
def test_a_one_member_plan_serves_the_method_its_member_mint_serves(
    search_settings,
    held: dict[str, tuple[str, range]],
    date_request: DateRequest,
    declared: str | None,
    served: str,
    continued: str | None,
    max_pairs: int,
    plan_type: type[BulkPlan | PairPlan],
):
    """One member of an index-resolved family holds the full value in 2015-2020 beside
    other methods in `held`, read under `date_request`. A mint of one StatVar elects it as
    a member, naming one method: the declared one, or else the ranking's top, and continues
    it with the method `continued` where the window runs past it. The plan, bulk or per
    series by `max_pairs`, serves the facets that mint dispatches and names its method,
    though an index-resolved group of several members leaves the method open."""
    search_settings(obs_preview_max_pairs=max_pairs)
    sv = _RECEIVED[0]
    plan, candidates = _method_plan([sv], held=held, declared=declared, date_request=date_request)
    policies = (
        {}
        if declared is None
        else {
            (f"dcid:{sv}", "measurementMethod"): FacetDefaultPolicy(
                resolved_ref=declared,
                policy_node="defaultMeasurementMethod",
                policy_version="1",
                selection_reason="graph_declared",
            )
        }
    )
    window = date_request.window
    request = MaterialisationRequest(
        stat_var=f"dcid:{sv}",
        role_bindings={"debtor": [KEN, NOR]},
        declared_roles=("debtor",),
        facet_bindings={},
        window=RequestedWindow(kind="latest")
        if window is None
        else RequestedWindow(kind="range", start_year=window.start_year, end_year=window.end_year),
        index_sourced=True,
    )
    minted = select_member_facets(request, candidates, graph=FakeGraphReader(policies=policies))
    method = minted.selections["measurementMethod"]
    assert isinstance(plan, plan_type)
    elected = plan.selected if isinstance(plan, BulkPlan) else plan.selections
    methods = {facet_id: method for facet_id, (method, _years) in held.items()}

    assert (method.ref, method.continued_by) == (served, continued)
    assert {methods[facet_id] for ids in elected.values() for facet_id in ids} == {served}
    assert serves_continuation(plan) == (continued is not None)
    assert [f.measurement_method for f in series_facets(plan)][:1] == [served]
    dispatched = (
        {*(i for ids in plan.selected.values() for i in ids), *plan.continuing}
        if isinstance(plan, BulkPlan)
        else {f.facet_id for s in plan.served for f in s.group}
    )
    assert tuple(sorted(dispatched)) == joint_dispatch_facet_ids(candidates, minted, member=0)


def test_a_group_leaving_the_method_open_names_its_ranked_lead(search_settings):
    """Two members of an index-resolved family declaring nothing serve both methods, the
    group leaving the method open. The weighting leads the probe's candidates by its count
    over 1990-2000, but the full value ranks first over 2015-2020, so each series names the
    full value."""
    search_settings(obs_preview_max_pairs=1_000)
    plan, _candidates = _method_plan(list(_RECEIVED), held=_held(range(1990, 2001)), declared=None)
    assert isinstance(plan, PairPlan)

    assert {_METHODS[facet_id] for ids in plan.selections.values() for facet_id in ids} == {
        _FULL_VALUE,
        _ONE_WEIGHTING,
    }
    assert {f.measurement_method for f in series_facets(plan)} == {_FULL_VALUE}


@pytest.mark.parametrize(
    ("end_year", "continued_by"),
    [
        pytest.param(2030, "Estimated", id="past-every-series"),
        # France's and Ecuador's reported series reach 2025, Kenya's and Zimbabwe's end in
        # 2024, so the estimates continue those two.
        pytest.param(2025, "Estimated", id="past-some-series"),
        pytest.param(2024, None, id="control-every-series-reaches-the-end"),
    ],
)
@pytest.mark.parametrize(
    ("declared", "include"),
    [(False, ()), (True, ()), (True, ("projected",))],
    ids=["estimates", "projections", "projections-opted-in"],
)
@pytest.mark.parametrize("scope", [False, True], ids=["per-series", "scope"])
def test_a_plan_and_a_mint_continue_a_series_with_its_estimates_alike(
    monkeypatch, declared, include, scope, end_year, continued_by
):
    """A GDP answer from 2016 at four places (`tests.data_tools.materialise._weo_recorded`) dispatches
    the IMF's reported US dollar facet and, when the window runs past any place's last
    reported year, the IMF's estimates in US dollars: the group a mint over the same probe
    dispatches, whether each series is read on its own or one facet serves the whole scope.
    Each series' group leads with the reported facet, so the answer states the elected
    method. WEO's `Estimated` is a declared projection pair
    (`member_folds.projection_methods`), which a read opting in to nothing holds back, so
    then neither continues with it. A window whose `include` names `"projected"` continues
    with it on both."""
    from dfo_data_tools.indexes.source_facts import member_folds
    from tests.data_tools.materialise import _weo_recorded as weo

    if not declared:
        monkeypatch.setattr(member_folds, "projection_methods", lambda _provenance: frozenset())
    continued_by = None if declared and not include else continued_by

    facets_by_place = weo.recorded_facets()
    plan = plan_pairs(
        [
            PlanSeries(
                stat_var=weo.GDP,
                role_tuple=(("observationAbout", place),),
                candidates=tuple(facets_by_place[place]),
            )
            for place in weo.PLACES
        ],
        share_latest_year=False,
        members=[weo.GDP],
        years=TimeWindow(start_year=2016, end_year=end_year, include=list(include) or None),
        scope=scope,
        declared=NO_DECLARED_POLICIES,
    )
    window = RequestedWindow(
        kind="range", start_year=2016, end_year=end_year, include=frozenset(include)
    )
    probe = plan.probes[weo.GDP]
    request = MaterialisationRequest(
        stat_var=f"dcid:{weo.GDP}",
        role_bindings={"observationAbout": list(weo.PLACES)},
        declared_roles=("observationAbout",),
        facet_bindings={},
        window=window,
    )
    election = select_member_facets(
        request, probe.candidates, graph=FakeGraphReader(), breadth=probe.breadth_in(window)
    )

    assert election.selections["measurementMethod"].continued_by == continued_by
    assert serves_continuation(plan) == (continued_by is not None)
    planned = {f.facet_id for s in plan.served for f in s.group if f.facet_id}
    assert tuple(sorted(planned)) == joint_dispatch_facet_ids(probe.candidates, election, member=0)
    for s in plan.served:
        assert [(f.unit, f.measurement_method) for f in s.group] == [
            ("CurrencyUSD", None),
            *([("CurrencyUSD", continued_by)] if continued_by else []),
        ]


_REVISED = "TESTFIXTURE/WeoRevisedUsd"
"""A second reported US dollar facet under the IMF's provenance, so a mint serves it beside
the elected one."""


def _with_revised(
    revised: Mapping[str, Mapping[str, float]],
    *,
    estimates: Mapping[str, Mapping[str, float]] | None = None,
    without_lead: tuple[str, ...] = (),
):
    """The recorded WEO facets and values with `_REVISED` holding `revised`'s years at each
    place, the reported US dollar facet dropped at `without_lead`, and the US dollar
    estimates extended by `estimates`' years at each place."""
    from tests.data_tools.materialise import _weo_recorded as weo

    lead = weo.facet_id(weo.KENYA, unit="CurrencyUSD", method=None)
    estimated = weo.facet_id(weo.KENYA, unit="CurrencyUSD", method=weo.ESTIMATED)
    facets = {
        place: [f for f in found if not (place in without_lead and f.facet_id == lead)]
        for place, found in weo.recorded_facets().items()
    }
    values = {
        key: series
        for key, series in weo.recorded_values().items()
        if not (key[0] in without_lead and key[1] == lead)
    }
    for place, years in (estimates or {}).items():
        values[(place, estimated)] = {**years, **values[(place, estimated)]}
        facets[place] = [
            replace(f, earliest_date=min(years), obs_count=f.obs_count + len(years))
            if f.facet_id == estimated
            else f
            for f in facets[place]
        ]
    for place, years in revised.items():
        values[(place, _REVISED)] = dict(years)
        facets[place].append(
            MaterialiseFacet(
                facet_id=_REVISED,
                provenance_id=weo.WEO,
                measurement_method=None,
                unit="CurrencyUSD",
                obs_count=len(years),
                earliest_date=min(years),
                latest_date=max(years),
            )
        )
    return facets, values


@pytest.mark.parametrize(
    ("revised", "estimates", "without_lead", "end_year", "continued"),
    [
        # Kenya's and Zimbabwe's reported series end in 2024, and the second reported facet
        # holds their 2025, so a mint keeps none of the estimates.
        pytest.param(
            {"country/KEN": {"2025": 1.0}, "country/ZWE": {"2025": 1.0}},
            None,
            (),
            2025,
            False,
            id="second-facet-covers-the-leads-final-years",
        ),
        # Kenya holds the second reported facet alone, to 2022, and its estimates from 2023,
        # while every series of the elected facet reaches 2024.
        pytest.param(
            {"country/KEN": {str(year): 1.0 for year in range(2016, 2023)}},
            {"country/KEN": {"2023": 1.0, "2024": 1.0}},
            ("country/KEN",),
            2024,
            True,
            id="second-facet-ends-before-the-window",
        ),
        # The second reported facet holds 2030 alone, past the window, which a mint cuts
        # before it masks, so the estimates continue the reported series from 2025.
        pytest.param(
            {"country/KEN": {"2030": 1.0}, "country/ZWE": {"2030": 1.0}},
            None,
            (),
            2025,
            True,
            id="second-facet-holds-a-year-past-the-window",
        ),
    ],
)
@pytest.mark.parametrize("declared", [False, True], ids=["estimates", "projections"])
@pytest.mark.parametrize("scope", [False, True], ids=["per-series", "scope"])
def test_a_plan_continues_the_whole_selection_a_mint_serves(
    monkeypatch, declared, scope, revised, estimates, without_lead, end_year, continued
):
    """A mint serves every facet sharing the elected facet's provenance, method, unit and
    cadence, and continues the series they hold together. A plan states continued estimates
    exactly when the mint's frame holds an estimated row, whether each series is read on its
    own or one facet serves the whole scope. WEO's `Estimated` is a declared projection pair
    (`member_folds.projection_methods`), which a read opting in to nothing holds back, so
    neither the plan nor the mint continues with it. Undeclared, it continues as estimates."""
    from dfo_data_tools.indexes.source_facts import member_folds
    from tests.data_tools.materialise import _weo_recorded as weo

    if not declared:
        monkeypatch.setattr(member_folds, "projection_methods", lambda _provenance: frozenset())
    continued = continued and not declared

    facets_by_place, values = _with_revised(revised, estimates=estimates, without_lead=without_lead)
    plan = plan_pairs(
        [
            PlanSeries(
                stat_var=weo.GDP,
                role_tuple=(("observationAbout", place),),
                candidates=tuple(facets_by_place[place]),
            )
            for place in weo.PLACES
        ],
        share_latest_year=False,
        members=[weo.GDP],
        years=TimeWindow(start_year=2016, end_year=end_year),
        scope=scope,
        declared=NO_DECLARED_POLICIES,
    )
    minted = weo.rows(
        weo.mint(
            weo.PLACES,
            window=RequestedWindow(kind="range", start_year=2016, end_year=end_year),
            facets_by_place=facets_by_place,
            values=values,
        )
    )

    assert any(row["measurementMethod"] == weo.ESTIMATED for row in minted) == continued
    assert serves_continuation(plan) == continued
