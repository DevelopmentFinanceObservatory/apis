"""These tests compare admission's SDMX request estimate with real dispatch across definitions
and group materialisation.

The shared planner applies lane targets and URL-byte limits. Tests cover four lanes and long dcids.
Latest-window filters count against the same URL budget.
"""

from __future__ import annotations

from itertools import pairwise

import httpx
import pytest

from dfo_apis.datasets.admission.admission import sync_estimate
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.facets.candidates import CoverageAdmission, FacetBinding
from dfo_data_tools.materialise.run.generation import (
    MemberFetchPlan,
    stat_var_chunk_positions,
)
from dfo_data_tools.materialise.run.group_generation import (
    dispatch_lanes,
    order_group_by_dcid,
)
from dfo_data_tools.materialise.run.pipeline import (
    materialise_group,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.datasets.serving.reads.test_serve_bounds import (
    _BASE_URL,
    _FACET,
    _RECIPIENT,
    _aggregate_ceiling_request,
    _coverage_index,
    _csv_body,
    _graph_for,
    _sdmx_transport,
)
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.data_tools.materialise.run.test_latest_window_sdmx import (
    _BOUND_FACETS,
    _facet,
    _family_sdmx,
)

_LATEST_BUDGET_DONOR = "country/USA"
_LATEST_BUDGET_RECIPIENT = "country/KEN"
_LATEST_BUDGET_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")
_SETTINGS = DatasetsBuildSettings()


def test_estimate_480_variables_near_the_url_budget_packs_one_chunk_without_latest_two_with():
    """480 variables fit one request without `c[TIME_PERIOD]`. `LATEST` pushes them over the
    URL budget and requires two requests."""
    variables = [f"V{i:012d}" for i in range(480)]
    index = build_coverage_index(
        [
            (variable, "facet1", _LATEST_BUDGET_DONOR, _LATEST_BUDGET_RECIPIENT, [2020])
            for variable in variables
        ],
        role_names=dict.fromkeys(variables, _LATEST_BUDGET_ROLES),
    )
    bound = {
        "donor": frozenset({_LATEST_BUDGET_DONOR}),
        "recipient": frozenset({_LATEST_BUDGET_RECIPIENT}),
    }
    without_latest = index.estimate(variables=variables, bound=bound)
    with_latest = index.estimate(variables=variables, bound=bound, time_period="LATEST")
    assert without_latest.requests == 1
    assert with_latest.requests == 2


def _run(stat_vars: list[str]) -> tuple[int, int]:
    """Materialises the StatVars as one group and returns actual and estimated request
    counts."""
    bare_stat_vars = [sv.removeprefix("dcid:") for sv in stat_vars]
    requests: list[httpx.Request] = []
    bodies = {sv: _csv_body(stat_var=sv, num_rows=2) for sv in bare_stat_vars}
    sdmx = SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(bodies, requests))
    coverage = _coverage_index([(sv, _RECIPIENT) for sv in bare_stat_vars])
    member_requests = [
        _aggregate_ceiling_request(stat_var=sv, recipient=_RECIPIENT) for sv in stat_vars
    ]

    estimate = sync_estimate(
        member_requests,
        index=coverage,
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
    )

    graph = _graph_for(stat_vars)
    materialise_group(
        member_requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        ceiling=1_000_000,
        materialiser_build="test-build",
        capability_version="cap-v1",
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )
    return len(requests), estimate.requests


@pytest.mark.parametrize(
    "member_count",
    [1, 4, 11, 12, 15, 44, 61, 96],
    ids=[
        "single-member",
        "exactly-the-default-lane-count",
        "one-over-the-old-fixed-cap",
        "one-more",
        "mid-size",
        "the-original-44-member-benchmark-size",
        "past-the-default-lane-count-by-more-than-one-target",
        "bulk-scale",
    ],
)
def test_estimate_requests_equals_sdmx_requests_sent(member_count: int):
    """Short dcids keep the URL budget loose, so counts follow the lane target. The largest
    case uses 96 members."""
    stat_vars = [f"dcid:EstimateProofVar{i}" for i in range(member_count)]
    requests_sent, estimate_requests = _run(stat_vars)
    assert requests_sent == estimate_requests
    assert requests_sent > 0


def test_estimate_requests_equals_sdmx_requests_sent_when_the_byte_budget_binds_first():
    """Thirty-two 967-character dcids form four groups of eight at the default four lanes.
    Each group exceeds the 7,800-byte URL budget, so dispatch splits beyond four requests."""
    stat_vars = [f"dcid:EstimateProofVar{'X' * 950}{i}" for i in range(32)]
    requests_sent, estimate_requests = _run(stat_vars)
    assert requests_sent == estimate_requests
    assert requests_sent > 4
    assert requests_sent < 16


def _run_group(stat_vars: list[str]) -> tuple[int, int]:
    """Runs `materialise_group` for one recipient and returns actual and estimated counts."""
    bare_stat_vars = [sv.removeprefix("dcid:") for sv in stat_vars]
    requests: list[httpx.Request] = []
    bodies = {sv: _csv_body(stat_var=sv, num_rows=2) for sv in bare_stat_vars}
    sdmx = SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(bodies, requests))
    coverage = _coverage_index([(sv, _RECIPIENT) for sv in bare_stat_vars])
    graph = FakeGraphReader(facets={(sv, _RECIPIENT): [_FACET] for sv in bare_stat_vars})
    # `materialise_group` requires the `dcid:` prefix on each `stat_var`.
    member_requests = [
        _aggregate_ceiling_request(stat_var=sv, recipient=_RECIPIENT) for sv in stat_vars
    ]

    estimate = sync_estimate(
        member_requests, index=coverage, member_concurrency=_SETTINGS.mint_member_max_concurrency
    )

    materialise_group(
        member_requests,
        sdmx=sdmx,
        graph=graph,
        ceiling=1_000_000,
        materialiser_build="test-build",
        capability_version="cap-v1",
        parties={},
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    return len(requests), estimate.requests


def test_group_dispatch_requests_equals_admitted_requests_past_the_dispatch_chunk_target():
    """Sixty-five members exceed four lanes of sixteen, so they split into five chunks.
    Actual dispatch and admission must report the same request count."""
    member_count = 4 * 16 + 1
    stat_vars = [f"dcid:LanesProofVar{i}" for i in range(member_count)]
    requests_sent, estimate_requests = _run_group(stat_vars)
    assert requests_sent == estimate_requests
    assert requests_sent == 5


def test_members_with_no_dispatch_facet_ride_in_no_request_and_leave_the_estimate_equal():
    """Twenty of forty interleaved members hold coverage only at another recipient, so their
    probes find no facet under the bound one. They ride in no request: the twenty members that
    fetch spread over four lanes of five, where packing all forty would put idle StatVars in
    every request. Admission prices the same four, and each idle member still reports zero
    observations."""
    fetching = [f"dcid:IdleProofVar{i:02d}" for i in range(0, 40, 2)]
    idle = [f"dcid:IdleProofVar{i:02d}" for i in range(1, 40, 2)]
    bodies = {
        sv.removeprefix("dcid:"): _csv_body(stat_var=sv.removeprefix("dcid:"), num_rows=2)
        for sv in fetching
    }
    sent: list[httpx.Request] = []
    sdmx = SdmxClient(base_url=_BASE_URL, transport=_sdmx_transport(bodies, sent))
    coverage = _coverage_index(
        [(sv, _RECIPIENT) for sv in fetching] + [(sv, "country/UGA") for sv in idle]
    )
    graph = FakeGraphReader(
        facets={(sv.removeprefix("dcid:"), _RECIPIENT): [_FACET] for sv in fetching}
    )
    member_requests = [
        _aggregate_ceiling_request(stat_var=sv, recipient=_RECIPIENT)
        for sv in sorted(fetching + idle)
    ]

    estimate = sync_estimate(
        member_requests, index=coverage, member_concurrency=_SETTINGS.mint_member_max_concurrency
    )
    result = materialise_group(
        member_requests,
        sdmx=sdmx,
        graph=graph,
        ceiling=1_000_000,
        materialiser_build="test-build",
        capability_version="cap-v1",
        parties={},
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    named = [
        f"dcid:{sv}"
        for request in sent
        for sv in str(request.url.params["c[variableMeasured]"]).split(",")
    ]
    assert sorted(named) == fetching
    assert len(sent) == estimate.requests == 4
    counts = {entry["ref"]: entry["observation_count"] for entry in result.trace.resolved_stat_vars}
    assert {sv: counts[sv] for sv in idle} == dict.fromkeys(idle, 0)


@pytest.mark.parametrize("member_concurrency", [1, 4, _SETTINGS.mint_member_max_concurrency])
def test_a_group_never_plans_fewer_requests_for_more_members(member_concurrency: int):
    """Admission chunks every member with coverage, dispatch only those the election serves,
    so the request count must not fall as members are added or the estimate could fall short
    of the requests sent."""
    counts = [
        len(
            stat_var_chunk_positions(
                [f"V{i}" for i in range(member_count)],
                lanes=dispatch_lanes(member_concurrency, member_count),
            )
        )
        for member_count in range(1, 301)
    ]
    assert all(later >= earlier for earlier, later in pairwise(counts))


def test_five_covered_members_with_one_the_election_idles_are_not_estimated_short():
    """Admission prices five covered members; the election serves four, and dispatch fetches
    those four alone. The estimate must cover every request dispatch sends."""
    stat_vars = [f"dcid:IdledByElectionVar{i}" for i in range(5)]
    requests = [_aggregate_ceiling_request(stat_var=sv, recipient=_RECIPIENT) for sv in stat_vars]
    coverage = _coverage_index([(sv, _RECIPIENT) for sv in stat_vars])
    plans = [
        MemberFetchPlan(
            selections={},
            dispatch_ids=() if index == 2 else ("facet1",),
            admission=CoverageAdmission(),
            conversion_plan=None,
        )
        for index in range(len(stat_vars))
    ]

    estimate = sync_estimate(
        requests, index=coverage, member_concurrency=_SETTINGS.mint_member_max_concurrency
    )
    ordered = order_group_by_dcid(
        requests,
        plans,
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        places=[()] * len(requests),
    )
    fetched = [
        chunk
        for chunk in ordered.chunks
        if any(ordered.dcid_plans[index].dispatch_ids for index in chunk.member_indices)
    ]

    assert len(fetched) == 4
    assert estimate.requests >= len(fetched)


_UNBOUND_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")
_UNBOUND_DONORS = ("country/DEU", "country/FRA")
_UNBOUND_RECIPIENTS = ("country/ETH", "country/KEN", "country/UGA")
_UNBOUND_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,financingProvider,financingRecipient,unit,"
    "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId"
    "\r\n"
)


def test_a_fully_unbound_role_bearing_group_fetches_every_donor_and_matches_its_estimate():
    """Two members bind neither role, as an "every donor to every recipient" spec does. The
    probe reads coverage across every entity, each fetch lists every covered donor (the smaller
    axis) and leaves recipients open, and admission prices the rows and requests sent."""
    bare_stat_vars = ["EstimateProofUnboundGrants", "EstimateProofUnboundLoans"]
    coverage = build_coverage_index(
        [
            (stat_var, "facet1", donor, recipient, [2020])
            for stat_var in bare_stat_vars
            for donor in _UNBOUND_DONORS
            for recipient in _UNBOUND_RECIPIENTS
        ],
        role_names=dict.fromkeys(bare_stat_vars, _UNBOUND_ROLES),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        rows = "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{donor},{recipient},USD,GrantEquivalent,"
            f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
            for stat_var in str(request.url.params["c[variableMeasured]"]).split(",")
            for donor in _UNBOUND_DONORS
            for recipient in _UNBOUND_RECIPIENTS
        )
        return httpx.Response(
            200,
            text=_UNBOUND_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    member_requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={},
            declared_roles=(_UNBOUND_ROLES.donor, _UNBOUND_ROLES.recipient),
            facet_bindings={
                "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
                "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
                "unit": FacetBinding(state="bound", ref="USD"),
            },
            window=RequestedWindow(kind="all"),
        )
        for stat_var in bare_stat_vars
    ]
    graph = FakeGraphReader()
    estimate = sync_estimate(
        member_requests,
        index=coverage,
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
    )

    result = materialise_group(
        member_requests,
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)),
        graph=graph,
        parties={},
        materialiser_build="test-build",
        capability_version="cap-v1",
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    assert estimate.rows == 12
    assert len(sent) == estimate.requests
    for request in sent:
        assert request.url.params["c[financingProvider]"] == ",".join(_UNBOUND_DONORS)
        assert "c[financingRecipient]" not in request.url.params
    assert result.coverage.rows == estimate.rows
    assert graph.calls["observation_facets_batch_many"] == 0


def test_an_unbound_role_bearing_group_with_a_range_window_matches_its_estimate():
    """In the 2020 window one donor reaches two recipients. Across all years 250 donors reach
    251 recipients, so each fetch lists the 250 donors, which leaves room for one StatVar a
    request. Admission prices that same list: eight requests where a filter clipped to the
    window would predict four."""
    bare_stat_vars = [f"EstimateProofRangeWindow{i}{'x' * 800}" for i in range(8)]
    donors = [f"country/RANGEDONOR{i:03d}" for i in range(249)]
    recipients = [f"country/RANGERECIPIENT{i:03d}" for i in range(249)]
    coverage = build_coverage_index(
        [
            row
            for stat_var in bare_stat_vars
            for row in (
                (stat_var, "facet1", "country/DEU", "country/KEN", [2020]),
                (stat_var, "facet1", "country/DEU", "country/ETH", [2020]),
                *(
                    (stat_var, "facet1", donor, recipient, [2010])
                    for donor, recipient in zip(donors, recipients, strict=True)
                ),
            )
        ],
        role_names=dict.fromkeys(bare_stat_vars, _UNBOUND_ROLES),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
            )
        },
    )
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        rows = "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},country/DEU,{recipient},USD,GrantEquivalent,"
            f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
            for stat_var in str(request.url.params["c[variableMeasured]"]).split(",")
            for recipient in ("country/KEN", "country/ETH")
        )
        return httpx.Response(
            200,
            text=_UNBOUND_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    member_requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={},
            declared_roles=(_UNBOUND_ROLES.donor, _UNBOUND_ROLES.recipient),
            facet_bindings={
                "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
                "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
                "unit": FacetBinding(state="bound", ref="USD"),
            },
            window=RequestedWindow(kind="range", start_year=2020, end_year=2020),
        )
        for stat_var in bare_stat_vars
    ]
    graph = FakeGraphReader()
    estimate = sync_estimate(
        member_requests,
        index=coverage,
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
    )

    result = materialise_group(
        member_requests,
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)),
        graph=graph,
        parties={},
        materialiser_build="test-build",
        capability_version="cap-v1",
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    all_years_donors = ",".join(sorted(["country/DEU", *donors]))
    assert estimate.rows == 16
    assert len(sent) == estimate.requests == 8
    for request in sent:
        assert request.url.params["c[financingProvider]"] == all_years_donors
        assert "c[financingRecipient]" not in request.url.params
    assert result.coverage.rows == estimate.rows


_WINDOW_FACET_METADATA = {
    "facet1": FacetMetadata(
        provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
    )
}
_WINDOW_DONORS = [f"country/WINDOWDONOR{i:03d}" for i in range(250)]
_WINDOW_RECIPIENTS = [f"country/WINDOWRECIPIENT{i:03d}" for i in range(250)]


def _run_windowed_role_bearing_group(
    bare_stat_vars: list[str],
    *,
    role_bindings: dict[str, list[str]],
    pairs: list[tuple[str, str]],
    covered_in_window: int,
) -> tuple[list[httpx.Request], int, int, int]:
    """Runs a role-bearing group over a 2020 range window and returns the requests sent,
    the estimate's requests and rows, and the rows served.

    Every StatVar covers every pair in `pairs` in 2010. The first `covered_in_window` StatVars
    also cover the first pair in 2020, and the SDMX double serves that one row for each.
    """
    in_window = set(bare_stat_vars[:covered_in_window])
    first_donor, first_recipient = pairs[0]
    coverage = build_coverage_index(
        [
            (
                stat_var,
                "facet1",
                donor,
                recipient,
                [2010, 2020] if stat_var in in_window and position == 0 else [2010],
            )
            for stat_var in bare_stat_vars
            for position, (donor, recipient) in enumerate(pairs)
        ],
        role_names=dict.fromkeys(bare_stat_vars, _UNBOUND_ROLES),
        facet_metadata=_WINDOW_FACET_METADATA,
    )
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        rows = "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{first_donor},{first_recipient},USD,"
            f"GrantEquivalent,NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
            for stat_var in str(request.url.params["c[variableMeasured]"]).split(",")
            if stat_var in in_window
        )
        return httpx.Response(
            200,
            text=_UNBOUND_HEADER + rows,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    member_requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings=role_bindings,
            declared_roles=(_UNBOUND_ROLES.donor, _UNBOUND_ROLES.recipient),
            facet_bindings={
                "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
                "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
                "unit": FacetBinding(state="bound", ref="USD"),
            },
            window=RequestedWindow(kind="range", start_year=2020, end_year=2020),
        )
        for stat_var in bare_stat_vars
    ]
    graph = FakeGraphReader()
    estimate = sync_estimate(
        member_requests,
        index=coverage,
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
    )

    result = materialise_group(
        member_requests,
        sdmx=SdmxClient(base_url=_BASE_URL, transport=httpx.MockTransport(handler)),
        graph=graph,
        parties={},
        materialiser_build="test-build",
        capability_version="cap-v1",
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    served = result.coverage.rows
    return sent, estimate.requests, estimate.rows, served


@pytest.mark.parametrize(
    "covered_in_window", [0, 1], ids=["no-coverage-in-window", "one-stat-var-covered-in-window"]
)
def test_an_unbound_group_prices_every_request_its_fetch_sends_outside_the_window(
    covered_in_window: int,
):
    """Ninety-six StatVars cover 250 donors in 2010 and the window asks for 2020. The fetch
    still names every StatVar beside the 250-donor list, which leaves room for three
    288-character dcids a request, so each of its six chunks of sixteen sends six. Admission
    prices all 36 while its row count follows the window."""
    bare_stat_vars = [f"EstimateProofOutsideWindow{i:02d}{'x' * 260}" for i in range(96)]
    sent, estimate_requests, estimate_rows, served = _run_windowed_role_bearing_group(
        bare_stat_vars,
        role_bindings={},
        pairs=list(zip(_WINDOW_DONORS, _WINDOW_RECIPIENTS, strict=True)),
        covered_in_window=covered_in_window,
    )
    assert estimate_rows == served == covered_in_window
    assert len(sent) == estimate_requests == 36
    for request in sent:
        assert request.url.params["c[financingProvider]"] == ",".join(_WINDOW_DONORS)


@pytest.mark.parametrize(
    "covered_in_window", [0, 1], ids=["no-coverage-in-window", "one-stat-var-covered-in-window"]
)
def test_a_bound_role_group_prices_every_request_its_fetch_sends_outside_the_window(
    covered_in_window: int,
):
    """Sixteen StatVars bind one recipient that they cover in 2010 and the window asks for
    2020. The fetch sends each of its four chunks, and admission prices all four."""
    bare_stat_vars = [f"EstimateProofBoundOutsideWindow{i:02d}" for i in range(16)]
    sent, estimate_requests, estimate_rows, served = _run_windowed_role_bearing_group(
        bare_stat_vars,
        role_bindings={_UNBOUND_ROLES.recipient: ["country/KEN"]},
        pairs=[("country/DEU", "country/KEN"), ("country/FRA", "country/KEN")],
        covered_in_window=covered_in_window,
    )
    assert estimate_rows == served == covered_in_window
    assert len(sent) == estimate_requests == 4
    for request in sent:
        assert request.url.params["c[financingRecipient]"] == "country/KEN"


@pytest.mark.parametrize(
    ("build_year", "sent_per_chunk"),
    [pytest.param(2030, 1, id="elects-a-year"), pytest.param(2010, 2, id="elects-none")],
)
def test_a_latest_group_whose_members_end_in_different_years_matches_its_estimate(
    build_year: int, sent_per_chunk: int
):
    """Forty members each hold a series ending after the year the group elects. The build reads
    them by the chunk, never one by one, and reads each chunk again only when the index elects
    no year."""
    years = {"country/R1": [2017, 2018], **{f"country/R{i}": [2016, 2017] for i in range(2, 6)}}
    members = [f"EstimateProofLatest{i:02d}" for i in range(40)]
    held = {
        bare: {place: {str(year): "1" for year in found} for place, found in years.items()}
        for bare in members
    }
    coverage = build_coverage_index(
        [
            (bare, "facet1", "country/DONOR", place, found)
            for bare in members
            for place, found in years.items()
        ],
        role_names=dict.fromkeys(members, RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(
                provenance_id="OECD_DAC2A",
                measurement_method="GrantEquivalent",
                unit="USD",
                observation_period="P1Y",
            )
        },
        build_year=build_year,
    )
    requests = [
        MaterialisationRequest(
            stat_var=f"dcid:{bare}",
            role_bindings={"recipient": sorted(years)},
            declared_roles=("recipient",),
            facet_bindings=_BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        )
        for bare in members
    ]
    sdmx, reads = _family_sdmx(held)

    estimate = sync_estimate(
        requests, index=coverage, member_concurrency=_SETTINGS.mint_member_max_concurrency
    )
    materialise_group(
        requests,
        sdmx=sdmx,
        graph=FakeGraphReader(
            facets={(bare, place): [_facet("facet1")] for bare in members for place in years}
        ),
        parties={},
        materialiser_build="test-build",
        capability_version="cap-v1",
        member_concurrency=_SETTINGS.mint_member_max_concurrency,
        coverage=coverage,
    )

    chunks = len({variables for variables, _period in reads})
    assert 1 < chunks < len(members)
    assert estimate.requests == len(reads) == chunks * sent_per_chunk
