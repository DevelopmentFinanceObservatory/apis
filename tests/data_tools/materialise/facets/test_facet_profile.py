"""A variable's facet profile: the default a mint naming no place, years or facet elects (P4), the
countries fallback mark (P8) and the cache.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet, FacetDefaultPolicy
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxHttpError
from dfo_data_tools.datacommons.sdmx.query import EntityFilter
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_release, bound_release_or_none
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, get_coverage_service
from dfo_data_tools.materialise.facets import (
    facet_profile,
)
from dfo_data_tools.materialise.facets.facet_profile import (
    FacetProfile,
    FacetProfileCache,
    ProfileGap,
    ProfileUnavailable,
    read_facet_profiles,
)
from dfo_data_tools.materialise.reads import default_presence
from dfo_data_tools.materialise.run.pipeline import (
    materialise_spec,
)
from dfo_data_tools.materialise.run.request import (
    MaterialisationRequest,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.materialise._ledger import LEDGER, NORTH, SOUTH, bound_ledger_index
from tests.data_tools.materialise._scope_availability import ScopeAvailability
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.data_tools.release.support import (
    SECOND_VIEW_RELEASES,
    build_view_release,
    open_view_release,
)

_MAX_BYTES = 2 * 1024 * 1024
_ABOUT = "observationAbout"
POPULATION = "Count_Person"
_PROFILE_READS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="profile-test-reads")
_DFO_PROVENANCE = "provenance/OECDDAC1"
_BASE_PROVENANCE = "dc/base/WorldDevelopmentIndicators"
PLACES = ("country/P1", "country/P2", "country/P3")
_ALL = RequestedWindow(kind="all")
_SDMX_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,{role},unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


def _facet(facet_id: str, provenance: str, *, obs_count: int = 60, first: str = "1960") -> Facet:
    return Facet(
        facet_id=facet_id,
        provenance_id=provenance,
        measurement_method="Census",
        unit="Person",
        obs_count=obs_count,
        earliest_date=first,
        latest_date="2025",
    )


_DFO = _facet("fD", _DFO_PROVENANCE)
# More observations than DFO's facet, so it leads wherever DFO precedence does not apply.
_BASE = _facet("fB", _BASE_PROVENANCE, obs_count=66)


def overlap(*, build_id: str = "overlap") -> Catalogue:
    return restrictive_catalogue(
        provenances=[provenance_row(_DFO_PROVENANCE, DFO), provenance_row(_BASE_PROVENANCE, BASE)],
        dfo_variables=[POPULATION],
        base_variables={POPULATION: ([_BASE_PROVENANCE], [])},
        build_id=build_id,
    )


def _base_only(*, build_id: str = "base-only") -> Catalogue:
    return restrictive_catalogue(
        provenances=[provenance_row(_DFO_PROVENANCE, DFO), provenance_row(_BASE_PROVENANCE, BASE)],
        base_variables={POPULATION: ([_BASE_PROVENANCE], [])},
        build_id=build_id,
    )


class ProfileGraph(FakeGraphReader):
    def __init__(self, *, fail: int = 0, gate: threading.Event | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_bytes: list[int | None] = []
        self._fail = fail
        self._gate = gate

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        self.max_bytes.append(max_bytes)
        if self._gate is not None:
            self._gate.wait(5)
        if self._fail:
            self._fail -= 1
            raise GraphReadError("graph read failed")
        return super().observation_facets_batch_many(
            stat_vars=stat_vars, entities=entities, deadline=deadline
        )


class _FailingAvailability(ScopeAvailability):
    """As `Count_Person`'s read does on dev with 500."""

    def __init__(self, *, statuses: Mapping[str, int], failures: int = 1_000, **kwargs) -> None:
        super().__init__(**kwargs)
        self._statuses = statuses
        self._failures = failures

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]:
        failing = [self._statuses[v] for v in variables if v in self._statuses]
        if failing and self._failures:
            self._failures -= 1
            raise SdmxHttpError("server error", upstream_status=failing[0])
        return super().availability_values(
            variables=variables, component=component, filters=filters, max_values=max_values
        )


def _graph(facets_by_place: Mapping[str, list[Facet]], **kwargs) -> ProfileGraph:
    return ProfileGraph(
        facets={(POPULATION, place): facets for place, facets in facets_by_place.items()},
        child_places={("Earth", "Country"): list(PLACES)},
        **kwargs,
    )


def empty_coverage(build: str = "coverage") -> CoverageSnapshot:
    return FakeCoverageService(build_coverage_index([], role_names={}), stamp=build).snapshot()


def _default_ids(profile: FacetProfile | ProfileUnavailable) -> list[str | None]:
    assert isinstance(profile, FacetProfile), profile
    return [facet.facet_id for facet in profile.default]


def _sdmx(
    rows_for: Callable[[httpx.Request], str], *, role: str, availability: ScopeAvailability | None
) -> tuple[SdmxClient, list[httpx.Request]]:
    recorded: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if availability is not None and (response := availability.respond(request)) is not None:
            return response
        recorded.append(request)
        return httpx.Response(
            200,
            text=_SDMX_HEADER.format(role=role) + rows_for(request),
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )

    return SdmxClient(
        base_url="https://ours.example.org", transport=httpx.MockTransport(handler)
    ), recorded


def _mint(
    request: MaterialisationRequest, *, sdmx: SdmxClient, graph: FakeGraphReader, coverage=None
):
    return materialise_spec(
        request,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )


def _dispatched(recorded: list[httpx.Request]) -> list[str]:
    return sorted(
        {
            facet_id
            for request in recorded
            for facet_id in str(request.url.params.get("c[facetId]", "")).split(",")
            if facet_id
        }
    )


def _assert_profile_is_the_mint(profile: FacetProfile, result, recorded) -> None:
    assert sorted(f.facet_id or "" for f in profile.default) == _dispatched(recorded)
    top = profile.default[0]
    refs = {entry["axis"]: entry["ref"] for entry in result.trace.facets}
    assert refs == {
        "provenance": top.provenance_id,
        "measurementMethod": top.measurement_method,
        "unit": top.unit,
    }


@pytest.mark.parametrize(
    ("facets_by_place", "elected"),
    [
        # DFO has one place of three, so the broader base facet serves (decision 14).
        pytest.param(
            {PLACES[0]: [_DFO, _BASE], **{p: [_BASE] for p in PLACES[1:]}},
            "fB",
            id="dfo-narrower",
        ),
        # DFO covers every base place, so it leads despite fewer observations.
        pytest.param({p: [_DFO, _BASE] for p in PLACES}, "fD", id="dfo-as-broad"),
    ],
)
def test_a_subject_only_profile_defaults_to_what_a_no_place_mint_elects(
    bind_catalogue, facets_by_place, elected
):
    bind_catalogue(overlap())
    graph = _graph(facets_by_place)
    availability = graph.scope_availability()

    def rows_for(request: httpx.Request) -> str:
        wanted = set(str(request.url.params.get("c[facetId]", "")).split(","))
        places = str(request.url.params[f"c[{_ABOUT}]"]).split(",")
        return "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{POPULATION},{place},{f.unit},{f.measurement_method},"
            f"P1Y,{f.provenance_id},2023,1,,{f.facet_id}\r\n"
            for place in places
            for f in facets_by_place.get(place, [])
            if f.facet_id in wanted
        )

    sdmx, recorded = _sdmx(rows_for, role=_ABOUT, availability=availability)
    request = MaterialisationRequest(
        stat_var=f"dcid:{POPULATION}",
        role_bindings={},
        declared_roles=(_ABOUT,),
        facet_bindings={},
        window=_ALL,
    )

    result = _mint(request, sdmx=sdmx, graph=graph)
    profile = read_facet_profiles(
        [POPULATION],
        graph=graph,
        availability=availability,
        coverage=empty_coverage().index,
        max_bytes=_MAX_BYTES,
        deadline=None,
    )[POPULATION]

    assert _default_ids(profile) == [elected]
    _assert_profile_is_the_mint(profile, result, recorded)
    assert profile.breadth == {
        facet_id: sum(facet_id in {f.facet_id for f in fs} for fs in facets_by_place.values())
        for facet_id in ("fD", "fB")
    }
    assert profile.places == PLACES
    assert not profile.countries_fallback
    assert graph.max_bytes == [_MAX_BYTES]


_FLOWS = "Amount_Flows"
_RECIPIENTS = ("country/R1", "country/R2", "country/R3")


def test_a_role_bearing_profile_defaults_to_what_a_no_place_mint_elects():
    """Breadth across every role tuple elects `fWide`; a count alone would elect `fLong`."""
    coverage = build_coverage_index(
        [
            *((_FLOWS, "fWide", "country/DONOR", r, [2015]) for r in _RECIPIENTS),
            (_FLOWS, "fLong", "country/DONOR", _RECIPIENTS[0], list(range(2010, 2021))),
        ],
        role_names={_FLOWS: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            "fWide": FacetMetadata(provenance_id="prov/Wide", unit="USD", observation_period="P1Y"),
            "fLong": FacetMetadata(provenance_id="prov/Long", unit="USD", observation_period="P1Y"),
        },
    )

    def rows_for(request: httpx.Request) -> str:
        wanted = set(str(request.url.params.get("c[facetId]", "")).split(","))
        return "".join(
            f"dataflow,DC:DF_OBS(1.0.0),I,{_FLOWS},{r},USD,,P1Y,prov/Wide,2015,1,,fWide\r\n"
            for r in _RECIPIENTS
            if "fWide" in wanted
        )

    sdmx, recorded = _sdmx(rows_for, role="recipient", availability=None)
    graph = ProfileGraph()
    request = MaterialisationRequest(
        stat_var=f"dcid:{_FLOWS}",
        role_bindings={},
        declared_roles=("recipient",),
        facet_bindings={},
        window=_ALL,
    )

    result = _mint(request, sdmx=sdmx, graph=graph, coverage=coverage)
    profile = read_facet_profiles(
        [_FLOWS],
        graph=graph,
        availability=ScopeAvailability(data=[]),
        coverage=coverage,
        max_bytes=_MAX_BYTES,
        deadline=None,
    )[_FLOWS]

    assert _default_ids(profile) == ["fWide"]
    _assert_profile_is_the_mint(profile, result, recorded)
    assert profile.breadth == {"fWide": 3, "fLong": 1}
    assert profile.places_by_facet == {}
    # Coverage answers a role-bearing variable, so no graph facets are read.
    assert graph.max_bytes == []


@pytest.mark.parametrize(
    ("declared", "default"),
    [
        pytest.param(None, ["fFull"], id="ranked"),
        pytest.param("ONEClimateFinanceWeighting", ["fWeighting"], id="declared"),
    ],
)
def test_a_role_bearing_profile_defaults_to_the_method_the_graph_declares(declared, default):
    coverage = build_coverage_index(
        [
            *((_FLOWS, "fFull", "country/DONOR", r, [2022]) for r in _RECIPIENTS),
            (_FLOWS, "fWeighting", "country/DONOR", _RECIPIENTS[0], [2022]),
        ],
        role_names={_FLOWS: RoleNames(donor="donor", recipient="recipient")},
        facet_metadata={
            facet_id: FacetMetadata(
                provenance_id="provenance/ONEClimateFinance",
                measurement_method=method,
                unit="USDollar",
                observation_period="P1Y",
            )
            for facet_id, method in (
                ("fFull", "OECDClimateFinanceFullValue"),
                ("fWeighting", "ONEClimateFinanceWeighting"),
            )
        },
    )
    policies = (
        {}
        if declared is None
        else {
            (_FLOWS, "measurementMethod"): FacetDefaultPolicy(
                resolved_ref=declared,
                policy_node="defaultMeasurementMethod",
                policy_version="1",
                selection_reason="graph_declared",
            )
        }
    )

    profile = read_facet_profiles(
        [_FLOWS],
        graph=ProfileGraph(policies=policies),
        availability=ScopeAvailability(data=[]),
        coverage=coverage,
        max_bytes=_MAX_BYTES,
        deadline=None,
    )[_FLOWS]

    assert _default_ids(profile) == default


def test_a_declared_dataset_s_member_facets_profile_under_the_dataset(bind_catalogue):
    north, south = _facet("fN", NORTH), _facet("fS", SOUTH, obs_count=66)
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(NORTH, DFO), provenance_row(SOUTH, DFO)],
            dfo_variables=[POPULATION],
        )
    )
    graph = _graph({PLACES[0]: [north], **{p: [south] for p in PLACES[1:]}})

    with bound_ledger_index():
        profile = read_facet_profiles(
            [POPULATION],
            graph=graph,
            availability=graph.scope_availability(),
            coverage=empty_coverage().index,
            max_bytes=_MAX_BYTES,
            deadline=None,
        )[POPULATION]

    assert isinstance(profile, FacetProfile), profile
    assert {(c.facet_id, c.dataset_id) for c in profile.candidates} == {
        ("fN", LEDGER),
        ("fS", LEDGER),
    }
    assert {f.dataset_id for f in profile.default} == {LEDGER}


@pytest.mark.parametrize(
    ("statuses", "fallback"),
    [
        pytest.param({POPULATION: 500}, True, id="availability-500"),
        pytest.param({}, False, id="availability-lists"),
    ],
)
def test_a_scope_that_falls_back_to_countries_is_marked(bind_catalogue, statuses, fallback):
    bind_catalogue(overlap())
    # Earth has data too, so the countries fallback does not reach it.
    graph = _graph({**{p: [_BASE] for p in PLACES}, "Earth": [_BASE]})
    availability = _FailingAvailability(
        statuses=statuses, data=[(POPULATION, p) for p in (*PLACES, "Earth")]
    )

    profile = read_facet_profiles(
        [POPULATION],
        graph=graph,
        availability=availability,
        coverage=empty_coverage().index,
        max_bytes=_MAX_BYTES,
        deadline=None,
    )[POPULATION]

    assert profile.countries_fallback is fallback
    assert profile.places == (PLACES if fallback else (*PLACES, "Earth"))
    assert _default_ids(profile) == ["fB"]


@pytest.fixture
def executor() -> Iterator[ThreadPoolExecutor]:
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="profile-test") as pool:
        yield pool


def _cache(
    graph, executor, *, availability=None, flight_timeout_s: float = 5.0
) -> FacetProfileCache:
    return FacetProfileCache(
        graph=graph,
        availability=availability or graph.scope_availability(),
        executor=executor,
        reads=_PROFILE_READS,
        generation=FakeGeneration(token="g1"),
        flight_timeout_s=flight_timeout_s,
        maxsize=16,
        max_bytes=_MAX_BYTES,
    )


# DFO and base cover every place, so DFO leads under the overlap catalogue and base under the other.
EVERY_PLACE_BOTH = {p: [_DFO, _BASE] for p in PLACES}


def test_each_catalogue_build_is_its_own_entry_and_a_repeat_is_a_hit(executor):
    graph = _graph(EVERY_PLACE_BOTH)
    cache = _cache(graph, executor)
    coverage = empty_coverage()

    def default(catalogue: Catalogue) -> list[str | None]:
        found = cache.profiles([POPULATION], catalogue=catalogue, coverage=coverage, deadline=None)
        return _default_ids(found[POPULATION])

    assert default(overlap()) == ["fD"]
    assert default(_base_only()) == ["fB"]
    assert default(overlap()) == ["fD"]
    assert len(graph.max_bytes) == 2


def test_another_coverage_build_is_another_entry(executor):
    graph = _graph(EVERY_PLACE_BOTH)
    cache = _cache(graph, executor)

    for build in ("coverage-1", "coverage-2", "coverage-1"):
        cache.profiles(
            [POPULATION], catalogue=overlap(), coverage=empty_coverage(build), deadline=None
        )

    assert len(graph.max_bytes) == 2


@pytest.mark.parametrize(
    ("second_release", "shared"), SECOND_VIEW_RELEASES.values(), ids=SECOND_VIEW_RELEASES
)
def test_a_release_serving_the_same_views_shares_the_profile(
    executor, tmp_path: Path, second_release: dict[str, str], shared: bool
):
    graph = _graph(EVERY_PLACE_BOTH)
    cache = _cache(graph, executor)
    first = open_view_release(tmp_path / "a")
    second = open_view_release(tmp_path / "b", **second_release)

    for release in (first, second):
        with bound_release(release):
            cache.profiles(
                [POPULATION],
                catalogue=overlap(),
                coverage=get_coverage_service().snapshot(),
                deadline=None,
            )

    assert len(graph.max_bytes) == (1 if shared else 2)


def test_a_flight_reads_under_the_catalogue_it_is_keyed_on(executor):
    """A flight would otherwise inherit the caller's bound catalogue."""
    cache = _cache(_graph(EVERY_PLACE_BOTH), executor)

    with bound_catalogue(overlap()):
        found = cache.profiles(
            [POPULATION], catalogue=_base_only(), coverage=empty_coverage(), deadline=None
        )

    assert _default_ids(found[POPULATION]) == ["fB"]


def test_a_flight_reads_under_the_callers_graph_release(executor, tmp_path: Path):
    """A flight runs in an empty context, so it binds the caller's release."""
    manifest = build_view_release((tmp_path / "releases").as_uri())
    release = ReleaseService(
        uri=(tmp_path / "releases").as_uri(), local_dir=tmp_path / "local"
    ).snapshot()
    seen: list[str | None] = []

    class _ReleaseRecordingGraph(ProfileGraph):
        def observation_facets_batch_many(self, **kwargs):
            bound = bound_release_or_none()
            seen.append(bound.release_id if bound is not None else None)
            return super().observation_facets_batch_many(**kwargs)

    cache = _cache(
        _ReleaseRecordingGraph(
            facets={(POPULATION, place): [_DFO, _BASE] for place in PLACES},
            child_places={("Earth", "Country"): list(PLACES)},
        ),
        executor,
    )

    with bound_release(release):
        cache.profiles([POPULATION], catalogue=overlap(), coverage=empty_coverage(), deadline=None)

    assert seen and set(seen) == {manifest.release_id}


@pytest.mark.parametrize(
    ("flight_timeout_s", "wait_s"),
    [
        pytest.param(0.2, None, id="flight-deadline"),
        pytest.param(5.0, 0.2, id="caller-deadline"),
    ],
)
def test_a_late_flight_is_a_timeout_gap_and_stores_nothing(executor, flight_timeout_s, wait_s):
    gate = threading.Event()
    graph = _graph(EVERY_PLACE_BOTH, gate=gate)
    cache = _cache(graph, executor, flight_timeout_s=flight_timeout_s)
    catalogue, coverage = overlap(), empty_coverage()
    try:
        late = cache.profiles(
            [POPULATION],
            catalogue=catalogue,
            coverage=coverage,
            deadline=None if wait_s is None else time.monotonic() + wait_s,
        )
    finally:
        gate.set()

    assert late == {POPULATION: ProfileUnavailable(stat_var=POPULATION, gap=ProfileGap.TIMEOUT)}
    if wait_s is None:
        # The expired flight published nothing.
        found = cache.profiles([POPULATION], catalogue=catalogue, coverage=coverage, deadline=None)
        assert _default_ids(found[POPULATION]) == ["fD"]
        assert len(graph.max_bytes) == 2


@pytest.mark.parametrize(
    ("graph_failures", "statuses", "gap"),
    [
        pytest.param(1, {}, ProfileGap.FAILED, id="graph-read-fails"),
        # A gateway status leaves the scope a countries fallback for that read only.
        pytest.param(0, {POPULATION: 503}, ProfileGap.UNSETTLED_SCOPE, id="scope-unsettled"),
    ],
)
def test_a_failed_flight_is_a_gap_and_the_next_call_reads_again(
    executor, graph_failures, statuses, gap
):
    graph = _graph(EVERY_PLACE_BOTH, fail=graph_failures)
    availability = _FailingAvailability(
        statuses=statuses, failures=1, data=[(POPULATION, p) for p in PLACES]
    )
    cache = _cache(graph, executor, availability=availability)
    catalogue, coverage = overlap(), empty_coverage()

    failed = cache.profiles([POPULATION], catalogue=catalogue, coverage=coverage, deadline=None)
    profile = cache.profiles([POPULATION], catalogue=catalogue, coverage=coverage, deadline=None)[
        POPULATION
    ]

    assert failed == {POPULATION: ProfileUnavailable(stat_var=POPULATION, gap=gap)}
    assert isinstance(profile, FacetProfile)
    assert [facet.facet_id for facet in profile.default] == ["fD"]
    assert not profile.countries_fallback


_SIBLINGS = ("Var_A", "Var_B", "Var_C")


@pytest.mark.parametrize(
    ("fault", "gap"),
    [
        pytest.param("unsettled", ProfileGap.UNSETTLED_SCOPE, id="unsettled-scope"),
        # A read error is transient, anything else a defect.
        pytest.param(GraphReadError("read failed"), ProfileGap.FAILED, id="own-probe-read-fails"),
        pytest.param(ValueError("bug"), ProfileGap.DEFECT, id="own-probe-defect"),
    ],
)
def test_one_failing_variable_fails_alone_and_its_siblings_are_cached(
    executor, monkeypatch, fault, gap
):
    # Var_B has a separate facet, so a probe can tell its read from its siblings'.
    held = {"Var_A": _BASE, "Var_B": _facet("fVarB", _BASE_PROVENANCE), "Var_C": _BASE}
    graph = ProfileGraph(
        facets={(sv, place): [held[sv]] for sv in _SIBLINGS for place in PLACES},
        child_places={("Earth", "Country"): list(PLACES)},
    )
    availability = _FailingAvailability(
        statuses={"Var_B": 503} if fault == "unsettled" else {},
        data=[(sv, place) for sv in _SIBLINGS for place in PLACES],
    )
    if isinstance(fault, Exception):
        real_probe = facet_profile.subject_probe

        def probe(by_entity, places):
            if any(f.facet_id == "fVarB" for facets in by_entity.values() for f in facets):
                raise fault
            return real_probe(by_entity, places)

        monkeypatch.setattr(facet_profile, "subject_probe", probe)
    flights: list[tuple[str, ...]] = []
    real_profiles = facet_profile.read_facet_profiles

    def recording_profiles(stat_vars, **kwargs):
        flights.append(tuple(stat_vars))
        return real_profiles(stat_vars, **kwargs)

    monkeypatch.setattr(facet_profile, "read_facet_profiles", recording_profiles)
    cache = _cache(graph, executor, availability=availability)
    catalogue, coverage = overlap(), empty_coverage()

    first = cache.profiles(_SIBLINGS, catalogue=catalogue, coverage=coverage, deadline=None)
    second = cache.profiles(_SIBLINGS, catalogue=catalogue, coverage=coverage, deadline=None)

    for outcome in (first, second):
        assert outcome["Var_B"] == ProfileUnavailable(stat_var="Var_B", gap=gap)
        assert _default_ids(outcome["Var_A"]) == _default_ids(outcome["Var_C"]) == ["fB"]
    # Each variable reads in a separate flight.
    assert sorted(flights[:3]) == [(sv,) for sv in _SIBLINGS]
    assert flights[3:] == [("Var_B",)]


class _PairCappedGraph(ProfileGraph):
    """Raises the byte cap past `cap_pairs` variable and place pairs, as a read past `MAX_BYTES`
    would.
    """

    def __init__(self, *, cap_pairs: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._cap_pairs = cap_pairs
        self.reads: list[tuple[tuple[str, ...], tuple[str, ...]]] = []

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        self.reads.append((tuple(stat_vars), tuple(entities)))
        if len(stat_vars) * len(entities) > self._cap_pairs:
            raise GraphCapExceededError(
                "cap", cap_kind="bytes", cap=max_bytes or 0, observed=(max_bytes or 0) + 1
            )
        return super().observation_facets_batch_many(
            stat_vars=stat_vars, entities=entities, deadline=deadline, max_bytes=max_bytes
        )


@pytest.mark.parametrize(
    ("pairs_per_read", "cap_pairs", "largest_read"),
    [
        pytest.param(3, 9, 3, id="chunked-by-pairs"),
        # Past the cap, the read is halved, places first and then variables.
        pytest.param(1_000, 2, 2, id="halved-past-the-cap"),
    ],
)
def test_a_wide_scope_reads_in_chunks_and_each_facet_keeps_every_place(
    monkeypatch, pairs_per_read, cap_pairs, largest_read
):
    monkeypatch.setattr(facet_profile, "PAIRS_PER_READ", pairs_per_read)
    graph = _PairCappedGraph(
        cap_pairs=cap_pairs,
        facets={(sv, place): [_BASE] for sv in _SIBLINGS for place in PLACES},
        child_places={("Earth", "Country"): list(PLACES)},
    )

    with bound_catalogue(overlap()):
        outcomes = read_facet_profiles(
            _SIBLINGS,
            graph=graph,
            availability=graph.scope_availability(),
            coverage=empty_coverage().index,
            max_bytes=_MAX_BYTES,
            deadline=None,
        )

    served = [(svs, places) for svs, places in graph.reads if len(svs) * len(places) <= cap_pairs]
    assert max(len(svs) * len(places) for svs, places in served) == largest_read
    for sv in _SIBLINGS:
        outcome = outcomes[sv]
        assert isinstance(outcome, FacetProfile), outcome
        assert outcome.breadth == {"fB": len(PLACES)}
        assert outcome.places_by_facet == {"fB": frozenset(PLACES)}
    assert sorted((sv, p) for svs, places in served for sv in svs for p in places) == sorted(
        (sv, p) for sv in _SIBLINGS for p in PLACES
    )


class _TogetherGraph(ProfileGraph):
    """Serial reads break the barrier at its timeout."""

    def __init__(self, *, reads: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self._together = threading.Barrier(reads, timeout=5.0)

    def observation_facets_batch_many(self, **kwargs) -> dict[str, dict[str, list[Facet]]]:
        self._together.wait()
        return super().observation_facets_batch_many(**kwargs)


def test_the_widest_default_scope_reads_its_chunks_side_by_side():
    """At `place_scope.MAX_EVERY_PLACE` places, so the flight's budget covers one read, not one per
    chunk.
    """
    places = [f"country/P{n:04}" for n in range(default_presence.MAX_EVERY_PLACE)]
    graph = _TogetherGraph(
        reads=-(-len(places) // facet_profile.PAIRS_PER_READ),
        facets={(POPULATION, place): [_BASE] for place in places},
        child_places={("Earth", "Country"): places},
    )

    with (
        bound_catalogue(overlap()),
        ThreadPoolExecutor(max_workers=facet_profile.CHUNK_READS) as reads,
    ):
        outcome = read_facet_profiles(
            [POPULATION],
            graph=graph,
            availability=graph.scope_availability(),
            coverage=empty_coverage().index,
            max_bytes=_MAX_BYTES,
            deadline=None,
            reads=reads,
        )[POPULATION]

    assert isinstance(outcome, FacetProfile), outcome
    assert outcome.breadth == {"fB": len(places)}


class _SlowVariableGraph(ProfileGraph):
    def __init__(self, *, slow: str, released: threading.Event, **kwargs) -> None:
        super().__init__(**kwargs)
        self._slow = slow
        self._released = released

    def observation_facets_batch_many(self, **kwargs) -> dict[str, dict[str, list[Facet]]]:
        if self._slow in kwargs["stat_vars"]:
            self._released.wait(30)
        return super().observation_facets_batch_many(**kwargs)


def test_a_cold_batch_stores_each_variable_that_finishes_and_a_retry_reads_the_rest(
    executor, monkeypatch
):
    """A variable that outlasts the flight's budget times out alone, and its siblings are stored."""
    released = threading.Event()
    graph = _SlowVariableGraph(
        slow="Var_B",
        released=released,
        facets={(sv, place): [_BASE] for sv in _SIBLINGS for place in PLACES},
        child_places={("Earth", "Country"): list(PLACES)},
    )
    flights: list[tuple[str, ...]] = []
    real_profiles = facet_profile.read_facet_profiles

    def recording_profiles(stat_vars, **kwargs):
        flights.append(tuple(stat_vars))
        return real_profiles(stat_vars, **kwargs)

    monkeypatch.setattr(facet_profile, "read_facet_profiles", recording_profiles)
    # Only the blocked variable can outlast this budget, even on a busy machine.
    cache = _cache(graph, executor, flight_timeout_s=3.0)
    catalogue, coverage = overlap(), empty_coverage()

    try:
        first = cache.profiles(_SIBLINGS, catalogue=catalogue, coverage=coverage, deadline=None)
        second = cache.profiles(_SIBLINGS, catalogue=catalogue, coverage=coverage, deadline=None)
    finally:
        released.set()

    for outcome in (first, second):
        assert outcome["Var_B"] == ProfileUnavailable(stat_var="Var_B", gap=ProfileGap.TIMEOUT)
        assert _default_ids(outcome["Var_A"]) == _default_ids(outcome["Var_C"]) == ["fB"]
    assert flights.count(("Var_A",)) == flights.count(("Var_C",)) == 1


def test_one_variable_at_one_place_past_the_cap_fails_the_read():
    graph = _PairCappedGraph(
        cap_pairs=0,
        facets={(POPULATION, place): [_BASE] for place in PLACES},
        child_places={("Earth", "Country"): list(PLACES)},
    )

    with bound_catalogue(overlap()), pytest.raises(GraphCapExceededError):
        read_facet_profiles(
            [POPULATION],
            graph=graph,
            availability=graph.scope_availability(),
            coverage=empty_coverage().index,
            max_bytes=_MAX_BYTES,
            deadline=None,
        )
