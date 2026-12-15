"""Mints of members that bind no entity through the spec door and the worker. Each member's
fetch names the places the probe resolved for it, and a member's `content_version` is the same
through both.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import httpx
import pytest

import dfo_data_tools.materialise.facets.facets as facets
import dfo_data_tools.materialise.reads.place_scope as place_scope
from dfo_apis.datasets.identities.adapter import build_identity_document
from dfo_apis.datasets.identities.shape import resolve_shape
from dfo_apis.datasets.serving.heads import kinds
from dfo_apis.datasets.wire.models.mint import Scope
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.reads import default_presence
from dfo_data_tools.materialise.reads.default_presence import read_default_presence
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.doors.stored.test_pin_door import FakeArtifactReferenceWriter
from tests.apis.datasets.doors.worker.test_worker_e2e import api_and_worker
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.datasets.wire.test_version_record_writer import RecordingVersionRecordWriter
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.materialise._scope_availability import ScopeAvailability

_BASE_URL = "https://datacommons.one.org/core/api"
_KEN, _TGO, _UGA = "country/KEN", "country/TGO", "country/UGA"

# `_AID` is role-bearing and lives in coverage. `_POPULATION` holds data at two countries and
# a worldwide total. `_WORLD` holds a worldwide total alone.
_AID = "AidDisbursements"
_POPULATION = "Count_Person"
_WORLD = "WorldTotal"
_STAT_VARS = (_AID, _POPULATION, _WORLD)
_SUBJECT_DATA = (
    (_POPULATION, _KEN),
    (_POPULATION, _TGO),
    (_POPULATION, "Earth"),
    (_WORLD, "Earth"),
)

_FACET = Facet(
    facet_id="facet1",
    provenance_id="OECD_DAC2A",
    measurement_method="GrantEquivalent",
    unit="USD",
    obs_count=1,
    earliest_date="2015",
    latest_date="2015",
)
_COLUMNS = (
    "unit,measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
    "facetId\r\n"
)
_CELLS = "USD,GrantEquivalent,NotApplicable,OECD_DAC2A,2015,10,,facet1\r\n"


class _PresenceDown(FakeMintGraphReader):
    """Fails every presence read."""

    def entities_with_data_by_variable(self, variable_dcids, entity_dcids, *, deadline=None):
        raise GraphReadError("the presence read failed")


class _NoCountries(FakeMintGraphReader):
    """Lists no country under Earth, and records each presence read it is asked for."""

    def child_places_batch(self, parent_dcids, child_type, *, deadline=None):
        return {parent: [] for parent in parent_dcids}


def _graph(
    reader: type[FakeMintGraphReader] = FakeMintGraphReader,
    *,
    data: Collection[tuple[str, str]] = _SUBJECT_DATA,
) -> FakeMintGraphReader:
    """The role-bearing StatVar, the subject-only StatVars of `data`, the `(StatVar, place)`
    pairs with observations, and Earth's three countries."""
    subject_arcs = {"typeOf": ("StatisticalVariable",), "measuredProperty": ("count",)}
    return reader(
        arcs={
            _AID: {
                "typeOf": ("StatisticalVariable",),
                "observationProperties": ("recipient",),
                "measuredProperty": ("amount",),
            },
            **{stat_var: subject_arcs for stat_var, _place in data},
        },
        facets={key: [_FACET] for key in data},
        labels={"OECD_DAC2A": "OECD DAC2a"},
        child_places={("Earth", "Country"): [_KEN, _TGO, _UGA]},
    )


def _coverage() -> FakeCoverageService:
    return FakeCoverageService(
        build_coverage_index(
            [(_AID, "facet1", ABSENT_ENTITY, _KEN, [2015])],
            role_names={_AID: RoleNames(donor=None, recipient="recipient")},
            facet_metadata={
                "facet1": FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method="GrantEquivalent", unit="USD"
                )
            },
        )
    )


def _sdmx(
    recorded: list[httpx.Request],
    *,
    data: Collection[tuple[str, str]] = _SUBJECT_DATA,
    availability: ScopeAvailability | None = None,
    availability_status: int = 200,
) -> SdmxClient:
    return SdmxClient(
        base_url=_BASE_URL,
        transport=httpx.MockTransport(
            _mixer(
                recorded,
                data=data,
                availability=availability,
                availability_status=availability_status,
            )
        ),
    )


def _mixer(
    recorded: list[httpx.Request],
    *,
    data: Collection[tuple[str, str]] = _SUBJECT_DATA,
    availability: ScopeAvailability | None = None,
    availability_status: int = 200,
) -> Callable[[httpx.Request], httpx.Response]:
    """Serves one row per subject-only variable at each named place it holds data at, as
    `data` lists them, and one role-bearing row for `_AID`, and records each data read.
    Availability reads answer from `availability`, by default the places `data` lists, or fail
    with `availability_status` other than 200."""
    listed = ScopeAvailability(data=data) if availability is None else availability

    def handler(request: httpx.Request) -> httpx.Response:
        if availability_status != 200 and "/availability/" in request.url.path:
            return httpx.Response(availability_status, json={"code": 14, "message": "down"})
        if (response := listed.respond(request)) is not None:
            return response
        recorded.append(request)
        named = str(request.url.params["c[variableMeasured]"]).split(",")
        places = request.url.params.get("c[observationAbout]")
        prefix = "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,"
        if places is None:
            text = f"{prefix}recipient,{_COLUMNS}" + "".join(
                f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{_KEN},{_CELLS}" for stat_var in named
            )
        else:
            text = f"{prefix}observationAbout,{_COLUMNS}" + "".join(
                f"dataflow,DC:DF_OBS(1.0.0),I,{stat_var},{place},{_CELLS}"
                for stat_var in named
                for place in places.split(",")
                if (stat_var, place) in data
            )
        return httpx.Response(
            200, text=text, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )

    return handler


def _filters(recorded: list[httpx.Request]) -> dict[str, dict[str, str]]:
    """The entity filters each StatVar was fetched under."""
    return {
        stat_var: {
            key: value
            for key, value in request.url.params.items()
            if key in ("c[observationAbout]", "c[provider]", "c[recipient]")
        }
        for request in recorded
        for stat_var in str(request.url.params["c[variableMeasured]"]).split(",")
    }


# A subject-only member is fetched at every place it holds data at: Kenya, Togo and Earth's
# total for the population (Uganda holds none), Earth for the worldwide total. The recipient-only
# role-bearing member is fetched at Kenya.
_EXPECTED_FILTERS = {
    _AID: {"c[recipient]": _KEN},
    _POPULATION: {"c[observationAbout]": f"{_KEN},{_TGO},Earth"},
    _WORLD: {"c[observationAbout]": "Earth"},
}
_EXPECTED_ROWS = {_AID: 1, _POPULATION: 3, _WORLD: 1}


def _client(
    recorded: list[httpx.Request],
    *,
    graph: FakeMintGraphReader | None = None,
    version_writer: RecordingVersionRecordWriter | None = None,
    data: Collection[tuple[str, str]] = _SUBJECT_DATA,
    availability: ScopeAvailability | None = None,
    availability_status: int = 200,
):
    store = FakeDatasetStore()
    return make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=_graph(data=data) if graph is None else graph,
        version_writer=version_writer,
        sdmx=_sdmx(
            recorded,
            data=data,
            availability=availability,
            availability_status=availability_status,
        ),
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=_coverage(),
    )


def _sidecar(stat_var: str) -> dict:
    """The canonical definition of `stat_var` with no entity and no facet bound."""
    shape = resolve_shape(f"dcid:{stat_var}", graph=_graph())
    document = build_identity_document(shape, scope=Scope())
    assert document["entities"] == {}
    return {
        "schema_version": 1,
        "spec_id": recompute_identity(document).spec_id,
        "identity": document,
    }


def _spec_body(stat_var: str) -> dict:
    sidecar = _sidecar(stat_var)
    return {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": sidecar["spec_id"], "definition": sidecar},
        "options": {"bundle": False},
    }


def _alone(stat_var: str) -> dict:
    """`stat_var`'s own mint through the spec door, on a fresh deployment."""
    recorded: list[httpx.Request] = []
    resp = _client(recorded).post("/api/datasets", json=_spec_body(stat_var))
    assert resp.status_code == 200, resp.text
    assert _filters(recorded) == {stat_var: _EXPECTED_FILTERS[stat_var]}
    return resp.json()


@pytest.mark.parametrize("stat_var", _STAT_VARS)
def test_a_spec_binding_no_entity_mints_through_the_spec_door(stat_var):
    manifest = _alone(stat_var)

    assert manifest["definition"]["identity"]["entities"] == {}
    assert manifest["coverage"]["rows"] == _EXPECTED_ROWS[stat_var]


def _through_the_worker(body: dict, recorded: list[httpx.Request]) -> dict:
    """Submit `body` over budget and return the manifest the worker produced."""
    api_client, _operation_store, forwarded = api_and_worker(
        graph=_graph(), sdmx=lambda: _sdmx(recorded), coverage=_coverage
    )
    submitted = api_client.post("/api/datasets", json=body)
    assert submitted.status_code == 202, submitted.text
    operation_id = submitted.json()["operation"]["operation_id"]
    assert forwarded == [(operation_id, 0)]
    polled = api_client.get(f"/api/datasets/operations/{operation_id}")
    assert polled.status_code == 200, polled.text
    assert polled.json()["operation"]["status"] == "done", polled.text
    return polled.json()["manifest"]


@pytest.mark.parametrize("stat_var", _STAT_VARS)
def test_the_worker_mints_a_spec_binding_no_entity_as_the_inline_door_does(
    stat_var, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(kinds.spec_id, "within_sync_budget", lambda estimate, **_: False)
    recorded: list[httpx.Request] = []

    manifest = _through_the_worker(_spec_body(stat_var), recorded)

    assert _filters(recorded) == {stat_var: _EXPECTED_FILTERS[stat_var]}
    assert manifest["coverage"]["rows"] == _EXPECTED_ROWS[stat_var]
    monkeypatch.undo()
    assert manifest["content_version"] == _alone(stat_var)["content_version"]


_BODIES = pytest.mark.parametrize("body", [lambda: _spec_body(_POPULATION)], ids=["spec"])


@_BODIES
def test_a_failed_availability_read_mints_the_countries_with_data_and_says_so(body):
    # A gateway status from availability takes the countries fallback for this request: the
    # population at Kenya and Togo, the worldwide total at Earth, which no country holds.
    recorded: list[httpx.Request] = []

    resp = _client(recorded, availability_status=503).post("/api/datasets", json=body())

    assert resp.status_code == 200, resp.text
    assert _filters(recorded)[_POPULATION] == {"c[observationAbout]": f"{_KEN},{_TGO}"}
    assert any(
        warning["code"] == "coverage_below_scope"
        and "full list of places with data was too large or unavailable" in warning["message"]
        for warning in resp.json()["warnings"]
    )


@_BODIES
def test_a_failed_presence_read_refuses_upstream_error_and_records_no_version(body):
    # Availability fails, so the scope falls back to the countries with data. Read as "no
    # country holds data", a failed presence read would mint Earth's worldwide total in place of
    # every country's data.
    recorded: list[httpx.Request] = []
    versions = RecordingVersionRecordWriter()
    client = _client(
        recorded,
        graph=_graph(_PresenceDown),
        version_writer=versions,
        availability_status=503,
    )

    resp = client.post("/api/datasets", json=body())

    assert resp.status_code == 502, resp.text
    problem = resp.json()
    assert (problem["code"], problem["retryable"]) == ("upstream_error", True)
    assert recorded == []
    assert versions.records == []


@_BODIES
def test_an_empty_countries_read_refuses_upstream_error_and_records_no_version(body):
    # Availability fails, so the scope falls back to the countries with data. The graph places
    # every country under Earth, so a read naming none failed. Read as "no country", it would
    # mint Earth's worldwide total in place of every country's data.
    recorded: list[httpx.Request] = []
    versions = RecordingVersionRecordWriter()
    graph = _graph(_NoCountries)
    client = _client(recorded, graph=graph, version_writer=versions, availability_status=503)

    resp = client.post("/api/datasets", json=body())

    assert resp.status_code == 502, resp.text
    problem = resp.json()
    assert (problem["code"], problem["retryable"]) == ("upstream_error", True)
    assert graph.presence_reads == []
    assert recorded == []
    assert versions.records == []


_EVERY_PLACE = {_POPULATION: (_KEN, _TGO, "Earth"), _WORLD: ("Earth",)}
# The fallback: the population's countries, and Earth for the worldwide total, which no country
# holds.
_COUNTRIES = {_POPULATION: (_KEN, _TGO), _WORLD: ("Earth",)}


@pytest.mark.parametrize("full_list", ["answers", "capped"])
@pytest.mark.parametrize("stat_var", [_POPULATION, _WORLD])
def test_a_mint_binding_no_place_serves_the_default_scope_search_resolves(
    stat_var, full_list, monkeypatch: pytest.MonkeyPatch
):
    if full_list == "capped":
        # One place: the population's three are past it, the worldwide total's one is not.
        monkeypatch.setattr(default_presence, "MAX_EVERY_PLACE", 1)
    every_place = full_list == "answers" or stat_var == _WORLD
    # Search takes the default place scope from the same rule over the same mixer.
    scope = read_default_presence(
        graph=_graph(),
        availability=ScopeAvailability(data=_SUBJECT_DATA),
        stat_vars=[stat_var],
        consulted=[stat_var],
    ).scope(stat_var)
    minted: list[httpx.Request] = []

    mint = _client(minted).post("/api/datasets", json=_spec_body(stat_var))

    assert mint.status_code == 200, mint.text
    assert scope == DefaultPlaceScope(
        places=(_EVERY_PLACE if every_place else _COUNTRIES)[stat_var], every_place=every_place
    )
    assert _filters(minted)[stat_var]["c[observationAbout]"].split(",") == list(scope.places)
    # The mint warns of the countries fallback exactly when the scope is one.
    countries_only = [
        warning
        for warning in mint.json()["warnings"]
        if warning["code"] == "coverage_below_scope"
        and "full list of places with data was too large or unavailable" in warning["message"]
    ]
    assert bool(countries_only) is not every_place


_GHOST, _ZAF = "country/SouthAfrica", "country/ZAF"


class _GhostGraph(FakeMintGraphReader):
    """Holds no node for `_GHOST`, though observations are recorded there, as the development
    mixer keys some data to it beside `_ZAF`."""

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        arcs = super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        return {dcid: None if dcid == _GHOST else node for dcid, node in arcs.items()}


def test_a_place_the_graph_holds_no_node_for_is_neither_stated_nor_fetched():
    # Availability lists the population at `_GHOST` and `_ZAF`; the graph knows only `_ZAF`.
    data = ((_POPULATION, _GHOST), (_POPULATION, _ZAF))
    minted: list[httpx.Request] = []

    resp = _client(minted, graph=_graph(_GhostGraph, data=data), data=data).post(
        "/api/datasets", json=_spec_body(_POPULATION)
    )

    assert resp.status_code == 200, resp.text
    assert _filters(minted)[_POPULATION] == {"c[observationAbout]": _ZAF}
    assert [warning["code"] for warning in resp.json()["warnings"]].count(
        "coverage_below_scope"
    ) == 0


def test_a_scope_the_request_deadline_leaves_unread_refuses_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    def out_of_time(*, stat_vars, **_kwargs):
        raise place_scope.PlaceScopeDeadlineError(list(stat_vars))

    monkeypatch.setattr(facets, "read_default_presence", out_of_time)
    recorded: list[httpx.Request] = []

    resp = _client(recorded).post("/api/datasets", json=_spec_body(_POPULATION))

    assert resp.status_code == 504, resp.text
    problem = resp.json()
    assert (problem["code"], problem["retryable"]) == ("timeout", True)
    assert recorded == []
