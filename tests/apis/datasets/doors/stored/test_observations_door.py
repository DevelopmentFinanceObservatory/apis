"""Tests `GET /api/datasets/{spec_id}/{content_version}/observations` over in-memory fakes: each
refusal, each preview mode, labels, conversion, and a pinned version read past expiry."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import cast

import pytest
from fastapi.testclient import TestClient

import dfo_apis.datasets.doors.stored.observations as observations_door
import dfo_apis.search.render.observations
import dfo_apis.search.runtime.observation_settings
import search.engine.region.observations.bulk_role_series
import tests.fixtures
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger, CallerClass
from dfo_apis.datasets.doors.stored.observations import build_observations_door, observations_body
from dfo_apis.datasets.doors.stored.pin import pin_artifact
from dfo_apis.datasets.execution.deps import build_ledger
from dfo_apis.datasets.runtime.config import DEFAULT_FRAME1_DECODE_MAX_BYTES, DatasetsBuildSettings
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts, IndexMemberFacts
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.runtime.observation_settings import ObservationSettings
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.dataset_records.snapshot import (
    WORKING_TIER_RETENTION,
    Revocation,
    StoredVersion,
)
from dfo_apis.stores.dataset_records.version_facts import ManifestFacts
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CodeRow, IndexStamp, PartyRow, StatVarRow
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.materialise.conversion.series_conversion import (
    SeriesConversion,
    encode_series_conversions,
)
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.web.doors import endpoint_exemplars
from tests.apis.datasets._app_factories import offline_allowances
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._deps_doubles import fake_deps_cell, ledger_of
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._materialise_doubles import _FrameTrackingLedger
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    StoreBackedSnapshotReader,
    _store_and_locate,
)
from tests.apis.datasets._version_facts import facts_from_body
from tests.apis.search.support._fake_coverage import FakeCoverageService, patch_coverage
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import build_observations_planned
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.data_tools.materialise._canonical_frame import canonical_frame_of_frame1
from tests.data_tools.materialise._packed_series_conversions import pack_series_conversions
from tests.fixtures import FakeGraph

_NOW = datetime(2026, 6, 1, tzinfo=UTC)
_SPEC = "spec_a"
_CV = "cv1"
_PATH = f"/api/datasets/{_SPEC}/{_CV}/observations"
_PROV = "OECD_DAC2A"
_COLUMNS_STANDARD = (
    "stat_var",
    "observationAbout",
    "time_period",
    "value",
    "unit",
    "measurementMethod",
    "provenance",
    "status",
)
_COLUMNS_FLOW = (
    "stat_var",
    "provider",
    "recipient",
    "time_period",
    "value",
    "unit",
    "measurementMethod",
    "provenance",
    "status",
)
_HEALTH_SV = "Aid_Health"
_EDU_SV = "Aid_Education"
_GROWTH_SV = "GrowthRate_Amount_EconomicActivity_GrossDomesticProduction"
_LABELS = {
    "country/KEN": "Kenya",
    "country/GHA": "Ghana",
    "country/NOR": "Norway",
    "country/FRA": "France",
    "Count_Person": "Population",
    "CRSPurposeCode121": "Basic health (CRS Purpose)",
    "CRSPurposeCode111": "Education, level unspecified (CRS Purpose)",
    "CurrencyEUR": "Euro",
    "GrantEquivalent": "Grant equivalent",
    _HEALTH_SV: "Raw health StatVar name",
    _EDU_SV: "Raw education StatVar name",
}


def _index() -> CodeIndex:
    """One CRS code row whose label drops the graph's suffix, the health and growth-rate
    StatVars' rows, and the flow's parties. The education StatVar is left to the graph's
    arcs."""
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test",
        ),
        declarations=(),
        codes=(
            CodeRow(
                dcid="CRSPurposeCode121",
                code_system="crsPurpose",
                code="121",
                label="Basic health",
                synonyms=(),
                parent=None,
            ),
        ),
        statvars=(
            StatVarRow(
                dcid=_HEALTH_SV,
                population_type="ODA",
                measured_property="amount",
                stat_type="measuredValue",
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("provider", "recipient"),
                constraint_properties={"crsPurpose": "CRSPurposeCode121"},
            ),
            # A `growthRate`, whose unitless rows a mint now states in `Percent`.
            StatVarRow(
                dcid=_GROWTH_SV,
                population_type="EconomicActivity",
                measured_property="amount",
                stat_type="growthRate",
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("observationAbout",),
                constraint_properties={},
            ),
        ),
        parties=(
            PartyRow(dcid="country/FRA", kind="party"),
            PartyRow(dcid="country/GHA", kind="party"),
            PartyRow(dcid="country/KEN", kind="party"),
        ),
    )


def _graph(*, fail: bool = False) -> FakeMintGraphReader:
    graph = FakeMintGraphReader(
        labels=_LABELS,
        arcs={
            _EDU_SV: {
                "constraintProperties": ("crsPurpose",),
                "crsPurpose": ("CRSPurposeCode111",),
            }
        },
    )
    if fail:

        def broken(dcids: list[str]) -> dict[str, str]:
            raise GraphReadError("graph down")

        graph.node_labels_batch = broken
    return graph


@pytest.fixture(autouse=True, params=["canonical", "frame1"])
def frame_storage(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Runs every case over a version storing its canonical frame and over one storing only its
    frame1 document."""
    monkeypatch.setattr(_World, "storage", request.param)
    return request.param


def _frame(columns: Sequence[str], rows: Sequence[Sequence[object]]) -> bytes:
    return json.dumps(
        {"frame_version": "frame1", "columns": list(columns), "rows": [list(r) for r in rows]}
    ).encode()


def _standard_row(sv: str, place: str, year: str, value: float, *, unit: object = "USD"):
    return (f"dcid:{sv}", place, year, value, unit, "GrantEquivalent", _PROV, None)


def _flow_row(sv: str, recipient: str, year: str, value: float, *, unit: object = "USD"):
    return (f"dcid:{sv}", "country/FRA", recipient, year, value, unit, None, _PROV, None)


def _body(
    *,
    entities: Mapping[str, Sequence[str]],
    roles: Sequence[str],
    members: Sequence[str],
    places: int,
    series_count: int | None,
    window: str = "all",
    unit_request: Mapping[str, object] | None = None,
    conversions: Mapping | None = None,
    encode: Callable[[Mapping], object] = encode_series_conversions,
    default_scope_plural: bool | None = False,
) -> dict[str, object]:
    """A definition version body. `default_scope_plural=None` leaves the key out, as a body
    minted before it stored the fact does."""
    identity: dict[str, object] = {
        "identity_version": "spec1",
        "shape": {"kind": "statvar_schema", "measured_property": "amount"},
        "slots": [],
        "entities": dict(entities),
        "requested_window": {"kind": window},
    }
    if unit_request is not None:
        identity["facets"] = {"unit": {"state": "value", "request": dict(unit_request)}}
    trace: dict[str, object] = {
        "resolved_stat_vars": [
            {"ref": f"dcid:{sv}", "roles": list(roles), "observation_count": 1} for sv in members
        ]
    }
    if unit_request is not None:
        trace["conversion"] = [{"recipe": "usd-to-eur"}]
    body: dict[str, object] = {
        "schema_version": 1,
        "definition": {"schema_version": 1, "spec_id": _SPEC, "identity": identity},
        "content_version": _CV,
        "prepared_at": "2026-01-01T00:00:00Z",
        "coverage": {
            "rows": 1,
            "dimensions": [{"label": role, "count": places} for role in roles],
        },
        "citation": {"text": "", "sources": []},
        "trace": trace,
        "warnings": [],
        "series_count": series_count,
    }
    if conversions:
        body["series_conversions"] = encode(conversions)
    if default_scope_plural is not None:
        body["default_scope_plural"] = default_scope_plural
    return body


class _World:
    """One stored version, its stored frame and a listable CSV, behind the door on a test app
    whose request scope binds a catalogue listing `_PROV`. `frame` is a frame1 document, stored
    as given or as its canonical frame (`storage`)."""

    storage = "canonical"

    def __init__(
        self,
        body: Mapping[str, object],
        frame: bytes | None,
        *,
        graph: FakeMintGraphReader | None = None,
        reader: FakeSnapshotReader | None = None,
        store: FakeArtifactStore | None = None,
        now: datetime = _NOW,
        base_content_version: str | None = None,
        permits: ByteLedger | None = None,
    ) -> None:
        self.permits = permits if permits is not None else ledger_of(1)
        self.store = store if store is not None else FakeArtifactStore()
        self.reader = reader if reader is not None else FakeSnapshotReader()
        self.reader.versions[(_SPEC, _CV)] = StoredVersion(
            subject_id=_SPEC,
            subject_kind="spec",
            content_version=_CV,
            schema_version=1,
            facts=facts_from_body(body),
            base_content_version=base_content_version,
        )
        locations = [_store_and_locate(self.store, b"csv")]
        if frame is not None and self.storage == "canonical":
            locations.append(
                _store_and_locate(
                    self.store,
                    canonical_frame_of_frame1(frame),
                    rendering={"format": "frame"},
                    media_type=CANONICAL_FRAME_MEDIA_TYPE,
                )
            )
        elif frame is not None:
            locations.append(
                _store_and_locate(
                    self.store,
                    frame,
                    rendering={"format": "frame1"},
                    media_type=FRAME1_MEDIA_TYPE,
                )
            )
        self.reader.locations[(_SPEC, _CV)] = locations
        self.graph = graph if graph is not None else _graph()
        self.catalogue = FakeCatalogue(
            provenances={_PROV: provenance_row(_PROV, DFO, source="OECD")}
        )
        self.now = now

    def client(self) -> TestClient:
        door = build_observations_door(
            deps=fake_deps_cell(
                spec_reader=FakeSpecReader(spec_ids=[_SPEC]),
                snapshot_reader=self.reader,
                artifact_store=self.store,
                graph=self.graph,
                code_index=_index(),
                now=lambda: self.now,
                materialise_ledger=self.permits,
            )
        )
        catalogue = self.catalogue
        surface = Surface(
            name="datasets",
            prefix="/api/datasets",
            router=door.router,
            capability_version=DATASETS_CAPABILITY_VERSION,
            codes=DATASETS_CODE_CATALOGUE,
            classify=door.classify,
            exception_types=door.exception_types,
            exception_exemplars=endpoint_exemplars((door,)),
            # Binds `datasets.observations`, so a refusal takes its status from that endpoint's
            # registry mappings, as it does when served.
            registry_endpoints=door.registry_endpoints,
            request_scope=lambda: bound_catalogue(catalogue),
        )
        return TestClient(create_app([surface]), raise_server_exceptions=False)

    def get(self, path: str = _PATH):
        with self.client() as client:
            return client.get(path)


@pytest.fixture
def small_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """A preview cap of two series and a role bulk of two shown series."""
    monkeypatch.setattr(
        dfo_apis.search.runtime.observation_settings,
        "SETTINGS",
        ObservationSettings(obs_preview_max_pairs=2, role_bulk_series_max=2),
    )


def _standard_world(**overrides) -> _World:
    rows = [
        _standard_row("Count_Person", "country/KEN", "2020", 50.0),
        _standard_row("Count_Person", "country/KEN", "2021", 52.0),
        _standard_row("Count_Person", "country/GHA", "2021", 30.0),
    ]
    body = _body(
        entities={"observationAbout": ["country/KEN", "country/GHA"]},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=2,
        series_count=2,
    )
    return _World(body, _frame(_COLUMNS_STANDARD, rows), **overrides)


def _series_brief(payload: Mapping) -> list[tuple[str, list[tuple[str, float]]]]:
    return [
        (
            ",".join(entity["ref"] for entity in series["entities"]),
            [(point["date"], point["value"]) for point in series["points"]],
        )
        for series in payload["series"]
    ]


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


def _unregistered(world: _World) -> str:
    return "/api/datasets/spec_other/cv1/observations"


def _unknown_version(world: _World) -> str:
    return f"/api/datasets/{_SPEC}/cv_missing/observations"


def _revoked(world: _World) -> str:
    world.reader.revocations[(_SPEC, _CV)] = Revocation(reason="takedown", revoked_at=_NOW)
    return _PATH


def _expired(world: _World) -> str:
    world.now = _NOW + WORKING_TIER_RETENTION + timedelta(days=1)
    return _PATH


def _only_a_superseded_bundle(world: _World) -> str:
    """The listable CSV is replaced by an unpinned bundle with no rendition, which a snapshot
    does not list, and the stored frame, which a snapshot lists when it is the canonical frame,
    is past working-tier retention, so the version has no listable rendering left."""
    bundle = _store_and_locate(
        world.store,
        b"zip",
        rendering={"format": "csv", "bundle": True},
        media_type="application/zip",
    )
    frame = world.reader.locations[(_SPEC, _CV)][1]
    expired = replace(frame, stored_at=_NOW - WORKING_TIER_RETENTION - timedelta(seconds=1))
    world.reader.locations[(_SPEC, _CV)] = [bundle, expired]
    return _PATH


def _collection(world: _World) -> str:
    return "/api/datasets/col_a/cv1/observations"


def _graph_down(world: _World) -> str:
    world.graph = _graph(fail=True)
    return _PATH


def _provenance_names_down(world: _World) -> str:
    """The catalogue does not list `_PROV`, and the read that would name it fails."""

    def broken(dcids, *, properties, deadline=None):
        raise GraphReadError("graph down")

    world.catalogue = FakeCatalogue()
    world.graph.node_arc_targets_many = broken
    return _PATH


@pytest.mark.parametrize(
    ("arrange", "status", "code"),
    [
        (_unregistered, 404, "spec_not_found"),
        (_unknown_version, 404, "snapshot_not_found"),
        (_revoked, 410, "snapshot_revoked"),
        (_expired, 410, "artifact_expired"),
        (_only_a_superseded_bundle, 410, "artifact_expired"),
        # A retired `col_` id is outside the id grammar, so it matches no route.
        (_collection, 404, "not_found"),
        (_graph_down, 503, "service_unavailable"),
        (_provenance_names_down, 503, "service_unavailable"),
    ],
)
def test_snapshot_and_route_refusals(arrange, status: int, code: str):
    world = _standard_world()
    response = world.get(arrange(world))

    assert response.status_code == status
    assert response.json()["code"] == code


def test_a_graph_failure_is_retryable():
    world = _standard_world(graph=_graph(fail=True))

    assert world.get().json()["retryable"] is True


def test_a_version_without_a_frame1_refuses_observations_unavailable():
    body = _body(
        entities={"observationAbout": ["country/KEN"]},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=1,
        series_count=1,
    )
    response = _World(body, None).get()

    assert (response.status_code, response.json()["code"]) == (404, "observations_unavailable")


def test_a_frame1_document_past_the_decode_bound_refuses_before_it_is_read(frame_storage):
    """A stored frame recorded one byte past `frame1_decode_max_bytes` is past the bound of a
    read that decodes a frame1 document, so the document refuses `over_ceiling` (`bytes`)
    without its object requested, as
    Presentation's frame store refuses it (`tests/apis/presentation/frames/test_frame_store.py`). Its
    record decides that, so it refuses with the materialise permit held, where a wait for the
    permit would refuse a retryable 503. A canonical frame is bounded by the rows its version
    records instead, so it serves."""
    world = _standard_world()
    csv, frame = world.reader.locations[(_SPEC, _CV)]
    world.reader.locations[(_SPEC, _CV)] = [
        csv,
        replace(frame, size_bytes=DEFAULT_FRAME1_DECODE_MAX_BYTES + 1),
    ]

    if frame_storage == "frame1":
        assert _hold_all(world.permits)
        response = world.get()

        assert response.status_code == 422, response.text
        assert (response.json()["code"], response.json()["ceiling_kind"]) == (
            "over_ceiling",
            "bytes",
        )
        assert frame.artifact_digest not in {digest for digest, _tier in world.store.gets}
    else:
        assert world.get().status_code == 200


def _hold_all(ledger: ByteLedger) -> bool:
    """Fill `ledger` for an outside caller, so a read that waited for bytes would refuse."""
    return ledger.try_reserve(ledger.budget, caller=CallerClass.outside) is not None


def _recording_rows(world: _World, rows: int) -> None:
    """Make the version `world` serves record `rows` rows, its frame unchanged."""
    version = world.reader.versions[(_SPEC, _CV)]
    facts = cast(ManifestFacts, version.facts)
    recorded = replace(facts, coverage={**facts.coverage, "rows": rows})
    world.reader.versions[(_SPEC, _CV)] = replace(version, facts=recorded)


def _outside_rows_fitting(series: int) -> int:
    """The most rows a preview of a version of `series` series fits within the outside cap of
    the default ledger (`pricing.observations_bytes`)."""
    cap = build_ledger(DatasetsBuildSettings.from_env()).cap(CallerClass.outside)
    room = cap - pricing.OBSERVATIONS_BASE_BYTES - pricing.OBSERVATIONS_BYTES_PER_SERIES * series
    return room // pricing.OBSERVATIONS_BYTES_PER_ROW


@pytest.mark.parametrize(
    ("rows", "serves"),
    [
        pytest.param(700_001, True, id="past-the-fold-ceiling"),
        pytest.param(_outside_rows_fitting(2), True, id="at-the-bound"),
        pytest.param(_outside_rows_fitting(2) + 1, False, id="one-past-the-bound"),
    ],
)
def test_a_preview_serves_up_to_the_rows_its_price_fits_and_refuses_past_them(
    rows: int, serves: bool
) -> None:
    """A preview's own row bound is the most rows its price fits within the caller's class cap
    (`pricing.observations`), past the fold ceiling: a version of two series recording 700,001
    rows, or as many as fit the outside cap, serves. One row more refuses `over_ceiling`
    (`rows`) on its record, with every byte of the ledger held so a read that waited would
    refuse, its frame never fetched, and the bound as its cap."""
    world = _standard_world(permits=build_ledger(DatasetsBuildSettings.from_env()))
    _recording_rows(world, rows)
    _csv, frame = world.reader.locations[(_SPEC, _CV)]

    if serves:
        response = world.get()
        assert response.status_code == 200, response.text
        return
    ledger = world.permits
    assert ledger.try_reserve(ledger.cap(CallerClass.outside), caller=CallerClass.outside)
    response = world.get()

    assert response.status_code == 422, response.text
    body = response.json()
    assert (body["code"], body["ceiling_kind"]) == ("over_ceiling", "rows")
    assert body["count"] == rows
    assert frame.artifact_digest not in {digest for digest, _tier in world.store.gets}


def test_a_preview_holds_only_its_series_once_its_frame_is_decoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A preview reserves its price for the frame's read and decode, then shrinks to the
    series it keeps (`pricing.observations_retained_bytes`) before the graph reads for labels,
    which it holds through the assembly."""
    ledger = build_ledger(DatasetsBuildSettings.from_env())
    world = _standard_world(permits=ledger)
    decoded: list[dict] = []
    held_at_labels: list[int] = []
    load, constraints = observations_door.load_series_reads, observations_door.member_constraints

    def loading(*args: object, **kwargs: object) -> dict:
        series = load(*args, **kwargs)  # ty: ignore[invalid-argument-type]
        decoded.append(series)
        return series

    def labelling(*args: object, **kwargs: object) -> dict:
        held_at_labels.append(ledger.held_by_class()[CallerClass.outside])
        return constraints(*args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(observations_door, "load_series_reads", loading)
    monkeypatch.setattr(observations_door, "member_constraints", labelling)

    response = world.get()

    assert response.status_code == 200, response.text
    [series] = decoded
    retained = pricing.observations_retained_bytes(
        points=sum(len(read.points) for read in series.values()), series=len(series)
    )
    assert held_at_labels == [retained]
    assert sum(ledger.held_by_class().values()) == 0


def test_a_groupby_collapse_refuses_observations_unavailable():
    world = _standard_world(base_content_version="cv_base")
    response = world.get()

    assert (response.status_code, response.json()["code"]) == (404, "observations_unavailable")
    assert world.store.gets == []


def _converted_body(
    conversions: Mapping | None,
    *,
    places_named: bool = True,
    encode: Callable[[Mapping], object] = encode_series_conversions,
) -> dict[str, object]:
    return _body(
        entities={"observationAbout": ["country/KEN", "country/GHA"]} if places_named else {},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=2,
        series_count=2,
        unit_request={"currency": "EUR", "prices": "current"},
        conversions=conversions,
        encode=encode,
        default_scope_plural=not places_named,
    )


_EUR = {"currency": "EUR", "prices": "current"}
_CONVERTED_ROWS = [
    _standard_row("Count_Person", "country/KEN", "2021", 10.0, unit=_EUR),
    _standard_row("Count_Person", "country/GHA", "2021", 20.0, unit=_EUR),
]


def _conversion(fallbacks: int) -> SeriesConversion:
    return SeriesConversion(
        recipe_id="usd-to-eur",
        table_provenance_id=_PROV,
        exchange_rate_table_version="v7",
        deflator_table_version=None,
        fallback_count=fallbacks,
        fallback_examples=(("country/KEN", "Earth"),) if fallbacks else (),
        projected_count=0,
        projected_examples=(),
    )


_KEN_KEY = ("Count_Person", (("observationAbout", "country/KEN"),))
_GHA_KEY = ("Count_Person", (("observationAbout", "country/GHA"),))


@pytest.mark.parametrize(
    ("conversions", "places_named", "expected"),
    [
        # A scope-wide version answers live's converted-bulk omission, which reads no
        # records, so a version that stores none answers it too.
        pytest.param(
            None, False, (200, "observations_converted_scope_unsupported"), id="no-records-bulk"
        ),
        pytest.param(
            {_KEN_KEY: _conversion(1)},
            True,
            (404, "observations_unavailable"),
            id="a-series-without-its-record",
        ),
    ],
)
def test_a_converted_version_refuses_only_for_a_shown_series_without_its_record(
    conversions, places_named, expected
):
    body = _converted_body(conversions, places_named=places_named)
    response = _World(body, _frame(_COLUMNS_STANDARD, _CONVERTED_ROWS)).get()

    payload = response.json()
    code = payload["omitted"]["reason"] if response.status_code == 200 else payload["code"]
    assert (response.status_code, code) == expected


def test_a_series_stored_under_two_facets_fails_as_a_corrupt_version():
    rows = [
        _standard_row("Count_Person", "country/KEN", "2020", 50.0),
        _standard_row("Count_Person", "country/KEN", "2021", 52.0, unit="EUR"),
    ]
    body = _body(
        entities={"observationAbout": ["country/KEN"]},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=1,
        series_count=1,
    )
    response = _World(body, _frame(_COLUMNS_STANDARD, rows)).get()

    assert (response.status_code, response.json()["code"]) == (500, "internal_error")


# ---------------------------------------------------------------------------
# Preview modes
# ---------------------------------------------------------------------------


def test_a_per_series_version_returns_every_series_labelled_and_sourced():
    world = _standard_world()
    response = world.get()

    assert response.status_code == 200
    assert response.headers["server-timing"].startswith("total;")
    payload = response.json()
    assert (payload["total_obs"], payload["truncated"]) == (3, False)
    assert "omitted" not in payload
    assert _series_brief(payload) == [
        ("country/KEN", [("2020", 50.0), ("2021", 52.0)]),
        ("country/GHA", [("2021", 30.0)]),
    ]
    kenya = payload["series"][0]
    assert kenya["stat_var"] == {"ref": "Count_Person", "label": "Population"}
    assert kenya["entities"] == [
        {"role": "observationAbout", "ref": "country/KEN", "label": "Kenya"}
    ]
    assert kenya["total_obs"] == 2
    # The request-scoped catalogue reached the worker thread, so the provenance carries its row.
    assert [(ref["ref"], ref["source"]["ref"]) for ref in kenya["source_refs"]] == [(_PROV, "OECD")]
    assert kenya["facet"]["measurementMethod"] == {
        "ref": "GrantEquivalent",
        "label": "Grant equivalent",
    }
    assert kenya["facet"]["unit"]["ref"] == "USD"


@pytest.mark.parametrize(("stored", "shown"), [(None, None), ("Percent", "Percent")])
def test_a_version_shows_the_unit_its_stored_frame_holds(stored, shown):
    """A version minted before a `growthRate`'s unitless rows were stated in `Percent` holds
    a null unit cell, and its door shows none though the code index now types the
    `StatVar`: an exact-version read serves what the version holds, as its download does."""
    rows = [_standard_row(_GROWTH_SV, "country/KEN", "2021", 5.6, unit=stored)]
    body = _body(
        entities={"observationAbout": ["country/KEN"]},
        roles=["observationAbout"],
        members=[_GROWTH_SV],
        places=1,
        series_count=1,
    )
    response = _World(body, _frame(_COLUMNS_STANDARD, rows)).get()

    assert response.status_code == 200
    (series,) = response.json()["series"]
    assert series["facet"].get("unit", {}).get("ref") == shown


_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"


@pytest.mark.parametrize(
    ("reporters", "expected"),
    [
        pytest.param(None, {"country/KEN": None, "country/GHA": None}, id="plain-table"),
        pytest.param(
            (_NORTH, _NORTH, _SOUTH),
            {"country/KEN": _NORTH, "country/GHA": _SOUTH},
            id="one-member-a-series",
        ),
        pytest.param(
            (_NORTH, _SOUTH, _SOUTH),
            {"country/KEN": None, "country/GHA": _SOUTH},
            id="two-members-a-series",
        ),
    ],
)
def test_a_series_names_the_member_every_point_of_it_was_reported_under(reporters, expected):
    """A stored frame of a declared dataset names each row's member provenance in its
    `reporting_organisation` column, and the series' provenance facet names the member that
    reported every point of it, none when two did. A stored frame without the column, as
    every plain table's is, reads, and its facets name no member."""
    rows = [
        _standard_row("Count_Person", "country/KEN", "2020", 50.0),
        _standard_row("Count_Person", "country/KEN", "2021", 52.0),
        _standard_row("Count_Person", "country/GHA", "2021", 30.0),
    ]
    columns = _COLUMNS_STANDARD
    if reporters is not None:
        status = columns.index("status")
        columns = (*columns[:status], "reporting_organisation", *columns[status:])
        rows = [
            (*row[:status], reporter, *row[status:])
            for row, reporter in zip(rows, reporters, strict=True)
        ]
    body = _body(
        entities={"observationAbout": ["country/KEN", "country/GHA"]},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=2,
        series_count=2,
    )

    response = _World(body, _frame(columns, rows)).get()

    assert response.status_code == 200, response.text
    named = {}
    for series in response.json()["series"]:
        (entity,) = series["entities"]
        provenance = series["facet"]["provenance"]
        assert provenance["ref"] == _PROV
        reporter = provenance.get("reporting_organisation")
        named[entity["ref"]] = None if reporter is None else reporter["ref"]
    assert named == expected


def test_a_scope_defaulted_version_shows_one_latest_point_per_place():
    rows = [
        _standard_row("Count_Person", "country/KEN", "2020", 50.0),
        _standard_row("Count_Person", "country/KEN", "2021", 52.0),
        _standard_row("Count_Person", "country/GHA", "2021", 30.0),
        _standard_row("Count_Person", "country/NOR", "2019", 5.0),
    ]
    body = _body(
        entities={},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=3,
        series_count=3,
        default_scope_plural=True,
    )
    payload = _World(body, _frame(_COLUMNS_STANDARD, rows)).get().json()

    assert _series_brief(payload) == [
        ("country/KEN", [("2021", 52.0)]),
        ("country/GHA", [("2021", 30.0)]),
        ("country/NOR", [("2019", 5.0)]),
    ]
    assert (payload["total_obs"], payload["truncated"]) == (4, True)


def test_a_plural_default_scope_shows_one_latest_point_per_place():
    """Coverage holds one place, as when only one place reported under a latest window. The
    mint's default scope was plural, so the preview reads in bulk as live does."""
    rows = [
        _standard_row("Count_Person", "country/KEN", "2020", 50.0),
        _standard_row("Count_Person", "country/KEN", "2021", 52.0),
    ]
    body = _body(
        entities={},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=1,
        series_count=1,
        default_scope_plural=True,
    )
    payload = _World(body, _frame(_COLUMNS_STANDARD, rows)).get().json()

    assert _series_brief(payload) == [("country/KEN", [("2021", 52.0)])]
    assert (payload["total_obs"], payload["truncated"]) == (2, True)


def test_a_body_that_cannot_say_whether_its_scope_was_plural_refuses():
    body = _body(
        entities={},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=3,
        series_count=1,
        default_scope_plural=None,
    )
    world = _World(body, _frame(_COLUMNS_STANDARD, []))
    response = world.get()

    assert (response.status_code, response.json()["code"]) == (404, "observations_unavailable")
    assert world.store.gets == []


@pytest.mark.parametrize(
    ("entities", "places", "unit_request"),
    [
        ({"observationAbout": ["country/KEN", "country/GHA"]}, 2, None),
        ({}, 3, None),
        # A converted mint with no rows stores no per-series records, and none is missing.
        ({"observationAbout": ["country/KEN", "country/GHA"]}, 2, _EUR),
    ],
    ids=["per-series", "scope-bulk", "converted-per-series"],
)
def test_a_version_whose_frame_holds_no_rows_returns_the_bare_empty_result(
    entities, places, unit_request
):
    body = _body(
        entities=entities,
        roles=["observationAbout"],
        members=["Count_Person"],
        places=places,
        series_count=0,
        unit_request=unit_request,
        default_scope_plural=not entities,
    )
    response = _World(body, _frame(_COLUMNS_STANDARD, [])).get()

    assert response.status_code == 200
    assert response.json() == {"series": [], "total_obs": 0, "truncated": False}


def test_a_role_bulk_version_whose_frame_holds_no_rows_returns_the_bare_empty_result(small_caps):
    body = _body(
        entities={"provider": ["country/FRA", "country/DEU", "country/NOR"]},
        roles=["provider", "recipient"],
        members=[_HEALTH_SV, _EDU_SV],
        places=0,
        series_count=0,
    )
    response = _World(body, _frame(_COLUMNS_FLOW, [])).get()

    assert response.status_code == 200
    assert response.json() == {"series": [], "total_obs": 0, "truncated": False}


_FLOW_POINTS = (
    (_HEALTH_SV, "country/KEN", "2021", 3.0),
    (_HEALTH_SV, "country/GHA", "2021", 9.0),
    (_EDU_SV, "country/KEN", "2020", 1.0),
    (_EDU_SV, "country/KEN", "2021", 2.0),
)


def _flow_rows() -> list[tuple]:
    return [_flow_row(*point) for point in _FLOW_POINTS]


def _flow_body(*, series_count: int) -> dict[str, object]:
    return _body(
        entities={"provider": ["country/FRA"]},
        roles=["provider", "recipient"],
        members=[_HEALTH_SV, _EDU_SV],
        places=0,
        series_count=series_count,
    )


# The flow frame holds four rows. At a gate of four the door ranks every series and shows
# health's two 2021 points, the largest first. Below it the door takes one series from each
# StatVar in turn, both dated 2021 so education leads by dcid, and shows them largest first.
_ROLE_BULK_ORDERS = [
    pytest.param(4, [(_HEALTH_SV, "country/GHA"), (_HEALTH_SV, "country/KEN")], id="ranked"),
    pytest.param(3, [(_HEALTH_SV, "country/GHA"), (_EDU_SV, "country/KEN")], id="fixed"),
]


@pytest.mark.parametrize(("gate", "expected"), _ROLE_BULK_ORDERS)
def test_a_role_bearing_version_over_the_cap_shows_the_series_its_row_gate_selects(
    small_caps, search_settings, gate: int, expected: list[tuple[str, str]]
):
    search_settings(role_bulk_rank_max_rows=gate)
    payload = _World(_flow_body(series_count=3), _frame(_COLUMNS_FLOW, _flow_rows())).get().json()

    assert [
        (series["stat_var"]["ref"], series["entities"][1]["ref"]) for series in payload["series"]
    ] == expected
    assert (payload["total_obs"], payload["truncated"]) == (4, False)
    assert payload["order"] == ("ranked" if gate == 4 else "fixed")


def test_member_labels_compose_from_index_rows_and_graph_arcs():
    payload = _World(_flow_body(series_count=3), _frame(_COLUMNS_FLOW, _flow_rows())).get().json()

    labels = {
        series["stat_var"]["ref"]: series["stat_var"]["label"] for series in payload["series"]
    }
    # The health StatVar's constraint comes from its index row and its value's label from the
    # index's code row. The education StatVar's constraint comes from graph arcs and keeps the
    # graph's label.
    assert labels == {
        _HEALTH_SV: "Basic health",
        _EDU_SV: "Education, level unspecified (CRS Purpose)",
    }


def _wire_series(series: Sequence[Mapping]) -> list[dict[str, object]]:
    """Each series' StatVar, role entities, axes and points: what the StatVar's constraints
    and the label batch decide."""
    return [{key: s[key] for key in ("stat_var", "entities", "axes", "points")} for s in series]


# Under a 2019-2020 window the door's frame holds the three rows inside it. Health's Ghana
# series has its one point in 2021, so the fixed selection passes over it and takes health's
# Kenya series beside education's newer Ghana series.
_WINDOWED_FLOW_POINTS = (
    (_HEALTH_SV, "country/GHA", "2021", 9.0),
    (_HEALTH_SV, "country/KEN", "2019", 3.0),
    (_EDU_SV, "country/GHA", "2020", 2.0),
    (_EDU_SV, "country/KEN", "2020", 1.0),
)

# Under `latest` the read keeps one year, 2021, which three of its four series hold:
# health's two 2021 series and education's 2021 Kenya series, three rows of the five. A
# gate of three ranks them.
_LATEST_FLOW_POINTS = (
    (_HEALTH_SV, "country/GHA", "2021", 9.0),
    (_HEALTH_SV, "country/KEN", "2020", 1.0),
    (_HEALTH_SV, "country/KEN", "2021", 3.0),
    (_EDU_SV, "country/GHA", "2019", 2.0),
    (_EDU_SV, "country/KEN", "2021", 1.0),
)

_PARITY_CASES = [
    *(
        pytest.param(param.values[0], None, _FLOW_POINTS, *param.values[1:], id=param.id)
        for param in _ROLE_BULK_ORDERS
    ),
    pytest.param(
        2,
        TimeWindow(start_year=2019, end_year=2020),
        _WINDOWED_FLOW_POINTS,
        [(_EDU_SV, "country/GHA"), (_HEALTH_SV, "country/KEN")],
        id="fixed-range",
    ),
    pytest.param(
        3,
        "latest",
        _LATEST_FLOW_POINTS,
        [(_HEALTH_SV, "country/GHA"), (_HEALTH_SV, "country/KEN")],
        id="ranked-latest",
    ),
]


def _kept_rows(
    flow_points: Sequence[tuple[str, str, str, float]], window: TimeWindow | str | None
) -> list[tuple]:
    """The frame rows a mint under `window` keeps: the rows inside a range, the newest year
    of the read under `latest`, which every fixture here also elects."""
    if isinstance(window, TimeWindow):
        kept = [p for p in flow_points if window.start_year <= int(p[2]) <= window.end_year]
    elif window == "latest":
        latest = max(year for _sv, _recipient, year, _value in flow_points)
        kept = [p for p in flow_points if p[2] == latest]
    else:
        kept = list(flow_points)
    return [_flow_row(*point) for point in kept]


@pytest.mark.parametrize(("gate", "window", "flow_points", "expected"), _PARITY_CASES)
def test_the_door_and_the_live_role_bulk_preview_agree_on_each_series_axes(
    small_caps,
    search_settings,
    monkeypatch,
    gate: int,
    window: TimeWindow | str | None,
    flow_points: Sequence[tuple[str, str, str, float]],
    expected: list[tuple[str, str]],
):
    """The live role-bulk read and the door over the rows its mint keeps select and give
    the same series and state the same order, ranked or fixed, on every window. The live
    path takes constraints from member facts (the health index row, the education graph
    arcs); the door from its code index, else graph arcs. Both label through one code
    index, as both read the fixture index in production."""
    search_settings(role_bulk_rank_max_rows=gate)
    monkeypatch.setattr(tests.fixtures, "get_index", _index)
    monkeypatch.setattr(search.engine.region.observations.bulk_role_series, "get_index", _index)
    points: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for sv, recipient, year, value in flow_points:
        points.setdefault((sv, recipient), []).append((year, value))
    coverage = patch_coverage(
        monkeypatch,
        [
            (sv, "F1", "country/FRA", recipient, [int(year) for year, _ in series])
            for (sv, recipient), series in points.items()
        ],
        role_names={
            sv: RoleNames(donor="provider", recipient="recipient") for sv in (_HEALTH_SV, _EDU_SV)
        },
    )
    sdmx_points: dict[str, dict[tuple[tuple[str, str], ...], list[Facet]]] = {}
    for (sv, recipient), series in points.items():
        role_tuple = (("provider", "country/FRA"), ("recipient", recipient))
        sdmx_points.setdefault(sv, {})[role_tuple] = [
            Facet(
                earliest_date=series[0][0],
                latest_date=series[-1][0],
                obs_count=len(series),
                dates=[year for year, _ in series],
                values=[value for _, value in series],
                facet_id="F1",
            )
        ]
    live, warn = build_observations_planned(
        [_HEALTH_SV, _EDU_SV],
        {"provider": ["country/FRA"], "recipient": ["country/GHA", "country/KEN"]},
        window=window,
        graph=FakeGraph(nodes={dcid: {"label": label} for dcid, label in _LABELS.items()}),
        materialise_graph=None,
        materialise_sdmx=None,
        sdmx=FakeSdmxClient(observations=sdmx_points),
        coverage=FakeCoverageService(coverage).snapshot(),
        member_facts={
            _HEALTH_SV: IndexMemberFacts(row=_index().statvars[0]),
            _EDU_SV: ArcsMemberFacts(
                arcs={
                    "constraintProperties": {"nodes": [{"dcid": "crsPurpose"}]},
                    "crsPurpose": {"nodes": [{"dcid": "CRSPurposeCode111"}]},
                }
            ),
        },
    )
    door = (
        _World(_flow_body(series_count=3), _frame(_COLUMNS_FLOW, _kept_rows(flow_points, window)))
        .get()
        .json()
    )

    assert _wire_series(observations_body(live)["series"]) == _wire_series(door["series"])
    assert [(s["stat_var"]["ref"], s["entities"][1]["ref"]) for s in door["series"]] == expected
    assert warn is not None and warn.params is not None
    assert live.order == door["order"] == warn.params["order"]
    axes = {
        _HEALTH_SV: {"property": "crsPurpose", "ref": "CRSPurposeCode121", "label": "Basic health"},
        _EDU_SV: {
            "property": "crsPurpose",
            "ref": "CRSPurposeCode111",
            "label": "Education, level unspecified (CRS Purpose)",
        },
    }
    assert [s["axes"] for s in door["series"]] == [[axes[sv]] for sv, _recipient in expected]


@pytest.mark.parametrize(
    "encode", [encode_series_conversions, pack_series_conversions], ids=["entries", "packed"]
)
def test_a_converted_per_series_version_carries_each_series_conversion(encode):
    conversions = {_KEN_KEY: _conversion(1), _GHA_KEY: _conversion(0)}
    payload = (
        _World(
            _converted_body(conversions, encode=encode), _frame(_COLUMNS_STANDARD, _CONVERTED_ROWS)
        )
        .get()
        .json()
    )

    by_place = {series["entities"][0]["ref"]: series for series in payload["series"]}
    kenya = by_place["country/KEN"]
    assert kenya["facet"]["unit"] == {"ref": "CurrencyEUR", "label": "Euro"}
    assert kenya["conversion"]["recipe_id"] == "usd-to-eur"
    assert kenya["conversion"]["exchange_rate_table_version"] == "v7"
    assert kenya["conversion"]["table_provenance"]["ref"] == _PROV
    assert (
        kenya["conversion"]["fallback_count"],
        by_place["country/GHA"]["conversion"]["fallback_count"],
    ) == (1, 0)
    assert kenya["conversion"]["fallback_examples"] == [
        {"entity": "country/KEN", "fallback_entity": "Earth"}
    ]


def _too_large() -> tuple[dict[str, object], str]:
    body = _body(
        entities={"observationAbout": ["country/KEN", "country/GHA", "country/NOR"]},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=3,
        series_count=3,
    )
    return body, "observations_preview_too_large"


def _windowed_scope() -> tuple[dict[str, object], str]:
    body = _body(
        entities={},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=3,
        series_count=3,
        window="range",
        default_scope_plural=True,
    )
    return body, "observations_windowed_scope_unsupported"


def _converted_scope() -> tuple[dict[str, object], str]:
    body = _body(
        entities={},
        roles=["observationAbout"],
        members=["Count_Person"],
        places=3,
        series_count=3,
        unit_request=_EUR,
        conversions={_KEN_KEY: _conversion(0)},
        default_scope_plural=True,
    )
    return body, "observations_converted_scope_unsupported"


@pytest.mark.parametrize(
    "frame", [_frame(_COLUMNS_STANDARD, []), None], ids=["frame1", "no-frame1"]
)
@pytest.mark.parametrize("arrange", [_too_large, _windowed_scope, _converted_scope])
def test_an_omitted_preview_reads_no_frame_bytes(small_caps, arrange, frame):
    """A version too large for a frame1 answers live's omission too."""
    body, reason = arrange()
    world = _World(body, frame)
    response = world.get()

    assert response.status_code == 200
    payload = response.json()
    assert (payload["series"], payload["omitted"]["reason"]) == ([], reason)
    assert world.store.gets == []


def test_the_too_large_omission_counts_the_stored_series(small_caps):
    body, _reason = _too_large()

    omitted = _World(body, _frame(_COLUMNS_STANDARD, [])).get().json()["omitted"]

    assert (omitted["pairs"], omitted["cap"]) == (3, 2)


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------


def test_an_observations_read_frees_its_frame_before_its_permit_is_released():
    """The read loads and decodes the stored frame under one permit. When it gives the permit
    back, nothing references the frame's bytes."""
    permits = ledger_of(1, _FrameTrackingLedger)

    class _TrackingStore(FakeArtifactStore):
        def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
            data = super().get(artifact_digest=artifact_digest, tier=tier)
            # A `bytearray` stands in for the bytes, so the test can hold a weak reference.
            return cast(bytes, permits.track(data))

    resp = _standard_world(store=_TrackingStore(), permits=permits).get()

    assert resp.status_code == 200, resp.text
    assert len(permits.read) == 1
    assert permits.freed_at_release == [True]


def test_an_observations_read_holds_its_permit_until_its_decoded_series_are_freed(
    monkeypatch: pytest.MonkeyPatch,
):
    """The series the read decodes from the frame stay under the permit while the answer is
    assembled from them, and nothing references them when the permit is given back."""
    permits = ledger_of(1, _FrameTrackingLedger)

    class _Tracked(observations_door.SeriesRead):
        def __init__(self, **fields: object) -> None:
            super().__init__(**fields)  # ty: ignore[invalid-argument-type]
            permits.watch(self)

    monkeypatch.setattr(observations_door, "SeriesRead", _Tracked)
    resp = _standard_world(permits=permits).get()

    assert resp.status_code == 200, resp.text
    assert permits.read
    assert permits.freed_at_release == [True]


def test_a_version_pinned_then_read_31_days_later_returns_its_observations():
    store = FakeArtifactStore()
    reader = StoreBackedSnapshotReader(store=store)
    world = _standard_world(reader=reader, store=store)
    csv = reader.locations[(_SPEC, _CV)][0]
    pin_artifact(
        id=_SPEC,
        content_version=_CV,
        artifact_digest=csv.artifact_digest,
        principal="first-party-key",
        spec_reader=FakeSpecReader(spec_ids=[_SPEC]),
        snapshot_reader=reader,
        artifact_store=store,
        reference_writer=FakeArtifactReferenceWriter(),
        allowances=offline_allowances(),
        now=lambda: _NOW,
    )
    world.now = _NOW + timedelta(days=31)

    response = world.get()

    assert response.status_code == 200
    assert len(response.json()["series"]) == 2
    assert store.gets[-1][1] is Tier.pinned
