"""Legacy HTTP classification of mint refusals."""

import httpx

import tests.apis.search.runtime.test_place_set_invariants as shared
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._reference_doubles import FakeArtifactReferenceWriter
from tests.apis.datasets._snapshot_doubles import FakeSnapshotReader
from tests.apis.datasets.support.fixtures import FakeDatasetStore
from tests.apis.search.runtime.test_place_set_invariants import (
    _SUBJECT,
)
from tests.apis.search.support._place_set_world import AFRICA, KEN, UN_SERIES, WDI, Doors

pytestmark = shared.pytestmark
doors = shared.doors


def test_a_place_the_un_front_door_refused_is_not_an_empty_result(doors: Doors) -> None:
    """A UN series with no observation at the place it binds refuses `upstream_error`,
    retryable, when the UN front door refused that place, since the empty read says
    nothing about it."""
    identity = doors.identity(UN_SERIES, {_SUBJECT: [KEN]})
    doors.mint_graph.un_refused = frozenset({KEN})

    refused = mint(doors, identity)

    assert refused.status_code == 502, refused.text
    assert (refused.json()["code"], refused.json()["retryable"]) == ("upstream_error", True)


def test_data_the_registry_withholds_is_not_an_empty_result(doors: Doors) -> None:
    """A definition with no admitted observation at its place refuses
    `excluded_by_registry` when a provenance the origin registry withholds holds data
    there."""
    identity = doors.identity(WDI, {_SUBJECT: [AFRICA]})
    doors.mint_graph.withheld = ("dc/base/PlaceSetWithheld",)

    refused = mint(doors, identity)

    assert refused.status_code == 422, refused.text
    assert refused.json()["code"] == "excluded_by_registry"


def mint(doors, identity: BaseIdentity) -> httpx.Response:
    """The Datasets mint's response to `identity` posted as a definition."""
    store = FakeDatasetStore()
    client = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        graph=doors.mint_graph,
        sdmx=doors._materialise_sdmx,
        artifact_store=FakeArtifactStore(),
        snapshot_reader=FakeSnapshotReader(),
        reference_writer=FakeArtifactReferenceWriter(),
        coverage=doors._coverage,
    )
    projection = identity.model_dump(mode="json", exclude_none=True)
    spec_id = mint_identity(projection)[0]
    definition = {"schema_version": 1, "spec_id": spec_id, "identity": projection}
    doors._recorder.door = "mint"
    try:
        return client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {"kind": "spec_id", "spec_id": spec_id, "definition": definition},
                "options": {"bundle": False},
            },
        )
    finally:
        doors._recorder.door = "setup"
