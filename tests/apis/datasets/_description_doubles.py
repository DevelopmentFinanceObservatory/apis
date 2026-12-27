"""Description records and publish requests for Dataset tests.

One SQLite-backed store holds version rows, artifact links, and description records.
The retained publisher writes through the same stores the readers and backfill use.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
from fastapi.testclient import TestClient

from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.doors.computed.publish import build_publish_door
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.datasets.versions.storage.description_store import LiveDescriptionStore
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.web.doors import combine_classifiers
from tests.apis.datasets import _definition_feed as definition_fixture
from tests.apis.datasets import _groupby_doubles as family_fixture_fixtures
from tests.apis.datasets._deps_doubles import fake_deps_cell
from tests.apis.datasets._frame_doubles import link_frame1_only
from tests.apis.datasets._rendering_store_doubles import _RenderableArtifactStore
from tests.apis.datasets._snapshot_doubles import make_client_for_door
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

if TYPE_CHECKING:
    from dfo_data_tools.description.records.facts import DescriptionRecord

PRINCIPAL = "publisher-principal"
AUTH_HEADERS = {"x-dfo-principal": PRINCIPAL}

FAMILY_MEMBERS = (family_fixture_fixtures._MEMBER_A, family_fixture_fixtures._MEMBER_B)
FAMILY_AXIS = "testAxis"
GROUPBY_OPTIONS = {"bundle": False, "groupby": {"by": ["recipient"], "op": "sum"}}
GROUPBY_QUERY = "bundle=false&groupby.by=recipient&groupby.op=sum"

# Two retrieved versions and the frame computed from them, in the forms the step schema accepts.
NUMERATOR = ("spec_" + "a1" * 16, "cv_" + "b2" * 16)
DENOMINATOR = ("spec_" + "c3" * 16, "cv_" + "d4" * 16)
OPS_ID = "ops_" + "e5" * 16
OCV = "ocv_" + "f6" * 16


def read_record(
    store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> DescriptionRecord | None:
    return LiveDescriptionStore(store=store).read_description(
        id=subject_id, content_version=content_version
    )


def forget_record(
    store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str
) -> None:
    """Delete a version's record, leaving the version as one made before records existed."""
    with store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.description_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )


def store_as_frame1_era(
    store: FakeVersionRecordDatasetStore,
    artifact_store: ArtifactStore,
    *,
    subject_id: str,
    content_version: str,
) -> None:
    """Leave the version as one recorded before frame hashes and canonical frames: no
    `frame_sha256` on its row, and its frame stored as a partial frame1 document
    (`link_frame1_only`), whose digest is not the frame's hash."""
    link_frame1_only(
        store, artifact_store, subject_id=subject_id, content_version=content_version, partial=True
    )
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.version_record SET frame_sha256 = NULL "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )


def revoke(store: FakeVersionRecordDatasetStore, *, subject_id: str, content_version: str) -> None:
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_revocation "
            "(subject_id, content_version, reason, trace_id, revoked_at) "
            "VALUES (%s, %s, %s, %s, %s)",
            (subject_id, content_version, "test", None, datetime.now(UTC)),
        )


def version_rows(store: FakeVersionRecordDatasetStore, subject_id: str) -> set[str]:
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT content_version FROM datasets.version_record WHERE subject_id = %s",
            (subject_id,),
        )
    return {str(row["content_version"]) for row in rows}


def quotient_steps(*, kept_entities: int = 38, numerator_label: str = "Gross ODA disbursements"):
    """The design's quotient chain over `NUMERATOR` and `DENOMINATOR`, in canonical form."""
    return [
        {
            "id": "s1",
            "op": "retrieve",
            "input": {
                "id": NUMERATOR[0],
                "content_version": NUMERATOR[1],
                "label": numerator_label,
            },
            "options": {},
        },
        {
            "id": "s2",
            "op": "retrieve",
            "input": {
                "id": DENOMINATOR[0],
                "content_version": DENOMINATOR[1],
                "label": "Gross national income",
            },
            "options": {},
        },
        {
            "id": "s3",
            "op": "quotient",
            "inputs": {"denominator": "s2", "numerator": "s1"},
            "policy": "quotient_of_intersect_periods",
            "params": {"numerator_by": ["recipient"]},
            "kept": {"entities": kept_entities, "entities_with_fewer_periods": 6, "periods": 15},
            "left_out": [
                {"reason": "unmatched_key", "count": 9, "of": "entities"},
                {"reason": "period_unmatched", "count": 5, "of": "entities"},
                {"reason": "zero_denominator", "count": 2, "of": "entities"},
            ],
            "unit": {"numerator": {"ref": "USDollar"}, "denominator": {"ref": "USDollar"}},
        },
    ]


def publish_body(*, steps: list[dict[str, object]] | None = None, value: float = 1.0) -> dict:
    """A publish of the frame computed from `NUMERATOR` and `DENOMINATOR`; `steps` is left out
    when `None`."""
    body: dict[str, object] = {
        "schema_version": 1,
        "spec_id": OPS_ID,
        "content_version": OCV,
        "role_keys": ["recipient"],
        "rows": [
            {
                "stat_var": "dcid:Exemplar",
                "time_period": "2020",
                "value": value,
                "recipient": "country/KEN",
            }
        ],
        "input_content_versions": [NUMERATOR[1], DENOMINATOR[1]],
    }
    if steps is not None:
        body["steps"] = steps
    return body


def publish_client(
    store: FakeVersionRecordDatasetStore,
    *,
    artifact_store: ArtifactStore | None = None,
    graph_reader: GraphReader | None = None,
) -> TestClient:
    """Mount only the computed publisher over the version and inventory stores."""
    settings = DatasetsBuildSettings.from_env()
    deps = fake_deps_cell(
        settings=settings,
        graph=graph_reader if graph_reader is not None else definition_fixture._graph(),
        artifact_store=(
            artifact_store
            if artifact_store is not None
            else _RenderableArtifactStore(inventory=LiveArtifactInventory(store=store))
        ),
        description_store=LiveDescriptionStore(store=store),
        recipe_store=LiveRecipeStore(store=store),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        version_writer=LiveVersionRecordWriter(store=store),
    )
    door = build_publish_door(
        deps=deps, settings=settings, allowed_principals=frozenset({PRINCIPAL})
    )
    classify = combine_classifiers(door.classify, classify_store_exception)
    return make_client_for_door(replace(door, classify=classify))


def publish(client: httpx.Client | TestClient, body: Mapping[str, object]) -> httpx.Response:
    return client.post("/api/datasets/frames/publish", json=dict(body), headers=AUTH_HEADERS)


def served_steps(record: DescriptionRecord) -> list[dict[str, object]] | None:
    """A record's step records as JSON, or `None` while it holds none."""
    if record.steps is None:
        return None
    return [step.model_dump(mode="json") for step in record.steps]
