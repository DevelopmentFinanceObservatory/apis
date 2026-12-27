"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from typing import cast

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from httpx import Response

from dfo_apis.datasets.admission.allowance import (
    LiveAllowanceLedger,
)
from dfo_apis.datasets.admission.principals import Principal
from dfo_apis.datasets.doors.stored import pin
from dfo_apis.datasets.doors.stored.files import build_files_door
from dfo_apis.datasets.doors.stored.observations import build_observations_door
from dfo_apis.datasets.doors.stored.pin import build_pin_door
from dfo_apis.datasets.doors.stored.snapshot import build_snapshot_door
from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds import frame_record, keeping
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.stored_v2 import V2Files
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.store.card_pins import pin_card_frames
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions as v2
from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError
from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_apis.stores.dataset_records.snapshot import (
    StoredArtifactLocation,
    VersionState,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_data_tools.assembler.catalogue import load_release
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry, FakeRevisionStore
from dfo_data_tools.materialise.output.formats import CANONICAL_FRAME_MEDIA_TYPE
from dfo_data_tools.platform.web.app import create_app
from dfo_data_tools.platform.wire.caller import address_key
from tests.apis.datasets._deps_doubles import fake_deps_cell
from tests.apis.datasets._snapshot_doubles import (
    FakeSnapshotReader,
    FakeSpecReader,
    make_client_for_door,
)
from tests.apis.datasets._statvar_feed import _STAT_VAR_REF
from tests.apis.datasets.serving.builds import test_keeping_live as shared
from tests.apis.datasets.serving.builds._support import (
    DirectoryCopies,
    DirectoryObjects,
    NoV1Artifacts,
    build_deps,
    grant_for,
    graph,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_keeping_live import (
    _DATASET,
    _FILES,
    _HOLDER,
    _PIN_SECRET,
    _VERSION,
    _built,
    _digest,
    _FailingStore,
    _frame_store,
    _keeping,
    _ledger,
    _pinned_bytes,
    _publish,
    _read,
    _read_version,
    _ref,
    _spent,
    _stored,
)
from tests.apis.presentation.frames.test_frame_store import FakeReferenceWriter
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import facts_of
from tests.spec_kit_bundle import require_catalogue_dir

copies = shared.copies
store = shared.store
working = shared.working

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]


class _V1Snapshot:
    """The v1 record of the same build: its version record holding the manifest facts the
    build stored, and its canonical Parquet linked under it by digest."""

    def __init__(self, version: v2.Version, data: bytes) -> None:
        self.version = _stored(version)
        self.data = data
        self.digest = "sha256:" + hashlib.sha256(data).hexdigest()

    def read_version_state(self, subject_id, content_version, *, revoked_under=()):
        location = StoredArtifactLocation(
            artifact_digest=self.digest,
            rendering_key="frame",
            rendering=dict(CANONICAL_FRAME_RENDERING),
            media_type=CANONICAL_FRAME_MEDIA_TYPE,
            size_bytes=len(self.data),
            created_at=datetime.now(UTC),
            stored_at=datetime.now(UTC),
            # Pinned already, so a v1 pin of it copies nothing.
            tier=Tier.pinned.value,
            bucket="pinned",
            object_name=self.digest,
        )
        return VersionState(version=self.version, revocation=None, locations=[location])

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        assert artifact_digest == self.digest
        return self.data


def _cells(rows: list[dict]) -> list[tuple[str, str, str, float]]:
    return sorted(
        (row["stat_var"], row["recipient"], row["time_period"], float(row["value"])) for row in rows
    )


def _presentation(frames: LiveFrameStore, revisions: FakeRevisionStore | None = None) -> TestClient:
    surface = presentation_surface(
        frame_store=frames,
        revision_store=revisions if revisions is not None else FakeRevisionStore(),
        release_registry=FakeReleaseRegistry(
            release=load_release(catalogue_dir=require_catalogue_dir())
        ),
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


def _create_card(client: TestClient, frame_ref: FrameRef, component: str = "cmp") -> Response:
    return client.post(
        "/api/presentation/components",
        json={
            "intent": {
                "type": "stat_card",
                "frame_ref": {
                    "spec_id": frame_ref.spec_id,
                    "content_version": frame_ref.content_version,
                },
                "select": {"stat_var": _STAT_VAR_REF, "recipient": "country/KEN"},
            }
        },
    )


def _without_generated_at(payload: dict) -> dict:
    provenance = {k: v for k, v in payload["provenance"].items() if k != "generated_at"}
    return {"provenance": provenance, "component": payload["component"]}


def test_a_card_on_a_v2_version_loads_through_the_v1_door_as_v1_loads_it(
    store, working, copies, monkeypatch
):
    version = _built(store, working)
    frame_ref = _ref(version)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    v1_frames = LiveFrameStore(
        snapshots=v1,  # ty: ignore[invalid-argument-type]
        artifacts=v1,  # ty: ignore[invalid-argument-type]
        graph=None,
        reference_writer=FakeReferenceWriter(),
        allowances=None,
    )
    frames = _frame_store(store, copies)

    # The setting gates new holds alone: once a v2 version exists a load reads it, on or off.
    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)
    loaded = frames.load(frame_ref=frame_ref)
    expected = v1_frames.load(frame_ref=frame_ref)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")

    columns = cast("list[str]", loaded.frame["columns"])
    loaded_rows = [dict(zip(columns, row, strict=True)) for row in loaded.frame["rows"]]
    assert _cells(loaded_rows) == _cells(pq.read_table(io.BytesIO(parquet)).to_pylist())
    assert loaded.frame == expected.frame
    assert loaded.manifest == expected.manifest
    assert loaded.manifest["citation"] == stored_manifest(_stored(version)).citation.model_dump(
        mode="json"
    )

    revisions = FakeRevisionStore()
    created = _create_card(_presentation(frames, revisions), frame_ref)
    created_v1 = _create_card(_presentation(v1_frames), frame_ref)
    assert created.status_code == created_v1.status_code == 201, created.text
    card = created.json()["resolved_payload"]
    assert _without_generated_at(card) == _without_generated_at(
        created_v1.json()["resolved_payload"]
    )
    assert [source["ref"] for source in card["provenance"]["sources"]] == ["OECD_DAC2A"]

    # A share including the card pins its frame, which keeps the version for the card, so it
    # loads once the working object has gone.
    component_id = created.json()["component_id"]
    assert pin_card_frames(
        component_id=component_id, revision=1, revision_store=revisions, frame_store=frames
    )
    kept, holds = _read_version(store, version.version_id)
    assert kept.kept_at is not None
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("component", component_id)]
    (working.root / version.files["parquet"].object_name).unlink()
    reloaded = _frame_store(store, copies).load(frame_ref=frame_ref)
    assert reloaded.frame == loaded.frame

    # With the setting switched off the kept version still loads, and its hold still ends.
    monkeypatch.delenv("DFO_V2_KEEPING")
    switched_off = _frame_store(store, copies)
    assert switched_off.load(frame_ref=frame_ref).frame == loaded.frame
    switched_off.release_pin(frame_ref=frame_ref, component_id=component_id)
    released, holds = _read_version(store, version.version_id)
    assert holds == []
    assert released.released_at is not None and released.expires_at is not None


def _pin_client(
    store: LiveDatasetStore,
    copies: DirectoryCopies,
    ledger: LiveAllowanceLedger | None = None,
    *,
    spec_reader: FakeSpecReader | None = None,
) -> TestClient:
    """The pin door over the version's keeping deps and a limit ledger over `store`. Its v1
    snapshot reader holds no version, and its artefact store and reference writer fail any
    call, so a pin that reached the v1 copy fails. Its registry knows `_DATASET` alone unless
    `spec_reader` says otherwise."""
    no_v1 = NoV1Artifacts()
    door = build_pin_door(
        deps=fake_deps_cell(
            spec_reader=spec_reader or FakeSpecReader(spec_ids=[_DATASET]),
            snapshot_reader=FakeSnapshotReader(),
            artifact_store=no_v1,
            reference_writer=no_v1,
            allowances=ledger if ledger is not None else _ledger(store),
            keeping=_keeping(store, copies),
        ),
        settings=DatasetsBuildSettings.from_env(),
        allowed_principals=frozenset({_PIN_SECRET}),
    )
    return make_client_for_door(door)


_HMAC_KEY = "test-caller-key"


_CLIENT_ADDRESS = "203.0.113.7"


def _post_pin(
    client: TestClient, digest: str, *, granted: bool = True, id: str = _DATASET
) -> Response:
    """A pin of `_VERSION` under `id` by the pin principal, or by an open caller at
    `_CLIENT_ADDRESS` as the load balancer forwards it."""
    return client.post(
        f"/api/datasets/{id}/{_VERSION}/pin",
        json={"schema_version": 1, "artifact_digest": digest},
        headers=(
            {"x-dfo-principal": _PIN_SECRET}
            if granted
            else {"x-forwarded-for": f"198.51.100.1, {_CLIENT_ADDRESS}"}
        ),
    )


@pytest.mark.parametrize(("granted", "format_"), [(True, "parquet"), (False, "csv")])
def test_a_pin_door_pin_of_a_v2_version_keeps_it_for_its_caller_and_spends_once(
    store, working, copies, monkeypatch, granted, format_
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    client = _pin_client(store, copies)

    first = _post_pin(client, _digest(published, format_), granted=granted)
    again = _post_pin(client, _digest(published, format_), granted=granted)

    version, holds = _read(store)
    assert first.status_code == again.status_code == 200, first.text
    holder_id = (
        Principal(presented=_PIN_SECRET, grants=frozenset()).label
        if granted
        else address_key(_CLIENT_ADDRESS, hmac_key=_HMAC_KEY)
    )
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", holder_id)]
    assert first.json() == {
        "schema_version": 1,
        "pinned": {
            "id": _DATASET,
            "content_version": _VERSION,
            "artifact_digest": _digest(published, format_),
            "pinned_at": holds[0].created_at.isoformat(),
        },
    }
    # The repeat finds the keep: the same hold, no copy and no spend.
    assert again.json() == first.json()
    assert len(copies.copied) == 2
    assert version.kept_at is not None
    assert _pinned_bytes(copies, version) == _FILES
    # The keep that copied spends what a new v1 pinned copy spends for its caller.
    expected = {("all", "pin_budget"): 1}
    if not granted:
        expected |= {("all", "open_pin_budget"): 1, (holder_id, "pin"): 1}
    assert _spent(store) == expected


_POSTED = "spec_" + "e" * 32


class _Registry(FakeSpecReader):
    """A registry that binds `_DATASET` as the served id of `_POSTED`, and quarantines the ids
    in `quarantined`."""

    def __init__(self, *, quarantined: frozenset[str] = frozenset()) -> None:
        super().__init__(spec_ids=[_DATASET, _POSTED])
        self._quarantined = quarantined

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        if spec_id in self._quarantined:
            raise IdentityQuarantined(subject_id=spec_id, id_kind="spec")
        return (_DATASET,) if spec_id == _POSTED else super().read_served_spec_ids(spec_id)


@pytest.mark.parametrize(
    ("registry", "status", "code"),
    [
        (FakeSpecReader(), 404, "spec_not_found"),
        (_Registry(quarantined=frozenset({_DATASET})), 500, "identity_quarantined"),
    ],
    ids=["unregistered", "quarantined"],
)
def test_a_pin_door_pin_of_a_v2_version_answers_the_registry_s_refusal_first(
    store, working, copies, monkeypatch, registry, status, code
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies, spec_reader=registry)

    response = _post_pin(client, _digest(published, "parquet"))

    assert response.json()["code"] == code, response.text
    assert response.status_code == status
    assert (_read(store)[1], copies.copied) == ([], [])


def test_a_pin_door_pin_under_a_posted_id_keeps_the_v2_version_of_its_served_id(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies, spec_reader=_Registry())

    response = _post_pin(client, _digest(published, "parquet"), id=_POSTED)

    assert response.status_code == 200, response.text
    assert [h.holder_kind for h in _read(store)[1]] == ["pin"]


def _rewrite_csv(store: LiveDatasetStore, working: DirectoryObjects, *, csv: bytes) -> None:
    """Rewrite `_VERSION`'s files as a same-id rebuild under a new attempt prefix does: the
    same Parquet bytes, and `csv` as its CSV."""
    files = {}
    for format_, data in {"parquet": _FILES["parquet"], "csv": csv}.items():
        name = f"{_VERSION}/job_1.2/{format_}"
        with working.create(name, grant=grant_for(working, name), content_type="") as sink:
            sink.write(data)
        files[format_] = {
            "object": name,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET files = %s::jsonb WHERE id = %s",
            (json.dumps(files), _VERSION),
        )


@pytest.mark.parametrize(
    ("named", "status"), [("csv", 404), ("parquet", 200)], ids=["changed", "unchanged"]
)
def test_a_pin_door_keep_checks_the_digest_against_a_rebuild_between_lookup_and_hold(
    store, working, copies, monkeypatch, named, status
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    client = _pin_client(store, copies)
    real_keep = keeping.keep
    rebuilt = b"recipient,value,label\ncountry/KEN,1,Kenya\n"

    calls = []

    def rebuilding_keep(*args, **kwargs):
        if not calls:
            _rewrite_csv(store, working, csv=rebuilt)
        calls.append(kwargs["version_id"])
        return real_keep(*args, **kwargs)

    monkeypatch.setattr(keeping, "keep", rebuilding_keep)

    response = _post_pin(client, _digest(published, named))

    assert response.status_code == status, response.text
    version, holds = _read(store)
    if status == 404:
        assert response.json()["code"] == "artifact_not_found"
        assert (holds, copies.copied) == ([], [])
    else:
        # The hold and the copies are of the rebuilt files.
        assert [h.holder_kind for h in holds] == ["pin"]
        assert _pinned_bytes(copies, version) == {"parquet": _FILES["parquet"], "csv": rebuilt}


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (DatasetStoreConnectionError("connection lost"), SpecRegistryStoreError),
        (PoolTimeoutError("no connection free"), SpecRegistryUnavailable),
    ],
)
def test_a_pin_door_keep_whose_reread_after_a_rebuild_fails_raises_the_first_read_s_error(
    store, working, copies, monkeypatch, error, raised
):
    """The read of a rewritten row raises what the pin door's first keyed read raises for the
    same store failure, which every door answers as retryable 503."""
    _publish(store, working)
    frame = frame_record.read_v2_frame(store, version_id=_VERSION, dataset_ids=(_DATASET,))
    assert frame is not None

    def rebuilt_keep(*args, **kwargs):
        raise keeping.VersionRebuilt(kwargs["version_id"])

    def failing_read(*args, **kwargs):
        raise error

    monkeypatch.setattr(keeping, "keep", rebuilt_keep)
    monkeypatch.setattr(frame_record, "read_v2_frame", failing_read)

    with pytest.raises(raised):
        pin.keep_v2_version(
            _keeping(store, copies),
            frame,
            dataset_ids=(_DATASET,),
            artifact_digest=_digest(frame.version, "parquet"),
            principal=_PIN_SECRET,
            allowances=_ledger(store),
            caller=None,
            now=lambda: datetime.now(UTC),
        )


@pytest.mark.parametrize("granted", [True, False])
def test_a_pin_door_keep_past_a_spent_budget_refuses_with_no_hold_and_no_copy(
    store, working, copies, monkeypatch, granted
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", _HMAC_KEY)
    ledger = _ledger(store, pin_budget=10 if not granted else 0, pin=0 if not granted else 10)

    response = _post_pin(
        _pin_client(store, copies, ledger), _digest(published, "parquet"), granted=granted
    )

    expected = (503, "service_unavailable") if granted else (429, "allowance_exhausted")
    assert (response.status_code, response.json()["code"]) == expected
    assert "Retry-After" in response.headers
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied, _spent(store)) == (None, [], [], {})


def test_a_new_holder_of_a_kept_version_spends_nothing_and_a_refused_keep_gives_units_back(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    keeping.keep(store, copies, version_id=_VERSION, holder=_HOLDER)

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    assert response.status_code == 200, response.text
    assert _spent(store) == {}

    # A keep that refuses before its copy gives its units back.
    gone = _VERSION
    with store.transaction() as tx:
        tx.execute("UPDATE datasets.v2_version SET kept_at = NULL WHERE id = %s", (gone,))
        v2.insert_withdrawal(
            tx, version_id=gone, withdrawn_by="operator", reason="bad", replaced_by=None
        )
    spent: list[str] = []

    def spend(tx: Transaction) -> None:
        spent.append("unit")

    with pytest.raises(keeping.VersionWithdrawn):
        keeping.keep(
            store, copies, version_id=gone, holder=Holder(kind="pin", id="someone"), spend=spend
        )
    assert spent == []


def test_a_pin_door_pin_of_an_expired_v2_version_refuses_artifact_expired(
    store, working, copies, monkeypatch
):
    published = _publish(store, working, expires_at=datetime.now(UTC) - timedelta(minutes=1))
    monkeypatch.setenv("DFO_V2_KEEPING", "true")

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    assert (response.status_code, response.json()["code"]) == (410, "artifact_expired")
    assert _read(store)[1] == []


@pytest.mark.parametrize("refusal", ["digest", "withdrawn"])
def test_a_pin_door_pin_of_a_v2_version_refuses_a_digest_it_has_no_file_for_or_a_withdrawal(
    store, working, copies, monkeypatch, refusal
):
    published = _publish(store, working)
    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    digest = _digest(published, "parquet")
    if refusal == "digest":
        digest = "sha256:" + "0" * 64
    else:
        with store.transaction() as tx:
            v2.insert_withdrawal(
                tx, version_id=_VERSION, withdrawn_by="operator", reason="bad", replaced_by=None
            )

    response = _post_pin(_pin_client(store, copies), digest)

    expected = (404, "artifact_not_found") if refusal == "digest" else (410, "snapshot_revoked")
    assert (response.status_code, response.json()["code"]) == expected
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied) == (None, [], [])


def test_a_pin_door_pin_of_a_v2_version_takes_the_v1_path_while_the_setting_is_off(
    store, working, copies, monkeypatch
):
    published = _publish(store, working)
    monkeypatch.delenv("DFO_V2_KEEPING", raising=False)

    response = _post_pin(_pin_client(store, copies), _digest(published, "parquet"))

    # The v1 records hold no such version, as for any pin of a v2 version today.
    assert (response.status_code, response.json()["code"]) == (404, "snapshot_not_found")
    version, holds = _read(store)
    assert (version.kept_at, holds, copies.copied) == (None, [], [])


class _Signer:
    """An artefact store whose signed URL names the bucket and object it signs."""

    def signed_location_url(
        self, digest, *, tier, bucket, object_name, ttl, response_type, response_disposition
    ) -> str:
        return f"https://storage.test/{bucket}/{object_name}?type={response_type}"


class _NoV2Store:
    """A dataset store every transaction of which fails the test."""

    def transaction(self, *, deadline: float | None = None):
        raise AssertionError("the door read datasets.v2_version for a v1 version")


def _v1_snapshot_reader(v1: _V1Snapshot) -> FakeSnapshotReader:
    state = v1.read_version_state(v1.version.subject_id, v1.version.content_version)
    key = (v1.version.subject_id, v1.version.content_version)
    return FakeSnapshotReader(versions={key: v1.version}, locations={key: state.locations})


def _door_clients(deps: dict[str, object]) -> dict[str, TestClient]:
    cell = fake_deps_cell(graph=graph(), **deps)
    return {
        "version": make_client_for_door(build_snapshot_door(deps=cell)),
        "observations": make_client_for_door(build_observations_door(deps=cell)),
        "files": make_client_for_door(build_files_door(deps=cell)),
    }


def _v2_doors(store: LiveDatasetStore, copies: DirectoryCopies) -> dict[str, TestClient]:
    """The three doors with v1 records that have no version, over the v2 rows and buckets."""
    return _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(
                store=store, objects={Tier.working: copies.source, Tier.pinned: copies.target}
            ),
        }
    )


def _get(clients: dict[str, TestClient], door: str, version: v2.Version) -> Response:
    path = f"/api/datasets/{version.dataset_id}/{version.version_id}"
    if door == "observations":
        path += "/observations"
    elif door == "files":
        path += f"/files/{_digest(version, 'csv')}"
    return clients[door].get(path, follow_redirects=False)


def _without(body: dict, *keys: str) -> dict:
    return {key: value for key, value in body.items() if key not in keys}


def test_the_v1_version_door_lists_a_v2_version_s_files_under_their_digests(store, working, copies):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    clients = _v2_doors(store, copies)
    v1_clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": v1,
        }
    )

    response = _get(clients, "version", version)
    expected = _get(v1_clients, "version", version)

    assert response.status_code == expected.status_code == 200, response.text
    body = response.json()
    base = f"/api/datasets/{version.dataset_id}/{version.version_id}/files"
    assert [
        (artifact["rendering"], artifact["artifact_digest"], artifact["url"], artifact["bytes"])
        for artifact in body["artifacts"]
    ] == [
        (
            {"format": "csv", "bundle": False, "layout": "frame"},
            _digest(version, "csv"),
            f"{base}/{_digest(version, 'csv')}",
            version.files["csv"].bytes,
        ),
        (
            {"format": "frame"},
            _digest(version, "parquet"),
            f"{base}/{_digest(version, 'parquet')}",
            version.files["parquet"].bytes,
        ),
    ]
    assert body["retention"] == {
        "pinned": False,
        "held_until": cast("datetime", version.expires_at).isoformat().replace("+00:00", "Z"),
    }
    # Every fact the v1 record of the same build states, the v2 version states too.
    assert _without(body, "artifacts", "retention") == _without(
        expected.json(), "artifacts", "retention"
    )

    # Each listed link redirects to its object, whose bytes hash to the listed digest.
    for artifact in body["artifacts"]:
        followed = clients["files"].get(artifact["url"], follow_redirects=False)
        assert followed.status_code == 302, followed.text
        location = followed.headers["location"]
        assert location.startswith("https://storage.test/working/")
        object_name = location.removeprefix("https://storage.test/working/").split("?")[0]
        data = (working.root / object_name).read_bytes()
        assert f"sha256:{hashlib.sha256(data).hexdigest()}" == artifact["artifact_digest"]
    other = clients["files"].get(f"{base}/sha256:{'0' * 64}", follow_redirects=False)
    assert (other.status_code, other.json()["code"]) == (404, "artifact_not_found")


def test_the_v1_observations_door_reads_a_v2_version_s_rows_as_v1_reads_its_frame(
    store, working, copies
):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    v1_clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": v1,
        }
    )

    response = _get(_v2_doors(store, copies), "observations", version)
    expected = _get(v1_clients, "observations", version)

    assert response.status_code == expected.status_code == 200, response.text
    assert response.json() == expected.json()
    assert response.json()["total_obs"] == 2


def test_a_kept_v2_version_is_read_from_the_pinned_bucket_once_its_working_object_has_gone(
    store, working, copies
):
    version = _built(store, working)
    keeping.keep(store, copies, version_id=version.version_id, holder=_HOLDER)
    for format_ in version.files:
        (working.root / version.files[format_].object_name).unlink()
    clients = _v2_doors(store, copies)

    listed = _get(clients, "version", version)
    observations = _get(clients, "observations", version)

    assert listed.status_code == observations.status_code == 200, listed.text
    assert listed.json()["retention"] == {"pinned": True}
    assert {artifact["tier"] for artifact in listed.json()["artifacts"]} == {"pinned"}
    assert observations.json()["total_obs"] == 2


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize(
    ("state", "refusal"),
    [("withdrawn", (410, "snapshot_revoked")), ("expired", (410, "artifact_expired"))],
)
def test_a_v1_door_refuses_a_withdrawn_v2_version_revoked_and_an_expired_one_expired(
    store, working, copies, door, state, refusal
):
    version = _built(store, working)
    with store.transaction() as tx:
        if state == "withdrawn":
            v2.insert_withdrawal(
                tx,
                version_id=version.version_id,
                withdrawn_by="operator",
                reason="bad rows",
                replaced_by=None,
            )
        else:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 minute' "
                "WHERE id = %s",
                (version.version_id,),
            )

    response = _get(_v2_doors(store, copies), door, version)

    assert (response.status_code, response.json()["code"]) == refusal


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_door_reads_a_v1_version_from_the_v1_records_alone(store, working, door):
    version = _built(store, working)
    parquet = (working.root / version.files["parquet"].object_name).read_bytes()
    v1 = _V1Snapshot(version, parquet)
    clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": _v1_snapshot_reader(v1),
            "artifact_store": _V1Store(v1),
            "v2_files": V2Files(store=_NoV2Store(), objects={}),  # ty: ignore[invalid-argument-type]
        }
    )
    if door == "files":
        path = f"/api/datasets/{version.dataset_id}/{version.version_id}/files/{v1.digest}"
        response = clients["files"].get(path, follow_redirects=False)
    else:
        response = _get(clients, door, version)

    assert response.status_code == (302 if door == "files" else 200), response.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize("case", ["unknown_version", "another_dataset"])
def test_a_v1_door_refuses_a_version_neither_record_has_as_before(
    store, working, copies, door, case
):
    version = _built(store, working)
    if case == "unknown_version":
        asked = dataclasses.replace(version, version_id="cv_" + "e" * 32)
    else:
        # The version exists, under a different registered dataset than the path names.
        other = register_definition(build_deps(store), window={"kind": "latest"})
        asked = dataclasses.replace(version, dataset_id=other)

    response = _get(_v2_doors(store, copies), door, asked)

    assert (response.status_code, response.json()["code"]) == (404, "snapshot_not_found")


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_miss_stays_404_with_the_v2_store_down_and_a_stored_v2_version_still_opens(
    store, working, copies, monkeypatch, door
):
    for setting in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS", "DFO_V2_MOUNT_JOBS"):
        monkeypatch.delenv(setting, raising=False)
    version = _built(store, working)
    # With every v2 setting off, the keyed read after the v1 miss fails.
    down = _FailingStore(DatasetStoreConnectionError("connection lost"))
    before = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(store=down, objects={}),  # ty: ignore[invalid-argument-type]
        }
    )

    missed = _get(before, door, version)
    opened = _get(_v2_doors(store, copies), door, version)

    assert (missed.status_code, missed.json()["code"]) == (404, "snapshot_not_found")
    assert opened.status_code == (302 if door == "files" else 200), opened.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
@pytest.mark.parametrize("setting", ["DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"])
def test_a_v1_miss_answers_retryable_503_with_the_v2_read_failing_while_a_setting_is_on(
    store, working, monkeypatch, door, setting
):
    for name in ("DFO_V2_KEEPING", "DFO_V2_MOUNT_DATASETS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(setting, "1")
    version = _built(store, working)
    down = _FailingStore(PoolTimeoutError("no connection free"))
    clients = _door_clients(
        {
            "spec_reader": LiveSpecReader(store=store),
            "snapshot_reader": FakeSnapshotReader(),
            "artifact_store": _Signer(),
            "v2_files": V2Files(store=down, objects={}),  # ty: ignore[invalid-argument-type]
        }
    )

    response = _get(clients, door, version)

    assert (response.status_code, response.json()["retryable"]) == (503, True), response.text


@pytest.mark.parametrize("door", ["version", "observations", "files"])
def test_a_v1_door_that_missed_finds_a_version_another_store_publishes_next_with_no_wait(
    store, working, copies, door
):
    clients = _v2_doors(store, copies)
    unknown = v2.Version(
        version_id="cv_" + "f" * 32,
        dataset_id=_DATASET,
        built_at=datetime.now(UTC),
        read_at=datetime.now(UTC),
        release=None,
        release_read_at=datetime.now(UTC),
        facts=facts_of(),
        files={"csv": v2.RecordedFile(object_name="x", bytes=1, sha256="0" * 64)},
    )
    missed = _get(clients, door, unknown)
    publisher = ConnectionPool(connect=connect_live, size=2)
    try:
        version = _built(LiveDatasetStore(connections=publisher), working)
    finally:
        publisher.close_all()

    opened = _get(clients, door, version)

    # No definition is registered before the build, so v1 answers the miss `spec_not_found`.
    assert (missed.status_code, missed.json()["code"]) == (404, "spec_not_found")
    assert opened.status_code == (302 if door == "files" else 200), opened.text


def test_the_observations_door_refuses_a_v2_file_whose_bytes_do_not_hash_to_the_record(
    store, working, copies
):
    version = _built(store, working)
    (working.root / version.files["parquet"].object_name).write_bytes(b"not the recorded bytes")

    response = _get(_v2_doors(store, copies), "observations", version)

    assert response.status_code >= 500, response.text


def test_a_kept_then_released_v2_version_is_reported_unpinned_with_its_expiry(
    store, working, copies
):
    version = _built(store, working)
    keeping.keep(store, copies, version_id=version.version_id, holder=_HOLDER)
    pinned = _get(_v2_doors(store, copies), "version", version)
    keeping.release(store, version_id=version.version_id, holder=_HOLDER)
    released, _ = _read_version(store, version.version_id)

    response = _get(_v2_doors(store, copies), "version", version)

    assert pinned.json()["retention"] == {"pinned": True}
    assert response.status_code == 200, response.text
    assert response.json()["retention"] == {
        "pinned": False,
        "held_until": cast("datetime", released.expires_at).isoformat().replace("+00:00", "Z"),
    }


class _V1Store(_Signer):
    """The v1 record's artefact store: its bytes by digest, and signed URLs."""

    def __init__(self, v1: _V1Snapshot) -> None:
        self._v1 = v1

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        return self._v1.get(artifact_digest=artifact_digest, tier=tier)


def test_a_snapshot_answer_share_s_v1_part_reopens_the_kept_version_through_the_v1_doors(
    store, working, copies, monkeypatch
):
    from pydantic import SecretStr

    from dfo_apis.datasets.serving.builds.share_holds import answer_holder
    from dfo_apis.presentation.shares.operations import SHARES_DEPS_SLOT
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_data_tools.platform.runtime.config import CallerSettings
    from tests.apis.presentation.shares.support import Allowances
    from tests.apis.presentation.store.conftest import FakePresentationStore, none_withdrawn

    monkeypatch.setenv("DFO_V2_KEEPING", "true")
    monkeypatch.setenv("DFO_V2_ANSWER_SHARES", "true")
    version = _built(store, working)
    frames = _frame_store(store, copies)
    surface = presentation_surface(
        frame_store=frames,
        revision_store=FakeRevisionStore(),
        release_registry=FakeReleaseRegistry(
            release=load_release(catalogue_dir=require_catalogue_dir())
        ),
        share_store=LiveShareStore(store=FakePresentationStore()),
        check_frame=none_withdrawn,
        allowances=Allowances(limit=5),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("share-test-key")),
        dataset_store=store,
    )
    drawn = {"part_index": 0, "dataset": version.dataset_id, "version": version.version_id}
    answer = {"query": "aid to Kenya", "parts": [drawn]}
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        getattr(client.app.state, SHARES_DEPS_SLOT.name).slot_pins = frames
        created = client.post(
            "/api/presentation/shares",
            json={"kind": "search", "latest": False, "answer": answer},
            headers={"x-forwarded-for": "203.0.113.7"},
        )
        assert created.status_code == 201, created.text
        share_id = created.json()["id"]
        (part,) = client.get(f"/api/presentation/shares/{share_id}").json()["payload"]["parts"]

    assert (part["spec_id"], part["content_version"], part["artifact_digest"]) == (
        version.dataset_id,
        version.version_id,
        _digest(version, "csv"),
    )
    _, holds = _read_version(store, version.version_id)
    assert [(h.holder_kind, h.holder_id) for h in holds] == [("pin", answer_holder(share_id).id)]

    # A reader of v1 shares opens the part's version, rows and CSV through the v1 doors, from
    # the pinned bucket once the working objects have gone.
    for format_ in version.files:
        (working.root / version.files[format_].object_name).unlink()
    clients = _v2_doors(store, copies)
    opened = clients["version"].get(f"/api/datasets/{part['spec_id']}/{part['content_version']}")
    assert opened.status_code == 200, opened.text
    assert part["artifact_digest"] in [a["artifact_digest"] for a in opened.json()["artifacts"]]
    rows = _get(clients, "observations", version)
    assert rows.status_code == 200, rows.text
    assert rows.json()["total_obs"] == 2
    csv = clients["files"].get(
        f"/api/datasets/{part['spec_id']}/{part['content_version']}/files/{part['artifact_digest']}",
        follow_redirects=False,
    )
    assert csv.status_code == 302, csv.text
    assert csv.headers["location"].startswith("https://storage.test/pinned/")
