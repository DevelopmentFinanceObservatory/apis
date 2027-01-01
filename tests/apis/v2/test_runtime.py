"""`dfo_apis.v2.runtime`: capacity and live storage wiring."""

import asyncio
import json
import threading
from contextlib import ExitStack
from types import SimpleNamespace
from typing import cast

import pytest
from google.cloud import storage

from dfo_apis.datasets.execution.deps import Deps, DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.stores.artifacts.errors import ArtifactSigningError
from dfo_apis.stores.artifacts.named import NamedObjects, ObjectMissing
from dfo_apis.stores.artifacts.signing import SignedMethod
from dfo_apis.stores.artifacts.store import LiveArtifactStore
from dfo_apis.stores.artifacts.store import Tier as StorageTier
from dfo_apis.stores.database.errors import DatasetStoreError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2 import runtime as v2_runtime
from dfo_apis.v2.runtime import OpenWaits, _GcsVersionFiles, idle_settings
from dfo_data_tools.platform.telemetry.timings import PhaseTimings, collecting
from tests.apis.stores.artifacts.conftest import FakeGCSClient, RecordingArtifactInventory


@pytest.mark.parametrize(
    ("held", "caller", "admitted"),
    [
        (["a", "a"], "a", True),
        (["a", "a", "a"], "a", False),
        (["a", "a", "a"], "b", True),
        (["a", "b", "c", "d"], "e", False),
    ],
)
def test_a_wait_is_open_while_its_caller_and_the_instance_have_room(held, caller, admitted):
    waits = OpenWaits(limit=3, instance_limit=4)
    with ExitStack() as stack:
        assert all(stack.enter_context(waits.holding(key)) for key in held)
        with waits.holding(caller) as opened:
            assert opened is admitted
    with waits.holding(caller) as reopened:
        assert reopened


def test_a_wait_that_a_garbage_collection_ends_while_another_opens_does_not_block():
    waits = OpenWaits(limit=1, instance_limit=2)
    left = ExitStack()
    left.enter_context(waits.holding("a"))

    class Collected(str):
        def __hash__(self) -> int:
            left.close()
            return super().__hash__()

    def opens() -> None:
        with waits.holding(Collected("b")) as opened:
            assert opened

    thread = threading.Thread(target=opens, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive() and waits.total == 0


@pytest.mark.parametrize(
    "failure",
    [DatasetStoreError("pool closed"), OSError("connection reset")],
    ids=["store", "driver"],
)
def test_a_held_digest_read_that_fails_is_logged_and_startup_goes_on(
    monkeypatch, capsys, failure: Exception
):
    def fail(store: DatasetStore) -> dict[str, int]:
        raise failure

    monkeypatch.setattr(v2_runtime, "report_stale_holds", fail)

    v2_runtime._report_stale_holds(cast("DatasetStore", object()))

    (line,) = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert (line["event"], line["severity"]) == ("datasets_held_digests_unchecked", "WARNING")
    assert line["error"].startswith(type(failure).__name__)


def test_a_version_file_is_read_before_a_cached_url_is_reused(monkeypatch):
    signings: list[str] = []

    def sign(**kwargs: object) -> str:
        signings.append(str(kwargs["method"]))
        return f"https://storage.test/{kwargs['object_name']}"

    monkeypatch.setattr("dfo_apis.stores.artifacts.store.sign_get_url", sign)
    client = FakeGCSClient()
    store = LiveArtifactStore(
        buckets={StorageTier.working: "working", StorageTier.pinned: "pinned"},
        inventory=RecordingArtifactInventory(),
        client=cast("storage.Client", client),
    )
    files = _GcsVersionFiles(artifact_store=store)
    client.bucket("working")._land("v/cv_a.csv", b"a,b\n")

    def signed(method: SignedMethod = "GET") -> str:
        return files.signed_url(
            StorageTier.working,
            "v/cv_a.csv",
            sha256="0" * 64,
            content_type="text/csv",
            filename="cv_a.csv",
            method=method,
        )

    assert signed() == signed("HEAD") == "https://storage.test/v/cv_a.csv"
    del client.bucket("working").objects["v/cv_a.csv"]

    with pytest.raises(ObjectMissing):
        signed()
    assert signings == ["GET", "HEAD"]


_SIGNING_ERROR = ArtifactSigningError(
    bucket="working",
    object_name="v/cv_a.csv",
    digest="sha256:" + "0" * 64,
    error_class_name="TransportError",
    status_code=None,
)


@pytest.mark.parametrize(
    ("stored", "signing"),
    [(True, "signs"), (True, "fails"), (False, "signs"), (False, "fails"), (False, "hangs")],
)
def test_a_link_is_signed_beside_the_existence_read_that_decides(monkeypatch, stored, signing):
    started, release = threading.Event(), threading.Event()

    def sign(**kwargs: object) -> str:
        started.set()
        if signing == "hangs":
            release.wait(timeout=10)
        if signing == "fails":
            raise _SIGNING_ERROR
        return f"https://storage.test/{kwargs['object_name']}"

    monkeypatch.setattr("dfo_apis.stores.artifacts.store.sign_get_url", sign)
    client = FakeGCSClient()
    store = LiveArtifactStore(
        buckets={StorageTier.working: "working", StorageTier.pinned: "pinned"},
        inventory=RecordingArtifactInventory(),
        client=cast("storage.Client", client),
    )
    objects = store.named_objects(StorageTier.working)
    read = type(objects).exists

    def exists(named: NamedObjects, object_name: str) -> bool:
        assert started.wait(timeout=10), "the signature waits for the existence read"
        return read(named, object_name)

    monkeypatch.setattr(type(objects), "exists", exists)
    if stored:
        client.bucket("working")._land("v/cv_a.csv", b"a,b\n")
    timings = PhaseTimings()

    def signed() -> str:
        with collecting(timings):
            return _GcsVersionFiles(artifact_store=store).signed_url(
                StorageTier.working,
                "v/cv_a.csv",
                sha256="0" * 64,
                content_type="text/csv",
                filename="cv_a.csv",
            )

    try:
        if not stored:
            with pytest.raises(ObjectMissing):
                signed()
        elif signing == "fails":
            with pytest.raises(ArtifactSigningError):
                signed()
        else:
            assert signed() == "https://storage.test/v/cv_a.csv"
        assert not release.is_set()
    finally:
        release.set()
    assert timings.count_snapshot() == {"sign_blob_calls": 1}


def test_inline_builds_read_versions_from_both_storage_tiers(monkeypatch):
    client = FakeGCSClient()
    storage_tiers = {StorageTier.working: "working", StorageTier.pinned: "pinned"}
    artifacts = LiveArtifactStore(
        buckets=storage_tiers,
        inventory=RecordingArtifactInventory(),
        client=cast("storage.Client", client),
    )
    name = "v/cv_input.parquet"
    client.bucket("working")._land(name, b"working frame")
    client.bucket("pinned")._land(name, b"pinned frame")
    deps = DepsCell(
        cast(
            "Deps",
            SimpleNamespace(
                artifact_store=artifacts,
                task_client=None,
                settings=DatasetsBuildSettings(),
                enrichment=None,
            ),
        )
    )
    monkeypatch.setattr("dfo_apis.stores.database.provider.shared_pool", object)
    monkeypatch.setattr("dfo_apis.stores.database.provider.close_shared_pool", lambda: None)
    monkeypatch.setattr("dfo_apis.v2.runtime._report_stale_holds", lambda _store: None)
    monkeypatch.setattr(
        "dfo_data_tools.indexes.origin_catalogue.serving.service.get_catalogue_service", object
    )
    monkeypatch.setattr(
        "dfo_data_tools.indexes.origin_catalogue.serving.service.release_catalogue_service",
        lambda _: None,
    )
    monkeypatch.setattr("dfo_data_tools.release.serving.service.get_release_service", object)
    monkeypatch.setattr(
        "dfo_data_tools.release.serving.service.release_release_service", lambda _: None
    )

    async def read_built_files():
        cell = v2_runtime.RuntimeCell()
        async with v2_runtime.open_live_runtime(cell, datasets=deps):
            readers = cell.get().build_services.reads
            assert readers[StorageTier.working].read(name) == b"working frame"
            assert readers[StorageTier.pinned].read(name) == b"pinned frame"
            assert cell.get().buckets is cell.buckets

    asyncio.run(read_built_files())


_IDLE = ("DFO_V2_COMPONENT_WRITES", "DFO_V2_LIVE_SLOT_PASS", "DFO_V2_KEEPING")


@pytest.mark.parametrize(
    ("on", "components_mounted", "idle"),
    [
        ((), False, []),
        (("DFO_V2_COMPONENT_WRITES",), True, []),
        (("DFO_V2_COMPONENT_WRITES",), False, ["DFO_V2_COMPONENT_WRITES"]),
        (("DFO_V2_LIVE_SLOT_PASS", "DFO_V2_KEEPING"), False, []),
        (("DFO_V2_LIVE_SLOT_PASS",), True, ["DFO_V2_LIVE_SLOT_PASS"]),
        (
            ("DFO_V2_COMPONENT_WRITES", "DFO_V2_LIVE_SLOT_PASS"),
            False,
            ["DFO_V2_COMPONENT_WRITES", "DFO_V2_LIVE_SLOT_PASS"],
        ),
    ],
)
def test_a_setting_that_does_nothing_is_named(monkeypatch, on, components_mounted, idle):
    for name in _IDLE:
        monkeypatch.delenv(name, raising=False)
    for name in on:
        monkeypatch.setenv(name, " True ")
    found = idle_settings(components_mounted=components_mounted)
    assert [line.split(" ", 1)[0] for line in found] == idle
