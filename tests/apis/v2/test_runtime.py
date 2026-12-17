"""`dfo_apis.v2.runtime`: the open waits per process and the GCS version files."""

import json
from contextlib import ExitStack
from typing import cast

import pytest
from google.cloud import storage

from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.store import LiveArtifactStore
from dfo_apis.stores.artifacts.store import Tier as StorageTier
from dfo_apis.stores.database.errors import DatasetStoreError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2 import runtime as v2_runtime
from dfo_apis.v2.runtime import OpenWaits, _GcsVersionFiles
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
        signings.append(str(kwargs["object_name"]))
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

    def signed() -> str:
        return files.signed_url(
            StorageTier.working,
            "v/cv_a.csv",
            sha256="0" * 64,
            content_type="text/csv",
            filename="cv_a.csv",
        )

    assert signed() == "https://storage.test/v/cv_a.csv"
    del client.bucket("working").objects["v/cv_a.csv"]

    with pytest.raises(ObjectMissing):
        signed()
    assert signings == ["v/cv_a.csv"]
