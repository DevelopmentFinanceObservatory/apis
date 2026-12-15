"""`GcsNamedObjects`: a create is refused outside its grant, a create-only refusal at
finalisation is `ObjectNameTaken`, and a tombstone takes a name for good."""

from types import SimpleNamespace

import pytest
from google.cloud.storage.exceptions import InvalidResponse

from dfo_apis.stores.artifacts.named import GcsNamedObjects, ObjectNameTaken
from dfo_apis.stores.database.write_grants import WriteGrant, WriteNotGranted
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_NAME = "cv_" + "a" * 32 + "/job_1.1/data.csv"
_GRANT = WriteGrant(version_id=_NAME.split("/")[0], tier="working", names=frozenset({_NAME}))


def _objects(tier: str | None = "working") -> tuple[FakeGCSClient, GcsNamedObjects]:
    client = FakeGCSClient()
    return client, GcsNamedObjects(client=client, bucket="working", tier=tier)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("tier", "grant"),
    [
        pytest.param("pinned", _GRANT, id="other-tier"),
        pytest.param(None, _GRANT, id="bucket-takes-no-create"),
        pytest.param(
            "working",
            WriteGrant(version_id=_GRANT.version_id, tier="working", names=frozenset({"x"})),
            id="unregistered-name",
        ),
    ],
)
def test_a_create_outside_its_grant_opens_nothing(tier, grant):
    client, objects = _objects(tier)

    with (
        pytest.raises(WriteNotGranted),
        objects.create(_NAME, grant=grant, content_type="") as sink,
    ):
        sink.write(b"bytes")

    assert client.bucket("working").last_writer is None
    assert client.bucket("working").objects == {}


def test_a_412_at_finalisation_is_the_name_taken():
    client, objects = _objects()
    response = SimpleNamespace(status_code=412, headers={}, content=b"")
    client.bucket("working").raise_on_next_upload = InvalidResponse(response, "precondition")

    with (
        pytest.raises(ObjectNameTaken),
        objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink,
    ):
        sink.write(b"bytes")


def test_a_tombstone_written_mid_upload_fails_the_upload_and_stays():
    client, objects = _objects()

    with (
        pytest.raises(ObjectNameTaken),
        objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink,
    ):
        sink.write(b"bytes")
        assert objects.tombstone(_NAME)

    assert client.bucket("working").objects[_NAME] == b""
    assert objects.is_tombstone(_NAME)


def test_a_tombstone_replaces_an_object_once():
    client, objects = _objects()
    with objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink:
        sink.write(b"bytes")
    assert not objects.is_tombstone(_NAME)

    assert objects.tombstone(_NAME)
    assert not objects.tombstone(_NAME)

    assert client.bucket("working").objects[_NAME] == b""
    assert objects.is_tombstone(_NAME)
