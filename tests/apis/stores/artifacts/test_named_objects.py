"""`GcsNamedObjects`: a create is refused outside its grant, a create-only refusal at
finalisation is `ObjectNameTaken`, a tombstone takes a name for good, and every read treats a
tombstone as no object."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.cloud.storage.exceptions import InvalidResponse

from dfo_apis.stores.artifacts.named import GcsNamedObjects, ObjectMissing, ObjectNameTaken
from dfo_apis.stores.database.write_grants import WriteGrant, WriteNotGranted
from tests.apis.stores.artifacts.conftest import FakeGCSBlob, FakeGCSClient

_NAME = "cv_" + "a" * 32 + "/job_1.1/data.csv"
_GRANT = WriteGrant(version_id=_NAME.split("/")[0], tier="working", names=frozenset({_NAME}))
# The most the storage client sends in one request.
_ONE_REQUEST = 8 * 1024 * 1024
# The largest recorded size a reader downloads whole at once.
_ONE_READ = 1024 * 1024
_UNREAD = ServiceUnavailable("the metadata read failed")


def _unread(_name: str, **_options: object) -> None:
    raise _UNREAD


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


def test_a_412_at_finalisation_of_a_streamed_upload_is_the_name_taken():
    client, objects = _objects()
    response = SimpleNamespace(status_code=412, headers={}, content=b"")
    client.bucket("working").raise_on_next_upload = InvalidResponse(response, "precondition")

    with (
        pytest.raises(ObjectNameTaken),
        objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink,
    ):
        sink.write(bytes(_ONE_REQUEST + 1))


@pytest.mark.parametrize(("extra", "streamed"), [(0, False), (1, True)])
def test_an_object_past_8_mib_streams_and_a_smaller_one_is_one_request(extra, streamed):
    client, objects = _objects()
    parts = [b"a" * (_ONE_REQUEST - 1), b"b", b"c" * extra]

    with objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink:
        for part in parts:
            sink.write(part)

    bucket = client.bucket("working")
    assert (bucket.last_writer is not None) is streamed
    assert bucket.objects[_NAME] == b"".join(parts)


@pytest.mark.parametrize(
    ("data", "meanwhile", "taken", "stored"),
    [
        pytest.param(b"bytes", None, False, 1, id="own-object"),
        pytest.param(b"bytes", b"other", True, 2, id="same-size-other-bytes"),
        pytest.param(b"bytes", _UNREAD, True, 1, id="object-not-read"),
        # A tombstone has the size and the checksum of an empty file.
        pytest.param(b"", "tombstone", True, 2, id="tombstone"),
    ],
)
def test_a_send_repeated_after_a_lost_response_meets_its_own_object(
    monkeypatch, data, meanwhile, taken, stored
):
    client, objects = _objects()
    send = FakeGCSBlob.upload_from_string

    def sent_twice(blob, *args, **kwargs):
        monkeypatch.setattr(FakeGCSBlob, "upload_from_string", send)
        send(blob, *args, **kwargs)
        if meanwhile == "tombstone":
            objects.tombstone(_NAME)
        elif meanwhile is _UNREAD:
            monkeypatch.setattr(client.bucket("working"), "get_blob", _unread)
        elif meanwhile is not None:
            client.bucket("working")._land(_NAME, meanwhile)
        send(blob, *args, **kwargs)

    monkeypatch.setattr(FakeGCSBlob, "upload_from_string", sent_twice)

    with (
        pytest.raises(ObjectNameTaken) if taken else nullcontext() as raised,
        objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink,
    ):
        sink.write(data)

    assert len(client.bucket("working").upload_log) == stored
    if raised is not None:
        assert (raised.value.__cause__ is _UNREAD) is (meanwhile is _UNREAD)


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


def test_a_tombstone_reads_as_no_object():
    client, objects = _objects()
    with objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink:
        sink.write(b"bytes")
    assert (objects.exists(_NAME), objects.read(_NAME)) == (True, b"bytes")

    objects.tombstone(_NAME)

    assert objects.exists(_NAME) is False
    with pytest.raises(ObjectMissing):
        objects.read(_NAME)
    with pytest.raises(ObjectMissing), objects.open_reader(_NAME):
        pass
    assert client.bucket("working").downloads == [_NAME]


def test_a_read_downloads_only_the_generation_it_found():
    client, objects = _objects()
    with objects.create(_NAME, grant=_GRANT, content_type="text/csv") as sink:
        sink.write(b"bytes")
    bucket = client.bucket("working")
    get_blob = bucket.get_blob

    def found_then_tombstoned(name, **options):
        found = get_blob(name, **options)
        # The metadata as read, before a takedown overwrites the object.
        seen = SimpleNamespace(name=name, metadata=found.metadata, generation=found.generation)
        bucket.get_blob = get_blob  # ty: ignore[invalid-assignment]
        objects.tombstone(name)
        return seen

    bucket.get_blob = found_then_tombstoned  # ty: ignore[invalid-assignment]

    with pytest.raises(ObjectMissing):
        objects.read(_NAME)


def _requests(client: FakeGCSClient, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The storage requests the bucket gets from now on, in order. A ranged reader counts as one
    download, however many ranges it reads."""
    bucket = client.bucket("working")
    get_blob, download = bucket.get_blob, FakeGCSBlob.download_as_bytes
    requests: list[str] = []

    def metadata(name, **options):
        requests.append("metadata")
        return get_blob(name, **options)

    def downloaded(blob):
        requests.append("download")
        return download(blob)

    monkeypatch.setattr(bucket, "get_blob", metadata)
    monkeypatch.setattr(FakeGCSBlob, "download_as_bytes", downloaded)
    return requests


@pytest.mark.parametrize(
    ("stored", "size", "expected"),
    [
        pytest.param(5, 5, ["download"], id="small"),
        pytest.param(_ONE_READ, _ONE_READ, ["download"], id="at-the-limit"),
        pytest.param(_ONE_READ + 1, _ONE_READ + 1, ["metadata", "download"], id="larger"),
        pytest.param(5, None, ["metadata", "download"], id="no-recorded-size"),
        pytest.param(5, 4, ["download", "metadata", "download"], id="another-length"),
    ],
)
def test_a_small_object_of_its_recorded_size_is_read_in_one_request(
    monkeypatch, stored, size, expected
):
    client, objects = _objects()
    data = b"a" * stored
    client.bucket("working")._land(_NAME, data)
    requests = _requests(client, monkeypatch)

    with objects.open_reader(_NAME, size=size) as reader:
        assert reader.seek(-3, 2) == stored - 3
        assert reader.read() == data[-3:]
        reader.seek(0)
        assert reader.read() == data

    assert requests == expected


@pytest.mark.parametrize(
    ("found", "size", "expected"),
    [
        pytest.param("tombstone", 5, ["download", "metadata"], id="tombstone"),
        # A tombstone has the length of an empty file.
        pytest.param("tombstone", 0, ["metadata"], id="tombstone-of-an-empty-file"),
        pytest.param("nothing", 5, ["download"], id="missing"),
    ],
)
def test_a_tombstone_or_a_missing_object_of_a_recorded_size_reads_as_no_object(
    monkeypatch, found, size, expected
):
    client, objects = _objects()
    if found == "tombstone":
        objects.tombstone(_NAME)
    requests = _requests(client, monkeypatch)

    with pytest.raises(ObjectMissing), objects.open_reader(_NAME, size=size):
        pass

    assert requests == expected
