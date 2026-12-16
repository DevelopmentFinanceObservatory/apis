"""`GcsNamedCopies`: create-only copies between two buckets under one name, judged by size
and the SHA-256 stamped on the copy."""

import hashlib

import pytest

from dfo_apis.stores.artifacts.named import (
    SHA256_METADATA_KEY,
    CopyDiffers,
    GcsNamedCopies,
    GcsNamedObjects,
    ObjectNameTaken,
    SourceObjectMissing,
)
from dfo_apis.stores.database.write_grants import WriteGrant, WriteNotGranted
from tests.apis.stores.artifacts.conftest import FakeGCSBlob, FakeGCSClient

_NAME = "cv_" + "a" * 32 + "/job_1.1/data.csv"
_DATA = b"recipient,value\ncountry/KEN,1\n"
_SHA = hashlib.sha256(_DATA).hexdigest()
_GRANT = WriteGrant(version_id=_NAME.split("/")[0], tier="pinned", names=frozenset({_NAME}))


def _copies() -> tuple[FakeGCSClient, GcsNamedCopies]:
    client = FakeGCSClient()
    client.bucket("working").blob(_NAME).upload_from_string(_DATA, content_type="text/csv")
    copies = GcsNamedCopies(client=client, source="working", target="pinned", target_tier="pinned")  # ty: ignore[invalid-argument-type]
    return client, copies


def test_a_copy_lands_once_with_its_sha256_and_a_repeat_moves_no_bytes():
    client, copies = _copies()
    client.bucket("pinned").rewrite_rounds = 3

    assert copies.copy(_NAME, grant=_GRANT, size=len(_DATA), sha256=_SHA)
    assert not copies.copy(_NAME, grant=_GRANT, size=len(_DATA), sha256=_SHA)

    pinned = client.bucket("pinned")
    assert pinned.objects[_NAME] == _DATA
    assert pinned.content_types[_NAME] == "text/csv"
    assert (pinned.metadata[_NAME] or {})[SHA256_METADATA_KEY] == _SHA
    # Three token rounds for the first copy, none for the repeat.
    assert len(pinned.rewrites) == 3


@pytest.mark.parametrize(
    ("case", "raised"),
    [
        pytest.param("source_gone", SourceObjectMissing, id="source-gone"),
        pytest.param("other_copy", CopyDiffers, id="other-bytes-in-pinned"),
        pytest.param("other_size", CopyDiffers, id="source-of-another-size"),
    ],
)
def test_a_copy_refuses_what_it_cannot_vouch_for(case, raised):
    client, copies = _copies()
    size = len(_DATA)
    if case == "source_gone":
        del client.bucket("working").objects[_NAME]
    elif case == "other_copy":
        client.bucket("pinned").blob(_NAME).upload_from_string(_DATA[:-1] + b"2")
    else:
        size += 1

    with pytest.raises(raised):
        copies.copy(_NAME, grant=_GRANT, size=size, sha256=_SHA)

    if case != "other_copy":
        assert _NAME not in client.bucket("pinned").objects


@pytest.mark.parametrize(
    "grant",
    [
        pytest.param(
            WriteGrant(version_id=_GRANT.version_id, tier="working", names=_GRANT.names),
            id="other-tier",
        ),
        pytest.param(
            WriteGrant(version_id=_GRANT.version_id, tier="pinned", names=frozenset({"x"})),
            id="unregistered-name",
        ),
    ],
)
def test_a_copy_outside_its_grant_reads_and_writes_nothing(grant):
    client, copies = _copies()

    with pytest.raises(WriteNotGranted):
        copies.copy(_NAME, grant=grant, size=len(_DATA), sha256=_SHA)

    assert (client.bucket("pinned").objects, client.bucket("pinned").rewrites) == ({}, [])


@pytest.mark.parametrize("when", ["before", "mid-rewrite"])
def test_a_tombstone_under_the_name_fails_the_copy_as_taken(when, monkeypatch):
    client, copies = _copies()
    pinned = client.bucket("pinned")
    pinned.rewrite_rounds = 3
    tombstones = GcsNamedObjects(client=client, bucket="pinned", tier="pinned")  # ty: ignore[invalid-argument-type]
    if when == "before":
        tombstones.tombstone(_NAME)
    else:
        rewrite = FakeGCSBlob.rewrite

        def tombstoned_after_the_first_round(self, source, token=None, **options):
            if token is not None and not pinned.objects:
                tombstones.tombstone(_NAME)
            return rewrite(self, source, token=token, **options)

        monkeypatch.setattr(FakeGCSBlob, "rewrite", tombstoned_after_the_first_round)

    with pytest.raises(ObjectNameTaken):
        copies.copy(_NAME, grant=_GRANT, size=len(_DATA), sha256=_SHA)

    assert pinned.objects[_NAME] == b""
    assert tombstones.is_tombstone(_NAME)
