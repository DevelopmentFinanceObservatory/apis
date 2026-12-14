"""`GcsNamedCopies`: create-only copies between two buckets under one name, judged by size
and the SHA-256 stamped on the copy."""

import hashlib

import pytest

from dfo_apis.stores.artifacts.named import (
    SHA256_METADATA_KEY,
    CopyDiffers,
    GcsNamedCopies,
    SourceObjectMissing,
)
from tests.apis.stores.artifacts.conftest import FakeGCSClient

_NAME = "cv_" + "a" * 32 + "/job_1.1/data.csv"
_DATA = b"recipient,value\ncountry/KEN,1\n"
_SHA = hashlib.sha256(_DATA).hexdigest()


def _copies() -> tuple[FakeGCSClient, GcsNamedCopies]:
    client = FakeGCSClient()
    client.bucket("working").blob(_NAME).upload_from_string(_DATA, content_type="text/csv")
    copies = GcsNamedCopies(client=client, source="working", target="pinned")  # ty: ignore[invalid-argument-type]
    return client, copies


def test_a_copy_lands_once_with_its_sha256_and_a_repeat_moves_no_bytes():
    client, copies = _copies()
    client.bucket("pinned").rewrite_rounds = 3

    assert copies.copy(_NAME, size=len(_DATA), sha256=_SHA)
    assert not copies.copy(_NAME, size=len(_DATA), sha256=_SHA)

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
        copies.copy(_NAME, size=size, sha256=_SHA)

    if case != "other_copy":
        assert _NAME not in client.bucket("pinned").objects
