"""The legacy HEAD validator includes the freshness state."""

import hashlib

import pytest

from dfo_apis.datasets.doors.headers import head_answer_etag


@pytest.mark.parametrize("body", [b"", b"{}", b"\x00\xff"])
def test_head_validator_keeps_its_wire_format(body: bytes):
    for freshness in ("current", "pending", "stale"):
        fresh = hashlib.sha256(body + b"\n" + freshness.encode()).hexdigest()
        assert head_answer_etag(body, freshness=freshness) == f'"{fresh[:32]}"'
