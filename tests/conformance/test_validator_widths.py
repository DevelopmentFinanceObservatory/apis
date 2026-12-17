"""The three shipped validator formats must survive changes of their shared encoder."""

import hashlib

import pytest

from dfo_apis.datasets.doors.headers import head_answer_etag
from dfo_apis.v2.caching import strong_etag
from dfo_data_tools.platform.web.static_response import freeze_public_body


@pytest.mark.parametrize("body", [b"", b"{}", b"\x00\xff"])
def test_strong_validators_keep_their_wire_format(body: bytes):
    digest = hashlib.sha256(body).hexdigest()
    assert strong_etag(body) == f'"{digest}"'
    frozen = freeze_public_body(body, media_type="application/octet-stream", cache_control="public")
    assert frozen.etag_identity == f'"{digest[:16]}"'
    for freshness in ("current", "pending", "stale"):
        fresh = hashlib.sha256(body + b"\n" + freshness.encode()).hexdigest()
        assert head_answer_etag(body, freshness=freshness) == f'"{fresh[:32]}"'
