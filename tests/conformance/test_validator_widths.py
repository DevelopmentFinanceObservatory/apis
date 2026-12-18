"""The three shipped validator formats must survive changes of their shared encoder."""

import gzip
import hashlib

import pytest

from dfo_apis.datasets.doors.headers import head_answer_etag
from dfo_apis.v2.caching import strong_etag
from dfo_data_tools.platform.web.static_response import encode_json_body, freeze_public_body


@pytest.mark.parametrize("body", [b"", b"{}", b"\x00\xff"])
def test_strong_validators_keep_their_wire_format(body: bytes):
    digest = hashlib.sha256(body).hexdigest()
    assert strong_etag(body) == f'"{digest}"'
    frozen = freeze_public_body(body, media_type="application/octet-stream", cache_control="public")
    assert frozen.etag_identity == f'"{digest[:16]}"'
    for freshness in ("current", "pending", "stale"):
        fresh = hashlib.sha256(body + b"\n" + freshness.encode()).hexdigest()
        assert head_answer_etag(body, freshness=freshness) == f'"{fresh[:32]}"'


def test_compressed_and_dynamic_validators_hash_the_bytes_they_serve():
    payload = {"label": "development finance " * 100}
    body, validator = encode_json_body(payload)
    assert validator == f'"{hashlib.sha256(body).hexdigest()[:16]}"'
    frozen = freeze_public_body(body, media_type="application/json", cache_control="public")
    assert frozen.gzip is not None
    assert gzip.decompress(frozen.gzip) == body
    assert frozen.etag_gzip == f'"{hashlib.sha256(frozen.gzip).hexdigest()[:16]}"'
