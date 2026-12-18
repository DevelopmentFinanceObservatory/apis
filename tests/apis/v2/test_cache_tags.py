"""Component responses carry the purge targets of the rendered representation."""

import hashlib

import pytest
from fastapi import Request

from dfo_apis.v2.caching import CacheClass, cached_response


def _request(tag: str | None = None) -> Request:
    headers = [] if tag is None else [(b"if-none-match", tag.encode())]
    return Request({"type": "http", "method": "GET", "headers": headers})


@pytest.mark.parametrize("cache", list(CacheClass))
def test_expanded_page_keeps_distinct_tags_on_revalidation(cache: CacheClass):
    body = b'{"items":[]}'
    validator = f'"{hashlib.sha256(body).hexdigest()}"'
    tags = ("comp_page", "comp_a", "cv_same", "comp_b", "cv_same")
    for previous, status in ((None, 200), (validator, 304)):
        response = cached_response(
            _request(previous), body, cache, tags=iter(tags), validator_on_no_store=True
        )
        assert response.status_code == status
        assert response.body == (body if status == 200 else b"")
        assert response.headers["cache-tag"] == "comp_page,comp_a,cv_same,comp_b"
        assert response.headers["cache-control"] == cache.cache_control
        assert response.headers["etag"] == validator


def test_private_responses_still_omit_validators_by_default():
    response = cached_response(_request("*"), b"{}", CacheClass.NO_STORE)
    assert response.status_code == 200
    assert "etag" not in response.headers
    assert "cache-tag" not in response.headers
