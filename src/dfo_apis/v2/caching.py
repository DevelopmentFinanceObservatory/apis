"""The three `/v2` cache classes.

`stored` and `short` responses are the same for every caller and have a strong `ETag`, the
quoted SHA-256 of the body, and a `GET` whose `If-None-Match` names it answers `304`. A
`no-store` response has no validator. The `Cache-Control` values are the contract's
(`components.headers`).
"""

from __future__ import annotations

import hashlib
from enum import StrEnum

from fastapi import Request, Response

from dfo_apis.v2.contract import header_const


class CacheClass(StrEnum):
    STORED = "stored"
    SHORT = "short"
    NO_STORE = "no-store"

    @property
    def cache_control(self) -> str:
        """The class's `Cache-Control` value."""
        return header_const(_HEADER_COMPONENTS[self])


_HEADER_COMPONENTS = {
    CacheClass.STORED: "CacheStored",
    CacheClass.SHORT: "CacheShort",
    CacheClass.NO_STORE: "CacheNoStore",
}


def strong_etag(body: bytes) -> str:
    """The strong validator of `body`: its SHA-256, hex, in quotes."""
    return f'"{hashlib.sha256(body).hexdigest()}"'


def _none_match(header: str | None, etag: str) -> bool:
    """Whether an `If-None-Match` value names `etag`, by the weak comparison RFC 9110 sets for
    this header, or is `*`."""
    if not header:
        return False
    tags = (tag.strip() for tag in header.split(","))
    return any(tag == "*" or tag.removeprefix("W/") == etag for tag in tags)


def cached_response(
    request: Request, body: bytes, cache: CacheClass, *, media_type: str = "application/json"
) -> Response:
    """`body` as a `200` in `cache`, or a bodiless `304` when the class has a validator and
    the request's `If-None-Match` names it."""
    headers = {"Cache-Control": cache.cache_control}
    if cache is CacheClass.NO_STORE:
        return Response(body, media_type=media_type, headers=headers)
    headers["ETag"] = strong_etag(body)
    if _none_match(request.headers.get("if-none-match"), headers["ETag"]):
        return Response(status_code=304, headers=headers)
    return Response(body, media_type=media_type, headers=headers)
