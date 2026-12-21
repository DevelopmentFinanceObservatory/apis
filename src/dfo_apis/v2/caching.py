"""The three `/v2` cache classes.

`stored` and `short` responses are the same for every caller and have a strong `ETag`, the
quoted SHA-256 of the body, and a `GET` whose `If-None-Match` names it answers `304`. A
component read whose caller may write the component is `no-store`, since its `ETag` leads with
the component's stored state, which no other caller is sent. The contract defines each
`Cache-Control` value in `components.headers`.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from fastapi import Request, Response

from dfo_apis.v2.contract import header_const
from dfo_data_tools.platform.web.static_response import strong_etag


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


def _none_match(header: str | None, etag: str) -> bool:
    """Whether an `If-None-Match` value names `etag`, by the weak comparison RFC 9110 sets for
    this header, or is `*`."""
    if not header:
        return False
    tags = (tag.strip() for tag in header.split(","))
    return any(tag == "*" or tag.removeprefix("W/") == etag for tag in tags)


def cached_response(
    request: Request,
    body: bytes,
    cache: CacheClass,
    *,
    media_type: str = "application/json",
    tags: Iterable[str] = (),
    validator_on_no_store: bool = False,
    etag_state: str | None = None,
) -> Response:
    """`body` as a `200` in `cache`, or a bodiless `304` when the class has a validator and
    the request's `If-None-Match` names it. With `etag_state`, the hex state part of an
    owner's component validator, the `ETag` is that part followed by the body's digest.

    Raises:
        ValueError: `etag_state` with a class a shared cache may store.
    """
    if etag_state is not None and cache is not CacheClass.NO_STORE:
        raise ValueError("a validator that names the stored state is never shared")
    headers = {"Cache-Control": cache.cache_control}
    if unique := dict.fromkeys(tags):
        headers["Cache-Tag"] = ",".join(unique)
    if cache is CacheClass.NO_STORE and not validator_on_no_store:
        return Response(body, media_type=media_type, headers=headers)
    digest = strong_etag(body)
    headers["ETag"] = digest if etag_state is None else f'"{etag_state}{digest[1:-1]}"'
    if _none_match(request.headers.get("if-none-match"), headers["ETag"]):
        return Response(status_code=304, headers=headers)
    return Response(body, media_type=media_type, headers=headers)
