"""Serve public JSON with ETags, either pre-encoded or generated per request.

`freeze_public_json` is for process-wide, unauthenticated content, and `freeze_public_body`
for such content in any other media type. Use `dynamic_public_json` for changing payloads.
Each supports conditional requests and varies on encoding and origin. `gapped_public_json`
serves a payload whose gaps are permanent as public and one with a transient gap as
`no-store`.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Request, Response
from fastapi.responses import JSONResponse


def _q(parts: list[str]) -> float:
    """Return the coding's q-value, defaulting to 1.0 when absent or invalid."""
    for param in parts[1:]:
        key, _, value = param.strip().partition("=")
        if key.strip().lower() == "q":
            try:
                return float(value.strip())
            except ValueError:
                return 1.0
    return 1.0


def accepts_gzip(header: str) -> bool:
    """Use a `gzip`/`x-gzip` q-value, then `*`.

    Missing entries mean 0."""
    explicit_q: float | None = None
    star_q: float | None = None
    for token in header.split(","):
        parts = token.split(";")
        coding = parts[0].strip().lower()
        if coding in ("gzip", "x-gzip"):
            explicit_q = _q(parts)
        elif coding == "*":
            star_q = _q(parts)
    effective_q = explicit_q if explicit_q is not None else star_q if star_q is not None else 0.0
    return effective_q > 0


def strong_etag(body: bytes, *, hex_chars: Literal[16, 32, 64] = 64) -> str:
    """Quote the SHA-256 digest, retaining the published width of each surface."""
    return f'"{hashlib.sha256(body).hexdigest()[:hex_chars]}"'


_ENTITY_TAG = re.compile(r'(?:W/)?"([^"]*)"')


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Return whether an `If-None-Match` value names `etag` or is `*`.

    Tags compare weakly under RFC 9110 section 8.8.3.2. A listed entity tag matches when its
    opaque tag, with any `W/` dropped, equals `etag`'s, so `"x"` and `W/"x"` each match either
    form. A bare `*` matches because the response always has a current representation."""
    if if_none_match is None:
        return False
    if "*" in (token.strip() for token in if_none_match.split(",")):
        return True
    opaque = etag.removeprefix("W/").strip('"')
    return opaque in _ENTITY_TAG.findall(if_none_match)


def not_modified(request: Request, etag: str) -> bool:
    """Return `etag_matches` over the request's `If-None-Match` lines, joined."""
    return etag_matches(", ".join(request.headers.getlist("if-none-match")), etag)


def _conditional_response(
    request: Request,
    *,
    body: bytes,
    etag: str,
    cache_control: str,
    content_encoding: str | None,
    media_type: str = "application/json",
) -> Response:
    """Serve a representation of `media_type` with conditional request handling.

    Return 304 for matching `If-None-Match` tokens, including `*`. Otherwise return 200.
    The ETag check accepts weak `W/` entries. `Vary` includes `Accept-Encoding` because gzip
    changes the representation and `Origin` because CORS headers vary by request. Build a fresh
    `Response` each time because Starlette's CORS middleware mutates headers.
    """
    headers = {
        "ETag": etag,
        "Cache-Control": cache_control,
        "Vary": "Accept-Encoding, Origin",
    }

    if not_modified(request, etag):
        return Response(status_code=304, headers=headers)

    if content_encoding is not None:
        headers["Content-Encoding"] = content_encoding
    return Response(content=body, media_type=media_type, headers=headers)


@dataclass(frozen=True, slots=True)
class FrozenBody:
    """Pre-encoded representations for one document of `media_type`.

    `gzip` and `etag_gzip` are set when compression saves bytes. Otherwise `respond` uses
    `identity`."""

    identity: bytes
    gzip: bytes | None
    etag_identity: str
    etag_gzip: str | None
    cache_control: str
    media_type: str = "application/json"

    def __post_init__(self) -> None:
        """Require `gzip` and `etag_gzip` to be both set or both absent."""
        if (self.gzip is None) != (self.etag_gzip is None):
            raise ValueError("gzip and etag_gzip must both be None or both be set")

    def respond(self, request: Request) -> Response:
        """Serve the selected representation, or return 304 for its matching ETag.

        Select gzip before checking `If-None-Match`, so gzip clients use its ETag. When
        `Accept-Encoding` names neither supported encoding, serve identity under RFC 9110's
        available-representation rule."""
        accept_encoding = ", ".join(request.headers.getlist("accept-encoding"))
        use_gzip = self.gzip is not None and accepts_gzip(accept_encoding)
        body = self.gzip if use_gzip else self.identity
        etag = self.etag_gzip if use_gzip else self.etag_identity
        assert body is not None
        assert etag is not None

        return _conditional_response(
            request,
            body=body,
            etag=etag,
            cache_control=self.cache_control,
            content_encoding="gzip" if use_gzip else None,
            media_type=self.media_type,
        )


FrozenJSON = FrozenBody
"""A `FrozenBody` of JSON, as `freeze_public_json` builds it."""


def freeze_public_json(payload: Any, *, max_age: int) -> FrozenJSON:
    """Encode `payload` once and prepare public response representations.

    Keep gzip only when smaller than identity. `mtime=0` gives identical gzip bytes and ETags
    across processes serving the same payload."""
    return freeze_public_body(
        bytes(JSONResponse(payload).body),
        media_type="application/json",
        cache_control=f"public, max-age={max_age}",
    )


def freeze_public_body(
    body: bytes, *, media_type: str, cache_control: str, etag: str | None = None
) -> FrozenBody:
    """Prepare public response representations of `body`, already encoded as `media_type`,
    each answered with `cache_control`.

    Gzip at level 6 is kept only when smaller than identity. `mtime=0` gives identical gzip
    bytes and ETags across processes serving the same body. Each encoding takes a strong ETag
    of its bytes, or `etag` on both where the caller gives one, such as a weak tag naming
    the identity bytes."""
    gzip_candidate = gzip.compress(body, compresslevel=6, mtime=0)
    gzip_body = gzip_candidate if len(gzip_candidate) < len(body) else None
    etag_gzip = None
    if gzip_body is not None:
        etag_gzip = etag if etag is not None else strong_etag(gzip_body, hex_chars=16)
    return FrozenBody(
        identity=body,
        gzip=gzip_body,
        etag_identity=etag if etag is not None else strong_etag(body, hex_chars=16),
        etag_gzip=etag_gzip,
        cache_control=cache_control,
        media_type=media_type,
    )


_DEFAULT_DYNAMIC_CACHE_CONTROL = "public, no-cache"


def encode_json_body(payload: Any) -> tuple[bytes, str]:
    """Return identity-encoded JSON bytes and their ETag for reuse with `serve_encoded_json`."""
    body = bytes(JSONResponse(payload).body)
    return body, strong_etag(body, hex_chars=16)


def serve_encoded_json(
    request: Request,
    *,
    body: bytes,
    etag: str,
    cache_control: str,
) -> Response:
    """Serve identity-encoded JSON with ETag checks and `Vary` headers.

    `Content-Encoding` is omitted. `body` and `etag` can come from `encode_json_body`."""
    return _conditional_response(
        request,
        body=body,
        etag=etag,
        cache_control=cache_control,
        content_encoding=None,
    )


def dynamic_public_json(
    payload: Any,
    request: Request,
    *,
    cache_control: str | None = None,
) -> Response:
    """Encode a changing payload per request and serve it with a strong ETag.

    The body leaves here identity-encoded, and the `ETag` covers those identity bytes.
    `dfo_data_tools.platform.web.compression` gzips the body for a client that accepts gzip and sends that
    `ETag` as a weak validator (`W/` prefix), on the gzip body and on the 304 that answers
    it. `cache_control` is caller-defined. The default `public, no-cache` permits storage but
    requires revalidation before reuse."""
    body, etag = encode_json_body(payload)
    resolved_cache_control = (
        cache_control if cache_control is not None else _DEFAULT_DYNAMIC_CACHE_CONTROL
    )
    return serve_encoded_json(
        request,
        body=body,
        etag=etag,
        cache_control=resolved_cache_control,
    )


NO_STORE = "no-store"


def gapped_public_json(
    payload: Any,
    request: Request,
    *,
    transient_gap: bool,
    max_age: int = 300,
) -> Response:
    """Serve a payload that may include gaps, choosing its cache policy from where they came from.

    The caller sets `transient_gap` when any gap in `payload` comes from a failed read or an
    unloaded index. Such a payload answers `no-store` with no `ETag`, so a shared cache never
    has a transient fault. Otherwise every gap is permanent, and the payload answers
    `public, max-age=<max_age>` with a strong `ETag` over the identity body, honouring
    `If-None-Match` with 304."""
    if transient_gap:
        return JSONResponse(payload, headers={"Cache-Control": NO_STORE})
    return dynamic_public_json(payload, request, cache_control=f"public, max-age={max_age}")
