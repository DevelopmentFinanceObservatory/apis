"""Serve public JSON with ETags. Pre-encoded bodies are for process-wide, unauthenticated content."""

from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Request, Response
from fastapi.responses import JSONResponse


def _q(parts: list[str]) -> float:
    for param in parts[1:]:
        key, _, value = param.strip().partition("=")
        if key.strip().lower() == "q":
            try:
                return float(value.strip())
            except ValueError:
                return 1.0
    return 1.0


def accepts_gzip(header: str) -> bool:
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
    return f'"{hashlib.sha256(body).hexdigest()[:hex_chars]}"'


_ENTITY_TAG = re.compile(r'(?:W/)?"([^"]*)"')


def etag_matches(if_none_match: str | None, etag: str) -> bool:
    """Tags compare weakly (RFC 9110 section 8.8.3.2). `*` matches, since a current representation
    always exists.
    """
    if if_none_match is None:
        return False
    if "*" in (token.strip() for token in if_none_match.split(",")):
        return True
    opaque = etag.removeprefix("W/").strip('"')
    return opaque in _ENTITY_TAG.findall(if_none_match)


def not_modified(request: Request, etag: str) -> bool:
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
    """Build a fresh `Response` each time, since Starlette's CORS middleware mutates headers."""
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
    identity: bytes
    gzip: bytes | None
    etag_identity: str
    etag_gzip: str | None
    cache_control: str
    media_type: str = "application/json"

    def __post_init__(self) -> None:
        if (self.gzip is None) != (self.etag_gzip is None):
            raise ValueError("gzip and etag_gzip must both be None or both be set")

    def respond(self, request: Request) -> Response:
        """Gzip is selected before `If-None-Match` is checked, so gzip clients revalidate against
        its ETag.
        """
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


def freeze_public_json(payload: Any, *, max_age: int) -> FrozenJSON:
    """`mtime=0` gives identical gzip bytes and ETags across processes."""
    return freeze_public_body(
        bytes(JSONResponse(payload).body),
        media_type="application/json",
        cache_control=f"public, max-age={max_age}",
    )


def freeze_public_body(
    body: bytes, *, media_type: str, cache_control: str, etag: str | None = None
) -> FrozenBody:
    """`mtime=0` gives identical gzip bytes and ETags across processes. `etag`, when given, is used
    for both encodings.
    """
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
    body = bytes(JSONResponse(payload).body)
    return body, strong_etag(body, hex_chars=16)


def serve_encoded_json(
    request: Request,
    *,
    body: bytes,
    etag: str,
    cache_control: str,
) -> Response:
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
    """The `ETag` covers the identity bytes, and the compression layer weakens it on a gzip body."""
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
    """A payload with a transient gap (a failed read or an unloaded index) answers `no-store` with
    no `ETag`, so a shared cache never keeps the fault.
    """
    if transient_gap:
        return JSONResponse(payload, headers={"Cache-Control": NO_STORE})
    return dynamic_public_json(payload, request, cache_control=f"public, max-age={max_age}")
