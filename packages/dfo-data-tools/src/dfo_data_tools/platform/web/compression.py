"""Gzip buffered JSON and CSV responses, passing streamed ones through as each chunk arrives.

An eligible response always leaves with one `Vary` line, so an outer layer that reads only the first
line keeps every value. The gzip body takes a strong `ETag` as a weak one, since a strong tag names
the identity bytes (RFC 9110 section 8.8.3.3).

`BaseHTTPMiddleware` re-emits every response as a stream, so this layer sits inside every such
layer.
"""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from typing import Any

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from dfo_data_tools.platform.web.static_response import (
    accepts_gzip,
    encode_json_body,
    not_modified,
    serve_encoded_json,
)

COMPRESS_LEVEL = 1
"""Compression runs on the event loop, so the cheap level bounds how long a large response stalls
it.
"""

MINIMUM_SIZE = 1024


def _is_compressible(content_type: str) -> bool:
    media_type = content_type.split(";", 1)[0].strip().lower()
    return media_type in ("text/csv", "application/json") or media_type.endswith("+json")


def _allows_transform(headers: Headers) -> bool:
    return not any(
        directive.strip().lower() == "no-transform"
        for value in headers.getlist("cache-control")
        for directive in value.split(",")
    )


_ENTITY_TAG = re.compile(r'(?:W/)?"[^"]*"')


def _vary_on_accept_encoding(headers: MutableHeaders) -> None:
    lines = ",".join(headers.getlist("vary")).split(",")
    values = [value.strip() for value in lines if value.strip()]
    if not any(value.lower() == "accept-encoding" for value in values):
        values.append("Accept-Encoding")
    headers["Vary"] = ", ".join(values)


def _weaken_etag(headers: MutableHeaders) -> None:
    etag = headers.get("etag")
    if etag and not etag.startswith("W/"):
        headers["ETag"] = f"W/{etag}"


def _match_revalidated_etag(start: Message, *, if_none_match: str) -> None:
    headers = MutableHeaders(raw=start["headers"])
    if f"W/{headers.get('etag')}" in _ENTITY_TAG.findall(if_none_match):
        _weaken_etag(headers)


def _encode(start: Message, body_message: Message, *, client_accepts_gzip: bool) -> Message:
    """Mutates `start`'s headers to match the returned body."""
    body = body_message.get("body", b"")
    if len(body) < MINIMUM_SIZE:
        return body_message

    headers = MutableHeaders(raw=start["headers"])
    _vary_on_accept_encoding(headers)
    if not client_accepts_gzip:
        return body_message

    # `mtime=0` keeps the bytes identical for identical bodies.
    compressed = gzip.compress(body, compresslevel=COMPRESS_LEVEL, mtime=0)
    if len(compressed) >= len(body):
        return body_message

    _weaken_etag(headers)
    headers["Content-Encoding"] = "gzip"
    headers["Content-Length"] = str(len(compressed))
    return {**body_message, "body": compressed}


@dataclass(frozen=True, slots=True)
class EncodedJSON:
    """A JSON payload encoded ahead of its response, so a route can do the CPU work on a worker
    thread.
    """

    identity: bytes
    etag: str
    gzip: bytes | None

    def respond(self, request: Request, *, cache_control: str) -> Response:
        if self.gzip is None or not_modified(request, self.etag):
            return serve_encoded_json(
                request, body=self.identity, etag=self.etag, cache_control=cache_control
            )
        return Response(
            content=self.gzip,
            media_type="application/json",
            headers={
                "ETag": f"W/{self.etag}",
                "Cache-Control": cache_control,
                "Vary": "Accept-Encoding, Origin",
                "Content-Encoding": "gzip",
            },
        )


def encode_json(payload: Any, *, accept_encoding: str) -> EncodedJSON:
    body, etag = encode_json_body(payload)
    compressed = None
    if len(body) >= MINIMUM_SIZE and accepts_gzip(accept_encoding):
        compressed = gzip.compress(body, compresslevel=COMPRESS_LEVEL, mtime=0)
        if len(compressed) >= len(body):
            compressed = None
    return EncodedJSON(identity=body, etag=etag, gzip=compressed)


class BufferedGzipMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_headers = Headers(scope=scope)
        client_accepts_gzip = accepts_gzip(", ".join(request_headers.getlist("accept-encoding")))
        if_none_match = ", ".join(request_headers.getlist("if-none-match"))
        held_start: Message | None = None

        async def send_encoded(message: Message) -> None:
            # Hold a candidate's start until the first body message, since encoding rewrites its
            # headers.
            nonlocal held_start
            if message["type"] == "http.response.start":
                headers = Headers(raw=message["headers"])
                if _allows_transform(headers):
                    if message["status"] == 304:
                        # A cache takes a 304's `Vary` for the stored response's.
                        _vary_on_accept_encoding(MutableHeaders(raw=message["headers"]))
                        _match_revalidated_etag(message, if_none_match=if_none_match)
                    elif "content-encoding" not in headers and _is_compressible(
                        headers.get("content-type", "")
                    ):
                        held_start = message
                        return
            if held_start is None:
                await send(message)
                return

            start, held_start = held_start, None
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                message = _encode(start, message, client_accepts_gzip=client_accepts_gzip)
            await send(start)
            await send(message)

        await self.app(scope, receive, send_encoded)
