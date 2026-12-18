"""The request checks a `/v2` `POST` runs before any other work.

`json_body` builds a FastAPI dependency that returns the parsed JSON body after these checks,
in this order:

- `Content-Type` is `application/json`, else `415 unsupported_media_type` with
  `Accept-Post: application/json`.
- An `Origin` header, when present, is on the first-party allow-list, else `403 forbidden`. A
  caller outside a browser sends none and passes.
- `Content-Encoding` is absent or `identity`, else `400 request_invalid`.
- The body is at most `x-input-bounds.body_kib` KiB, else `413 payload_too_large`. The body is
  read no further than that bound.
- The body is JSON nested at most `x-input-bounds.json_depth` levels, else
  `400 request_invalid`. Depth is counted on the bytes before parsing.

The first two guard against a post from another site, and the contract names them for routes
4 and 8 and `/v2/mcp` only (`x-request-checks`). A route outside those, such as route 5, builds
its dependency with `cross_site=False` and runs the other three.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Collection

from fastapi import Request

from dfo_apis.v2.contract import input_bounds
from dfo_apis.v2.problems import ProblemError

_OPEN = frozenset(b"[{")
_CLOSE = frozenset(b"]}")
_QUOTE = ord('"')
_BACKSLASH = ord("\\")


def _deeper_than(body: bytes, limit: int) -> bool:
    """Whether the JSON text `body` nests arrays and objects more than `limit` levels deep,
    skipping brackets inside strings."""
    depth = 0
    in_string = escaped = False
    for byte in body:
        if in_string:
            if escaped:
                escaped = False
            elif byte == _BACKSLASH:
                escaped = True
            elif byte == _QUOTE:
                in_string = False
        elif byte == _QUOTE:
            in_string = True
        elif byte in _OPEN:
            depth += 1
            if depth > limit:
                return True
        elif byte in _CLOSE:
            depth -= 1
    return False


async def _read_capped(request: Request, cap: int) -> bytes:
    """The request body, refusing `payload_too_large` once it passes `cap` bytes."""
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            size = int(declared)
        except ValueError:
            raise ProblemError(
                "request_invalid", detail="Content-Length is not a number."
            ) from None
        if size > cap:
            raise ProblemError("payload_too_large", detail=f"The body is over {cap} bytes.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > cap:
            raise ProblemError("payload_too_large", detail=f"The body is over {cap} bytes.")
    return bytes(body)


def _check_cross_site(request: Request, origins: frozenset[str]) -> None:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise ProblemError(
            "unsupported_media_type",
            detail="Send Content-Type: application/json.",
            headers={"Accept-Post": "application/json"},
        )
    origin = request.headers.get("origin")
    if origin is not None and origin not in origins:
        raise ProblemError("forbidden", detail="This origin may not send this request.")


def json_body(
    *, allowed_origins: Collection[str] = (), cross_site: bool = True
) -> Callable[[Request], Awaitable[object]]:
    """A dependency that runs the request checks and returns the parsed JSON body.

    `allowed_origins` is the first-party allow-list an `Origin` header must be on.
    `cross_site=False` skips the `Content-Type` and `Origin` checks.
    """
    origins = frozenset(allowed_origins)
    bounds = input_bounds()
    cap = bounds["body_kib"] * 1024
    max_depth = bounds["json_depth"]

    async def checked_json_body(request: Request) -> object:
        if cross_site:
            _check_cross_site(request, origins)
        encoding = request.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise ProblemError("request_invalid", detail="Send the body uncompressed.")
        body = await _read_capped(request, cap)
        if _deeper_than(body, max_depth):
            raise ProblemError(
                "request_invalid", detail=f"The body nests more than {max_depth} levels."
            )
        try:
            return json.loads(body)
        except ValueError:
            raise ProblemError("request_invalid", detail="The body is not JSON.") from None

    return checked_json_body
