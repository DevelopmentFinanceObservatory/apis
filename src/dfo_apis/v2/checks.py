"""The request checks a `/v2` request with a JSON body runs before any other work.

`json_body` builds a FastAPI dependency that returns the parsed JSON body after these checks,
in this order:

- With `check_origin`, an `Origin` header, when present, is on the first-party allow-list,
  else `403 forbidden`. A caller outside a browser sends none and passes.
- `Content-Type` is the route's media type, `application/json` for a `POST`, else
  `415 unsupported_media_type` with `Accept-Post` (or `Accept-Patch` for a `PATCH`) naming it.
- `Content-Encoding` is absent or `identity`, else `400 request_invalid`.
- The body is at most `x-input-bounds.body_kib` KiB, else `413 payload_too_large`. The body is
  read no further than that bound.
- The body is JSON nested at most `x-input-bounds.json_depth` levels, else
  `400 request_invalid`. Depth is counted on the bytes before parsing.
- No string or member name in the body holds a lone surrogate or the zero character, which the
  store cannot hold, else `400 request_invalid` with a `pointer` to the string, or to the object
  with the name (`json_text.loads`).

The media type check runs on every route. The `Origin` check guards against a post from
another site. Route 5 builds its dependency with `check_origin=False` and stays open to any
origin.

`refuse_zero_character` checks the path and query of every `/v2` request, and
`refuse_undeclared_query` the names in its query, as dependencies of the app
(`mount.build_v2_app`).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterator
from difflib import get_close_matches
from inspect import isclass
from typing import get_args, get_origin

from fastapi import Request
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from pydantic import BaseModel

from dfo_apis.contract import input_bounds
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.wire import json_text

CITATION_PREFIX = "/v/"
_TRACKING = re.compile(
    r"utm_\w+|fbclid|igshid|gclid|dclid|gbraid|wbraid|gad_\w+|srsltid|_ga|_gl|msclkid|mc_[ce]id"
)
"""The parameters that social networks and mailing tools add to a link they carry."""
_NAMED_AT_MOST = 5
"""The unknown names one refusal states, so a long query costs no more than a short one."""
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


def _check_media_type(request: Request, media_type: str) -> None:
    sent = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if sent != media_type:
        accept = "Accept-Patch" if request.method == "PATCH" else "Accept-Post"
        raise ProblemError(
            "unsupported_media_type",
            detail=f"Send Content-Type: {media_type}.",
            headers={accept: media_type},
        )


def check_request_origin(request: Request, origins: frozenset[str]) -> None:
    origin = request.headers.get("origin")
    if origin is not None and origin not in origins:
        raise ProblemError("forbidden", detail="This origin may not send this request.")


async def refuse_zero_character(request: Request) -> None:
    """Refuse a path or query value with the zero character (`%00`), which no store statement
    takes. A lone surrogate cannot reach either: percent-decoding replaces it.

    Raises:
        ProblemError: `404 not_found` for a path value, as for any id of another form, and
            `400 request_invalid` naming the parameter for a query value.
    """
    if any("\x00" in str(value) for value in request.path_params.values()):
        raise ProblemError("not_found", detail="The path holds the zero character U+0000.")
    for name, value in request.query_params.multi_items():
        if "\x00" in value:
            raise ProblemError(
                "request_invalid",
                detail="A parameter holds the zero character U+0000.",
                parameter=name,
            )


def _takes_many(annotation: object) -> bool:
    return get_origin(annotation) is list or any(map(_takes_many, get_args(annotation)))


def _declared(dependant: Dependant) -> Iterator[tuple[str, bool]]:
    for field in dependant.query_params:
        annotation = field.field_info.annotation
        if isclass(annotation) and issubclass(annotation, BaseModel):
            for name, member in annotation.model_fields.items():
                yield member.alias or name, _takes_many(member.annotation)
        else:
            yield field.alias, _takes_many(annotation)
    for dependency in dependant.dependencies:
        yield from _declared(dependency)


def query_parameters(route: APIRoute) -> dict[str, bool]:
    """Each query parameter `route` declares, and whether a request may repeat it."""
    return dict(_declared(route.dependant))


def _listed(names: Collection[str]) -> str:
    *most, last = names
    return f"{', '.join(most)} and {last}" if most else last


async def refuse_undeclared_query(request: Request) -> None:
    """Refuse a query parameter the matched route does not declare, and one stated twice that
    takes one value. A tracking parameter is ignored, and so is every parameter of a citation link
    (`CITATION_PREFIX`), which is printed for readers.

    Raises:
        ProblemError: `400 request_invalid` naming the first parameter at fault.
    """
    route = request.scope["route"]
    if not request.query_params or route.path.startswith(CITATION_PREFIX):
        return
    declared = query_parameters(route)
    stated = Counter(
        name for name, _ in request.query_params.multi_items() if not _TRACKING.fullmatch(name)
    )
    operation = f"{request.method} {route.path}"
    if unknown := [name for name in stated if name not in declared]:
        named = unknown[:_NAMED_AT_MOST]
        more = f" and {len(unknown) - len(named)} more" if len(unknown) > len(named) else ""
        detail = f"{operation} does not take {', '.join(map(repr, named))}{more}."
        for name in named:
            if near := get_close_matches(name.lower(), declared, n=1):
                detail += f" For {name!r}, did you mean {near[0]}?"
        taken = _listed(declared) if declared else "no query parameter"
        raise ProblemError(
            "request_invalid", detail=f"{detail} It takes {taken}.", parameter=unknown[0]
        )
    for name, times in stated.items():
        if times > 1 and not declared[name]:
            raise ProblemError(
                "request_invalid",
                detail=f"{operation} takes one {name}, and the request states {times}.",
                parameter=name,
            )


def json_body(
    *,
    allowed_origins: Collection[str] = (),
    check_origin: bool = True,
    media_type: str = "application/json",
) -> Callable[[Request], Awaitable[object]]:
    """A dependency that runs the request checks and returns the parsed JSON body. It checks the
    `Origin` first, then the `Content-Type`, then the encoding, size and depth of the body.

    `media_type` is the `Content-Type` the route takes. `allowed_origins` is the first-party
    allow-list an `Origin` header must be on. `check_origin=False` skips the `Origin` check.
    """
    origins = frozenset(allowed_origins)
    bounds = input_bounds()
    cap = bounds["body_kib"] * 1024
    max_depth = bounds["json_depth"]

    async def checked_json_body(request: Request) -> object:
        if check_origin:
            check_request_origin(request, origins)
        _check_media_type(request, media_type)
        encoding = request.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise ProblemError("request_invalid", detail="Send the body uncompressed.")
        body = await _read_capped(request, cap)
        if _deeper_than(body, max_depth):
            raise ProblemError(
                "request_invalid", detail=f"The body nests more than {max_depth} levels."
            )
        try:
            return json_text.loads(body)
        except json_text.UnstorableTextError as bad:
            raise ProblemError(
                "request_invalid",
                detail=f"The body cannot be read: {bad}.",
                pointer=bad.pointer,
            ) from None
        except ValueError:
            raise ProblemError("request_invalid", detail="The body is not JSON.") from None

    return checked_json_body
