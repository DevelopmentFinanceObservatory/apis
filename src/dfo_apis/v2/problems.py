"""RFC 9457 problems for `/v2`.

A problem's status and action come from the contract's code registry
(`dfo_apis.contract.code_rules`), so one code has one status and one action on every route.
A problem whose action is `retry` has `retry_after` and the `Retry-After` header. Every problem
is `no-store`, and a problem answering a request a limit counted has that count's
`X-RateLimit-*` headers (`record_rate_headers`). A store that could not answer, such as a
connection borrow that times out (`PoolTimeoutError`), a wait the request's deadline ended
(`DeadlinePassed`), any other wait that ended (`TimeoutError`) or a cut statement, answers a retryable `503 service_unavailable` wherever it
is raised.
"""

from __future__ import annotations

import json
import logging
import traceback
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect
from starlette.routing import BaseRoute, Match, Route

from dfo_apis.contract import code_rules
from dfo_apis.v2.caching import CacheClass
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.web.json_body import CheckedBodyRoute
from dfo_data_tools.platform.wire.store_errors import safe_diagnostics

logger = logging.getLogger(__name__)

PROBLEM_JSON = "application/problem+json"
TYPE_BASE = "https://developmentfinance.org/codes/"
DEFAULT_RETRY_AFTER_SECONDS = 1
"""`retry_after` of a retryable problem whose raiser names no wait: v1's shortest
`Retry-After` (`dfo_data_tools.platform.wire.problem.BACKPRESSURE_HEADERS`)."""
_RATE_HEADERS = "v2_rate_headers"
"""The `request.state` attribute `record_rate_headers` writes."""


def record_rate_headers(request: Request, headers: Mapping[str, str]) -> None:
    """Record the `X-RateLimit-*` headers of the limit that counted `request`, which every
    problem answering it includes."""
    setattr(request.state, _RATE_HEADERS, dict(headers))


def _rate_headers(request: Request) -> dict[str, str]:
    return dict(getattr(request.state, _RATE_HEADERS, {}))


class ProblemError(Exception):
    """Raised inside a `/v2` request to answer with the problem for `code`.

    `pointer` is the JSON Pointer to the body member at fault and `parameter` the name of the
    query parameter at fault. `cause` narrows the code and `params` holds the values the
    problem names. `next_requests` is the problem's `next`, a list of `next_request` items, and
    `alternatives` its `alternatives`, the edits a 422 offers in place of the request. `headers`
    adds response headers, such as `Allow` on a 405.
    """

    def __init__(
        self,
        code: str,
        *,
        detail: str | None = None,
        retry_after: int | None = None,
        pointer: str | None = None,
        parameter: str | None = None,
        cause: str | None = None,
        params: Mapping[str, Any] | None = None,
        current: str | None = None,
        next_requests: Sequence[Mapping[str, Any]] | None = None,
        alternatives: Sequence[Mapping[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail
        self.retry_after = retry_after
        self.pointer = pointer
        self.parameter = parameter
        self.cause = cause
        self.params = params
        self.current = current
        self.next_requests = next_requests
        self.alternatives = alternatives
        self.headers = headers


_WRITE_METHODS = frozenset({"POST", "PATCH"})
NEXT_METHODS = frozenset({"GET", "POST", "PATCH", "DELETE"})
"""The methods a `next` item names."""


def next_request(
    method: str,
    href: str,
    *,
    body: Mapping[str, Any] | None = None,
    body_schema: str | None = None,
) -> dict[str, Any]:
    """One `next` item, the contract's `NextRequest`.

    A POST or PATCH has exactly one of `body`, which makes it a ready request, and
    `body_schema`, the name of the request schema whose body the caller writes, such as
    `DatasetCreateRequest`. A GET or DELETE has neither.

    Raises:
        ValueError: the item breaks that rule.
    """
    item: dict[str, Any] = {"method": method, "href": href}
    if body is not None:
        item["body"] = dict(body)
    if body_schema is not None:
        item["body_schema"] = body_schema
    return check_next_request(item)


def check_next_request(item: object) -> dict[str, Any]:
    """`item` as a `next` item, checked by the rule `next_request` states: an object with
    exactly `NextRequest`'s members, a `method` of `NEXT_METHODS` and a text `href`.

    Raises:
        ValueError: `item` is not an object, lacks `method` or `href`, holds a member
            `NextRequest` lacks or a `method` or `href` of another type or value, or breaks the
            rule.
    """
    if not isinstance(item, Mapping):
        raise ValueError(f"a next item is an object: {item!r}")
    missing = {"method", "href"} - set(item)
    if missing:
        raise ValueError(f"a next item needs {sorted(missing)}: {item!r}")
    extra = set(item) - {"method", "href", "body", "body_schema"}
    if extra:
        raise ValueError(f"a next item has no member {sorted(extra)}")
    method, href = item["method"], item["href"]
    if not isinstance(method, str) or method not in NEXT_METHODS:
        raise ValueError(f"a next item's method is one of {sorted(NEXT_METHODS)}: {item!r}")
    if not isinstance(href, str):
        raise ValueError(f"a next item's href is text: {item!r}")
    stated = ("body" in item) + ("body_schema" in item)
    if method in _WRITE_METHODS and stated != 1:
        raise ValueError(f"a next {method} has one of body and body_schema: {item!r}")
    if method not in _WRITE_METHODS and stated:
        raise ValueError(f"a next {method} has no body: {item!r}")
    return dict(item)


def problem_body(
    code: str,
    *,
    detail: str | None = None,
    retry_after: int | None = None,
    pointer: str | None = None,
    parameter: str | None = None,
    cause: str | None = None,
    params: Mapping[str, Any] | None = None,
    current: str | None = None,
    next_requests: Sequence[Mapping[str, Any]] | None = None,
    alternatives: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The problem object for `code`, with its status and action from the registry, as a
    response body or a failed job's `problem` has it. A retryable problem has `retry_after`.

    Raises:
        KeyError: the contract registers no code `code`.
    """
    rule = code_rules()[code]
    body: dict[str, Any] = {
        "type": TYPE_BASE + code,
        "title": code.replace("_", " ").capitalize(),
        "status": rule.status,
    }
    if detail is not None:
        body["detail"] = detail
    body["code"] = code
    body["action"] = rule.action
    if rule.action == "retry":
        body["retry_after"] = DEFAULT_RETRY_AFTER_SECONDS if retry_after is None else retry_after
    if cause is not None:
        body["cause"] = cause
    if params:
        body["params"] = dict(params)
    if current is not None:
        body["current"] = current
    if pointer is not None:
        body["pointer"] = pointer
    if parameter is not None:
        body["parameter"] = parameter
    if alternatives:
        body["alternatives"] = [dict(alternative) for alternative in alternatives]
    if next_requests:
        body["next"] = [check_next_request(request) for request in next_requests]
    body["trace_id"] = get_trace_id()
    return body


def problem_response(
    code: str,
    *,
    detail: str | None = None,
    retry_after: int | None = None,
    pointer: str | None = None,
    parameter: str | None = None,
    cause: str | None = None,
    params: Mapping[str, Any] | None = None,
    current: str | None = None,
    next_requests: Sequence[Mapping[str, Any]] | None = None,
    alternatives: Sequence[Mapping[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """The `application/problem+json` response for `code` (`problem_body`), `no-store`, with
    `Retry-After` on a retryable problem.

    Raises:
        KeyError: the contract registers no code `code`.
    """
    body = problem_body(
        code,
        detail=detail,
        retry_after=retry_after,
        pointer=pointer,
        parameter=parameter,
        cause=cause,
        params=params,
        current=current,
        next_requests=next_requests,
        alternatives=alternatives,
    )
    out = {"Cache-Control": CacheClass.NO_STORE.cache_control, **(headers or {})}
    if "retry_after" in body:
        out["Retry-After"] = str(body["retry_after"])
    return Response(
        json.dumps(body, ensure_ascii=False).encode(),
        status_code=body["status"],
        media_type=PROBLEM_JSON,
        headers=out,
    )


def include_routes(app: FastAPI, router: APIRouter) -> None:
    """Include `router` in `app` and record its routes in `app.state.offered_routes`, which the
    `Allow` header of a 405 and the public read paths (`mount.public_read_paths`) read.

    FastAPI includes a router as one entry that does not list the router's routes, in `app` and
    in a router alike, so the routes recorded are those of `router` and of every router it
    includes.

    Raises:
        ValueError: a router `router` includes has a prefix, which its routes' paths lack, or a
            route declares its body as a model outside a `CheckedBodyRoute`, so FastAPI would parse
            text the store cannot hold.
    """
    routes = tuple(_leaf_routes(router.routes))
    for route in routes:
        if getattr(route, "body_field", None) and not isinstance(route, CheckedBodyRoute):
            raise ValueError(f"{route} parses its body outside json_body and CheckedBodyRoute")
    app.include_router(router)
    app.state.offered_routes = (*getattr(app.state, "offered_routes", ()), *routes)


def _leaf_routes(routes: Sequence[BaseRoute]) -> Iterator[BaseRoute]:
    """Every route in `routes`, with an included router replaced by the routes it contains."""
    for route in routes:
        included = getattr(route, "original_router", None)
        if included is None:
            yield route
            continue
        context = getattr(route, "include_context", None)
        if context is not None and context.prefix:
            raise ValueError("a router included with a prefix is not recorded by its paths")
        yield from _leaf_routes(included.routes)


def _allowed_methods(request: Request) -> str:
    """Every method a route recorded by `include_routes` offers on the request's path, and `HEAD`
    beside `GET`."""
    methods: set[str] = set()
    for route in getattr(request.app.state, "offered_routes", ()):
        if isinstance(route, Route) and route.methods:
            match, _ = route.matches(request.scope)
            if match is not Match.NONE:
                methods |= route.methods
    if "GET" in methods:
        methods.add("HEAD")
    return ", ".join(sorted(methods))


def _log_cause(problem: ProblemError) -> None:
    """Log what a server error was raised over, which its response does not say, `from None`
    included. The types and the place alone: a message can quote a question."""
    causes: list[BaseException] = []
    cause = problem.__cause__ or problem.__context__
    while cause is not None and cause not in causes:
        causes.append(cause)
        cause = cause.__cause__ or cause.__context__
    if not causes or code_rules()[problem.code].status < 500:
        return
    raised = traceback.extract_tb(causes[-1].__traceback__)
    logger.warning(
        "v2_server_error code=%s cause=%s at=%s",
        problem.code,
        " < ".join(map(safe_diagnostics, causes)),
        f"{raised[-1].filename}:{raised[-1].lineno}" if raised else "unknown",
    )


async def _on_problem(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ProblemError)
    _log_cause(exc)
    return problem_response(
        exc.code,
        detail=exc.detail,
        retry_after=exc.retry_after,
        pointer=exc.pointer,
        parameter=exc.parameter,
        cause=exc.cause,
        params=exc.params,
        current=exc.current,
        next_requests=exc.next_requests,
        alternatives=exc.alternatives,
        headers={**_rate_headers(request), **(exc.headers or {})},
    )


async def _on_pool_timeout(request: Request, exc: Exception) -> Response:
    return problem_response(
        "service_unavailable",
        detail="The request ran out of time."
        if isinstance(exc, TimeoutError)
        else "The store had no free connection.",
        headers=_rate_headers(request),
    )


async def _on_timeout(request: Request, exc: Exception) -> Response:
    """Answer a wait that ended, such as a share write blocked by another's row lock. The log has
    the line of this package that waited, since the error itself is a library's."""
    raised = traceback.extract_tb(exc.__traceback__)
    at = next((line for line in reversed(raised) if "/dfo_apis/" in line.filename), raised[-1])
    logger.warning("v2_timed_out at=%s:%s", at.filename, at.lineno)
    return problem_response(
        "service_unavailable",
        detail="The request ran out of time.",
        headers=_rate_headers(request),
    )


async def _on_disconnect(_request: Request, _exc: Exception) -> Response:
    """End a request whose caller left before its body arrived. Nobody reads the answer, and its
    status keeps the request line from counting a server error."""
    return problem_response("request_invalid", detail="The body did not arrive.")


async def _on_store_error(request: Request, exc: Exception) -> Response:
    from dfo_apis.stores.database.connection import store_is_unavailable

    if not store_is_unavailable(exc):
        # Answered and logged as any other exception (`_on_unhandled`).
        raise exc
    # The class and SQLSTATE alone: a driver's message can quote the statement.
    logger.warning("v2_store_unavailable error=%s", safe_diagnostics(exc))
    return problem_response(
        "service_unavailable",
        detail="The store could not be read.",
        headers=_rate_headers(request),
    )


async def _on_http(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, StarletteHTTPException)
    if exc.status_code == 404:
        return problem_response("not_found")
    if exc.status_code == 405:
        return problem_response("method_not_allowed", headers={"Allow": _allowed_methods(request)})
    if exc.status_code < 500:
        return problem_response("request_invalid")
    return problem_response("internal_error")


def _located(loc: Sequence[int | str]) -> tuple[str | None, str | None]:
    """The `pointer` and the `parameter` naming the field a FastAPI error location names.

    The leading part says where the field is. A body field is named by `pointer`, its JSON
    Pointer, so `("body", "definition", "rows")` is `/definition/rows`. Any other field, a
    query parameter or a header, is named by `parameter`, so `("query", "limit")` and
    `("query", "id", 0)` are `limit` and `id`. A location with no field, such as a body that
    is not JSON, names neither.
    """
    if not loc[1:]:
        return None, None
    if loc[0] != "body":
        return None, str(loc[1])
    path = [str(part).replace("~", "~0").replace("/", "~1") for part in loc[1:]]
    return "".join(f"/{part}" for part in path), None


async def _on_validation(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RequestValidationError)
    errors = exc.errors()
    pointer, parameter = _located(errors[0]["loc"]) if errors else (None, None)
    return problem_response(
        "request_invalid",
        pointer=pointer,
        parameter=parameter,
        headers=_rate_headers(request),
    )


async def _on_unhandled(request: Request, _exc: Exception) -> Response:
    return problem_response("internal_error", headers=_rate_headers(request))


def install_problem_handlers(app: FastAPI) -> None:
    """Answer every failure of a request `app` serves with a `/v2` problem: a raised
    `ProblemError` as its code, a routing 404 as `not_found`, a method the path does not offer
    as `method_not_allowed` with `Allow`, a malformed request as `request_invalid`, a
    store that could not answer (`connection.store_is_unavailable`) and a wait that ended
    (`TimeoutError`) as `service_unavailable`, a caller that left as `request_invalid`, and any
    other exception as `internal_error`."""
    # Imported here: the search surface sends problems without loading the store packages.
    import pg8000.exceptions

    from dfo_apis.stores.database.errors import DatasetStoreConnectionError, PoolTimeoutError

    app.add_exception_handler(ProblemError, _on_problem)
    app.add_exception_handler(PoolTimeoutError, _on_pool_timeout)
    app.add_exception_handler(TimeoutError, _on_timeout)
    app.add_exception_handler(ClientDisconnect, _on_disconnect)
    app.add_exception_handler(DatasetStoreConnectionError, _on_store_error)
    app.add_exception_handler(pg8000.exceptions.Error, _on_store_error)
    app.add_exception_handler(StarletteHTTPException, _on_http)
    app.add_exception_handler(RequestValidationError, _on_validation)
    app.add_exception_handler(Exception, _on_unhandled)
