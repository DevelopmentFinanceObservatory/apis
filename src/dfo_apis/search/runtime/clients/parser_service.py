"""The engine's call to the fine-tuned query parser service: `parse`.

The service reads a raw query into a parsed-door request body. `parse` POSTs
``{"query", "year"}`` to ``{Settings.parser_service_url}/parse`` and returns the body's
``parsed`` request with the route and time the service reports. One `asyncio.timeout` at
`Settings.parser_service_timeout_s`, or the caller's shorter `ceiling_s`, bounds the whole
call, its one retry included. The retry goes to a connection that failed without timing out
and to a 5xx, which fail in milliseconds. Every failure leaves as `ParserUnavailable`, whose
`kind` names it: a 422 is ``unparsable``, the model's output that did not parse or validate.

An ``https`` URL is a deployed Cloud Run service, which admits only callers with
``roles/run.invoker``: each call sends a Google ID token for the URL's origin in
``X-Serverless-Authorization``, from the process's one `cloud_run_auth.IdTokenMinter`, which
caches it until shortly before it expires. Minting counts inside the timeout. A token that
cannot be had, or a 401 or 403, fails as ``auth``. A plain ``http`` URL, a local service,
gets no header.

The client keeps one connection pool per event loop (`loop_local.LoopLocal`), since a pooled
connection belongs to the loop that opened it.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Literal

import httpx

from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.platform.cloud_run_auth import (
    TOKEN_HEADER,
    CloudRunAuthError,
    IdTokenMinter,
    id_token_minter,
)

logger = logging.getLogger(__name__)

PARSE_PATH = "/parse"

type ParserErrorKind = Literal[
    "timeout", "connection", "server", "unparsable", "auth", "rejected", "invalid_response"
]

_REFUSED_STATUSES = frozenset({401, 403})

_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=32, keepalive_expiry=30.0)


class ParserUnavailable(Exception):
    """A parser call that returned no usable request.

    `status` is the HTTP status of the failed response, None when none came back. `kind`
    names the failure for logs: ``timeout``, ``connection``, ``server`` (a 5xx after its
    retry), ``unparsable`` (422), ``auth`` (no ID token could be had, or a 401 or 403),
    ``rejected`` (any other status) or ``invalid_response`` (a 200 whose body has no
    ``parsed`` object).
    """

    def __init__(self, kind: ParserErrorKind, *, status: int | None = None) -> None:
        super().__init__(f"parser {kind}" if status is None else f"parser {kind} ({status})")
        self.kind: ParserErrorKind = kind
        self.status = status


@dataclass(frozen=True, slots=True)
class ParserReply:
    """The service's reading of one query: the parsed-door request body (`parsed`), the
    model that served it (`route`, ``fast`` or ``full``) and the service's own time in
    milliseconds (`service_ms`)."""

    parsed: dict[str, object]
    route: str
    service_ms: float


_clients: LoopLocal[httpx.AsyncClient] = LoopLocal()


def _client() -> httpx.AsyncClient:
    """The running loop's client. It sets no timeout of its own, so `parse`'s
    `asyncio.timeout` is the only bound (httpx's default would cut every read at 5 s)."""
    return _clients.get(lambda: httpx.AsyncClient(limits=_LIMITS, timeout=None))


async def parse(
    query: str,
    *,
    year: int,
    ceiling_s: float | None = None,
    client: httpx.AsyncClient | None = None,
    minter: IdTokenMinter | None = None,
) -> ParserReply:
    """Read `query`, asked in `year`, with the parser service.

    Args:
        query: The query as the user wrote it.
        year: The current year, which the service's prompt states.
        ceiling_s: Seconds the call may take, when shorter than
            `Settings.parser_service_timeout_s`.
        client: The client to send through, the running loop's shared one when None.
        minter: The ID token minter for an ``https`` URL, the process's one when None.

    Returns:
        The service's reading of `query`.

    Raises:
        ParserUnavailable: The call failed, timed out or returned no request.
        ValueError: `Settings.parser_service_url` is empty.
    """
    config = settings()
    base = config.parser_service_url.rstrip("/")
    if not base:
        raise ValueError("SEARCH_PARSER_SERVICE_URL is not set")
    timeout_s = config.parser_service_timeout_s
    if ceiling_s is not None:
        timeout_s = min(timeout_s, ceiling_s)
    sender = client if client is not None else _client()
    url = httpx.URL(f"{base}{PARSE_PATH}")
    try:
        async with asyncio.timeout(max(timeout_s, 0.0)):
            headers = await _auth_headers(url, minter=minter or id_token_minter())
            response = await _post_once_retried(
                sender, url, {"query": query, "year": year}, headers=headers
            )
    except TimeoutError as exc:
        raise ParserUnavailable("timeout") from exc
    return _reply(response)


async def _auth_headers(url: httpx.URL, *, minter: IdTokenMinter) -> dict[str, str]:
    """The Cloud Run ID token header a request to `url` needs: none over plain ``http``,
    else a token whose audience is the URL's origin. A cached token is read without leaving
    the loop. Minting blocks on HTTP, so it runs in a thread.

    Raises:
        ParserUnavailable: No token could be had (``auth``).
    """
    if url.scheme != "https":
        return {}
    port = f":{url.port}" if url.port is not None else ""
    origin = f"https://{url.host}{port}"
    token = minter.fresh(origin)
    if token is None:
        try:
            token = await asyncio.to_thread(
                minter.token, origin, request=httpx.Request("POST", url)
            )
        except CloudRunAuthError as exc:
            raise ParserUnavailable("auth") from exc
    return {TOKEN_HEADER: f"Bearer {token}"}


async def _post_once_retried(
    client: httpx.AsyncClient, url: httpx.URL, body: dict[str, object], *, headers: dict[str, str]
) -> httpx.Response:
    """POST `body` to `url`, once more after a failed connection or a 5xx.

    Raises:
        ParserUnavailable: The connection failed twice (``connection``), or the second
            response was a 5xx too (``server``).
    """
    for attempt in (1, 2):
        try:
            response = await client.post(url, json=body, headers=headers)
        except httpx.ConnectError as exc:
            if attempt == 2:
                raise ParserUnavailable("connection") from exc
            logger.info("parser service: connection failed, retrying once")
            continue
        except httpx.TimeoutException as exc:
            raise TimeoutError from exc
        except httpx.TransportError as exc:
            raise ParserUnavailable("connection") from exc
        if response.status_code < 500:
            return response
        if attempt == 2:
            raise ParserUnavailable("server", status=response.status_code)
        logger.info("parser service: %d, retrying once", response.status_code)
    raise AssertionError("unreachable")


def _reply(response: httpx.Response) -> ParserReply:
    """The reading in a final `response`.

    Raises:
        ParserUnavailable: A 422 (``unparsable``), a 401 or 403 (``auth``), another
            status but 200 (``rejected``),
            or a 200 whose body is not JSON with a ``parsed`` object (``invalid_response``).
    """
    if response.status_code == 422:
        raise ParserUnavailable("unparsable", status=422)
    if response.status_code in _REFUSED_STATUSES:
        raise ParserUnavailable("auth", status=response.status_code)
    if response.status_code != 200:
        raise ParserUnavailable("rejected", status=response.status_code)
    try:
        body = response.json()
    except json.JSONDecodeError as exc:
        raise ParserUnavailable("invalid_response", status=200) from exc
    parsed = body.get("parsed") if isinstance(body, dict) else None
    if not isinstance(parsed, dict):
        raise ParserUnavailable("invalid_response", status=200)
    ms = body.get("ms")
    total = ms.get("total") if isinstance(ms, dict) else None
    return ParserReply(
        parsed=parsed,
        route=str(body.get("route", "")),
        service_ms=float(total) if isinstance(total, int | float) else 0.0,
    )
