"""The engine's call to the fine-tuned query parser service: `parse`.

The service reads a raw query into the parser contract's `Target`. `parse` POSTs
``{"query", "year"}`` to ``{Settings.parser_service_url}/parse`` and returns the body's
``target`` with the model, route and time the service reports. One `asyncio.timeout` at
`Settings.parser_service_timeout_s`, or the caller's shorter `ceiling_s`, bounds the call.
The client makes one attempt: the service retries a failed fast-model reading on its full
model itself, and the caller falls back to Gemini on any failure. Every failure leaves as
`ParserUnavailable`, whose `kind` names it. A reply from a model other than
`Settings.parser_service_model` fails as ``model_mismatch``, so a cache keyed on that model id
never holds another model's reading.

A process-local circuit breaker (`BREAKER`, `ParserBreaker`) opens after
`Settings.parser_breaker_failures` consecutive calls that say the service is unhealthy, and
for `Settings.parser_breaker_open_s` every call fails as ``breaker_open`` without a request.
Then one call probes the service: its success closes the breaker, its failure opens it
again.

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
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import httpx
from pydantic import ValidationError

from dfo_apis.search.runtime.clients.loop_local import LoopLocal
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.platform.cloud_run_auth import (
    TOKEN_HEADER,
    CloudRunAuthError,
    IdTokenMinter,
    id_token_minter,
)

PARSE_PATH = "/parse"

type ParserErrorKind = Literal[
    "timeout",
    "connection",
    "server",
    "unparsable",
    "too_long",
    "auth",
    "rejected",
    "invalid_response",
    "model_mismatch",
    "breaker_open",
]

# The failures that say the service is unhealthy, which count toward opening the breaker.
# A 422 or another refusal of one query says the service answered.
_UNHEALTHY: frozenset[ParserErrorKind] = frozenset(
    {"timeout", "connection", "server", "auth", "invalid_response", "model_mismatch"}
)

_REFUSED_STATUSES = frozenset({401, 403})

_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=32, keepalive_expiry=30.0)


class ParserUnavailable(Exception):
    """A parser call that returned no usable reading.

    `status` is the HTTP status of the failed response, None when none came back. `kind`
    names the failure for logs: ``timeout``, ``connection``, ``server`` (a 5xx),
    ``unparsable`` and ``too_long`` (a 422 for a reading that did not parse, or for a query
    past the service's token limit), ``auth`` (no ID token could be had, or a 401 or 403),
    ``rejected`` (any other status), ``invalid_response`` (a 200 whose body has no valid
    ``target``), ``model_mismatch`` (a reply from a model other than
    `Settings.parser_service_model`) or ``breaker_open`` (no call made, `ParserBreaker`).
    """

    def __init__(self, kind: ParserErrorKind, *, status: int | None = None) -> None:
        super().__init__(f"parser {kind}" if status is None else f"parser {kind} ({status})")
        self.kind: ParserErrorKind = kind
        self.status = status


class ParserBreaker:
    """Consecutive-failure breaker over parser calls, safe across threads and tasks.

    `enter` admits a call or raises `ParserUnavailable("breaker_open")`, and returns whether
    the call is the probe of an open breaker whose open time has passed. `leave` records
    the call's outcome: True for a call the service answered, False for a failure that says
    it is unhealthy, None for a call abandoned by cancellation, which counts as neither.
    `admits` says whether a call would be admitted now, without claiming the probe. The
    thresholds are read from `Settings` on each call.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._open_until: float | None = None
        self._probing = False

    def admits(self) -> bool:
        with self._lock:
            return self._open_until is None or (
                not self._probing and self._clock() >= self._open_until
            )

    def enter(self) -> bool:
        with self._lock:
            if self._open_until is None:
                return False
            if self._probing or self._clock() < self._open_until:
                raise ParserUnavailable("breaker_open")
            self._probing = True
            return True

    def leave(self, ok: bool | None, *, probe: bool) -> None:
        with self._lock:
            if probe:
                self._probing = False
                if ok is True:
                    self._open_until = None
                    self._failures = 0
                elif ok is False:
                    self._open_until = self._clock() + settings().parser_breaker_open_s
                return
            if self._open_until is not None or ok is None:
                return
            if ok:
                self._failures = 0
                return
            self._failures += 1
            if self._failures >= settings().parser_breaker_failures:
                self._failures = 0
                self._open_until = self._clock() + settings().parser_breaker_open_s


BREAKER = ParserBreaker()


@dataclass(frozen=True, slots=True)
class ParserReply:
    """The service's reading of one query (`target`), the model pair that served it
    (`model`), the model of the pair that answered (`route`, ``fast`` or ``full``) and the
    service's own time in milliseconds (`service_ms`)."""

    target: Target
    model: str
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
    breaker: ParserBreaker | None = None,
) -> ParserReply:
    """Read `query`, asked in `year`, with the parser service.

    Args:
        query: The query as the user wrote it.
        year: The current year, which the service's prompt states.
        ceiling_s: Seconds the call may take, when shorter than
            `Settings.parser_service_timeout_s`.
        client: The client to send through, the running loop's shared one when None.
        minter: The ID token minter for an ``https`` URL, the process's one when None.
        breaker: The breaker the call goes through, the process's `BREAKER` when None.

    Returns:
        The service's reading of `query`.

    Raises:
        ParserUnavailable: The breaker is open, or the call failed, timed out or returned
            no reading from the configured model.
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
    gate = breaker if breaker is not None else BREAKER
    probe = gate.enter()
    # Stays None for a cancelled call, which counts as neither outcome.
    ok: bool | None = None
    try:
        reply = await _call(
            sender,
            httpx.URL(f"{base}{PARSE_PATH}"),
            {"query": query, "year": year},
            timeout_s=timeout_s,
            minter=minter or id_token_minter(),
        )
    except ParserUnavailable as exc:
        ok = exc.kind not in _UNHEALTHY
        raise
    else:
        ok = True
        return reply
    finally:
        gate.leave(ok, probe=probe)


async def _call(
    client: httpx.AsyncClient,
    url: httpx.URL,
    body: dict[str, object],
    *,
    timeout_s: float,
    minter: IdTokenMinter,
) -> ParserReply:
    """POST `body` to `url` once within `timeout_s` and read the reply (`_reply`).

    Raises:
        ParserUnavailable: The call failed, timed out or returned no usable reading.
    """
    try:
        async with asyncio.timeout(max(timeout_s, 0.0)):
            headers = await _auth_headers(url, minter=minter)
            response = await client.post(url, json=body, headers=headers)
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ParserUnavailable("timeout") from exc
    except httpx.TransportError as exc:
        raise ParserUnavailable("connection") from exc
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


def _reply(response: httpx.Response) -> ParserReply:
    """The reading in `response`.

    Raises:
        ParserUnavailable: A 422 (``too_long`` when the body says so, else
            ``unparsable``), a 401 or 403 (``auth``), a 5xx (``server``), another status but
            200 (``rejected``), a 200 whose body is not JSON with a valid ``target``
            (``invalid_response``), or one from another model (``model_mismatch``).
    """
    status = response.status_code
    if status == 422:
        raise ParserUnavailable(_refusal_kind(response), status=422)
    if status in _REFUSED_STATUSES:
        raise ParserUnavailable("auth", status=status)
    if status >= 500:
        raise ParserUnavailable("server", status=status)
    if status != 200:
        raise ParserUnavailable("rejected", status=status)
    try:
        body = response.json()
    except json.JSONDecodeError as exc:
        raise ParserUnavailable("invalid_response", status=200) from exc
    if not isinstance(body, dict):
        raise ParserUnavailable("invalid_response", status=200)
    model = body.get("model")
    if model != settings().parser_service_model:
        raise ParserUnavailable("model_mismatch", status=200)
    try:
        target = Target.model_validate(body.get("target"))
    except ValidationError as exc:
        raise ParserUnavailable("invalid_response", status=200) from exc
    ms = body.get("ms")
    total = ms.get("total") if isinstance(ms, dict) else None
    return ParserReply(
        target=target,
        model=model,
        route=str(body.get("route", "")),
        service_ms=float(total) if isinstance(total, int | float) else 0.0,
    )


def _refusal_kind(response: httpx.Response) -> ParserErrorKind:
    """``too_long`` for a 422 whose body names a query past the token limit, else
    ``unparsable``."""
    try:
        body = response.json()
    except json.JSONDecodeError:
        return "unparsable"
    if isinstance(body, dict) and body.get("error") == "too_long":
        return "too_long"
    return "unparsable"
