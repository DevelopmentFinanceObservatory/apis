"""The engine's one-attempt call to the fine-tuned query parser service.

The service retries on its full model itself, and the caller falls back to Gemini on any
`ParserUnavailable`. A reply from another model is refused, so a cache keyed on the model id never
has another model's reading. A process-local circuit breaker counts failures that show the service
is unhealthy.

An `https` URL is a Cloud Run service that needs a Google ID token.
"""

from __future__ import annotations

import asyncio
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
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

PARSE_PATH = "/parse"

type ParserErrorKind = Literal[
    "timeout",
    "connection",
    "server",
    "overloaded",
    "unparsable",
    "too_long",
    "auth",
    "rejected",
    "invalid_response",
    "model_mismatch",
    "deadline_cut",
    "breaker_open",
]

# What each failure says about the service: False counts towards opening the breaker, True resets
# the count, None is neither.
_HEALTH: dict[ParserErrorKind, bool | None] = {
    "timeout": False,
    "connection": False,
    "server": False,
    "overloaded": False,
    "auth": False,
    "invalid_response": False,
    "model_mismatch": False,
    "unparsable": True,
    "too_long": True,
    "rejected": True,
    "deadline_cut": None,
    "breaker_open": None,
}


def may_read_later(reason: str) -> bool:
    """Whether `reason` says nothing about the query, so a later call may read it."""
    return reason in _HEALTH and _HEALTH[reason] is not True


_REFUSED_STATUSES = frozenset({401, 403})

_LIMITS = httpx.Limits(max_connections=32, max_keepalive_connections=32, keepalive_expiry=30.0)


class ParserUnavailable(Exception):
    """A parser call that returned no usable reading. `status` is None when no response came back."""

    def __init__(self, kind: ParserErrorKind, *, status: int | None = None) -> None:
        super().__init__(f"parser {kind}" if status is None else f"parser {kind} ({status})")
        self.kind: ParserErrorKind = kind
        self.status = status


class ParserBreaker:
    """Consecutive-failure breaker, safe across threads and tasks.

    `leave` takes None for a cancelled call, which counts neither way. `admits` does not claim the
    probe.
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
    target: Target
    model: str
    route: str
    service_ms: float


_clients: LoopLocal[httpx.AsyncClient] = LoopLocal()


def _client() -> httpx.AsyncClient:
    """No client timeout: httpx's default would cut reads at 5 s, and `parse` bounds the call."""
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
    """Read `query` with the parser service.

    Args:
        ceiling_s: seconds left in the caller's budget. A cut by it does not count towards the breaker.

    Raises:
        ParserUnavailable: breaker open, or no reading from the configured model.
        ValueError: `Settings.parser_service_url` is empty.
    """
    config = settings()
    base = config.parser_service_url.rstrip("/")
    if not base:
        raise ValueError("SEARCH_PARSER_SERVICE_URL is not set")
    timeout_s = config.parser_service_timeout_s
    timeout_kind: ParserErrorKind = "timeout"
    if ceiling_s is not None and ceiling_s < timeout_s:
        timeout_s, timeout_kind = ceiling_s, "deadline_cut"
    if timeout_s <= 0:
        raise ParserUnavailable("deadline_cut")
    sender = client if client is not None else _client()
    gate = breaker if breaker is not None else BREAKER
    probe = gate.enter()
    ok: bool | None = None
    try:
        reply = await _call(
            sender,
            httpx.URL(f"{base}{PARSE_PATH}"),
            {"query": query, "year": year},
            timeout_s=timeout_s,
            timeout_kind=timeout_kind,
            minter=minter or id_token_minter(),
        )
    except ParserUnavailable as exc:
        ok = _HEALTH[exc.kind]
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
    timeout_kind: ParserErrorKind,
    minter: IdTokenMinter,
) -> ParserReply:
    """POST `body` once within `timeout_s`; a cut fails as `timeout_kind`."""
    try:
        async with asyncio.timeout(timeout_s):
            headers = await _auth_headers(url, minter=minter)
            response = await client.post(
                url, json=body, headers={**headers, **outbound_trace_headers()}
            )
    except TimeoutError as exc:
        raise ParserUnavailable(timeout_kind) from exc
    except httpx.TimeoutException as exc:
        raise ParserUnavailable("timeout") from exc
    except httpx.DecodingError as exc:
        raise ParserUnavailable("invalid_response") from exc
    except httpx.RequestError as exc:
        raise ParserUnavailable("connection") from exc
    return _reply(response)


async def _auth_headers(url: httpx.URL, *, minter: IdTokenMinter) -> dict[str, str]:
    """The ID token header, none over plain `http`. Minting blocks on HTTP, so it runs in a thread."""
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
    status = response.status_code
    if status == 422:
        raise ParserUnavailable(_refusal_kind(_json(response)), status=422)
    if status in _REFUSED_STATUSES:
        raise ParserUnavailable("auth", status=status)
    if status == 429:
        raise ParserUnavailable("overloaded", status=status)
    if status >= 500:
        raise ParserUnavailable("server", status=status)
    if status != 200:
        raise ParserUnavailable("rejected", status=status)
    body = _json(response)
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


def _json(response: httpx.Response) -> object:
    try:
        return response.json()
    except ValueError as exc:
        raise ParserUnavailable("invalid_response", status=response.status_code) from exc


def _refusal_kind(body: object) -> ParserErrorKind:
    if isinstance(body, dict) and body.get("error") == "too_long":
        return "too_long"
    return "unparsable"
