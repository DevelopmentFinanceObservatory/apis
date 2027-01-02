from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from functools import partial
from time import perf_counter
from typing import Final, Literal

import httpx

from dfo_data_tools.datacommons.graph.errors import (
    CapErrorFactory,
    GraphDeadlineExceededError,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.datacommons.graph.read_tally import note_answered, note_sent
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.request_metrics import timed_read
from dfo_data_tools.platform.telemetry.timings import count
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

logger = logging.getLogger(__name__)


_TOKEN_HEADER = "x-graph-token"


# Timed with `perf_counter`, a clock kept apart from the `time.monotonic` deadlines.
_SENT_AT = "dfo_sent_at"


_TALLIED = "dfo_read_tally"


NODE_PATH: Final[str] = "/v2/node"


_TIMED_PATHS: Final = frozenset({NODE_PATH, "/v2/observation", "/v2/resolve"})
"""Paths the request metrics name; any other is timed as `other`."""


DEADLINE_EXCEEDED_DETAIL = "the graph read exceeded its absolute caller deadline"


_ERROR_BODY_SNIPPET_BYTES = 4096


_FRONT_DOOR_REFUSAL_PAGE_MARKER = "<title>403</title>403 Forbidden"


# Fixed backoffs make waits deterministic.
RETRY_BACKOFF_SECONDS: Final[tuple[float, ...]] = (0.5, 2.0)


SLOW_RESPONSE_SECONDS: Final[float] = 2.0


def is_front_door_refusal(*, status: int, content_type: str | None, body: str) -> bool:
    """Whether a response is the UN front door's refusal: a 403 with the Cloud Armor HTML page.

    A 403 in any other shape comes from somewhere else and is an upstream error.
    """
    return (
        status == 403
        and (content_type or "").startswith("text/html")
        and _FRONT_DOOR_REFUSAL_PAGE_MARKER in body
    )


def _retry_after_seconds(header: str | None) -> float | None:
    if header is None:
        return None
    try:
        seconds = float(header.strip())
    except ValueError:
        return None
    return seconds if 0 <= seconds < float("inf") else None


class FrontDoorRefused(Exception):
    """The front door refused a request.

    `post` sets it as the `__cause__` of its `GraphReadError`, which adapters test for.
    """


def _continue_trace(request: httpx.Request) -> None:
    request.headers.update(outbound_trace_headers())


def _count_request(request: httpx.Request) -> None:
    count("graph_requests")
    request.extensions[_TALLIED] = note_sent()
    request.extensions[_SENT_AT] = perf_counter()


def _log_response(response: httpx.Response) -> None:
    request = response.request
    elapsed_ms = (perf_counter() - request.extensions[_SENT_AT]) * 1000
    if (tallied := request.extensions.get(_TALLIED)) is not None:
        note_answered(tallied, elapsed_ms)
    threshold_ms = SLOW_RESPONSE_SECONDS * 1000
    if elapsed_ms > threshold_ms:
        logger.warning(
            "graph %s %s answered %d in %.0f ms, past the %.0f ms slow-response threshold",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            threshold_ms,
        )
    else:
        logger.debug(
            "graph %s %s answered %d in %.0f ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )


class GraphTransport:
    """The one `httpx.Client` of a `GraphClient`, with its retry, deadline and byte-cap rules."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None,
        un_system: bool = False,
        timeout: float,
        transport: httpx.BaseTransport | None,
        user_agent: str | None,
        max_attempts: int,
        pool_slots: int,
        duplicate_lone_node_reads: bool,
        read_error_cls: ReadErrorFactory,
        deadline_error_cls: ReadErrorFactory,
        cap_error_cls: CapErrorFactory,
    ) -> None:
        _base = base_url.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if user_agent:
            headers["User-Agent"] = user_agent
        if token:
            headers[_TOKEN_HEADER] = token

        self._client = httpx.Client(
            base_url=_base,
            headers=headers,
            auth=cloud_run_auth(),
            timeout=timeout,
            transport=transport,
            limits=httpx.Limits(
                max_connections=pool_slots * 6,
                max_keepalive_connections=pool_slots * 2,
            ),
            event_hooks={
                "request": [_count_request, _continue_trace],
                "response": [_log_response],
            },
        )
        self._origin = "un" if un_system else ""
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._duplicate_lone_node_reads = duplicate_lone_node_reads
        self._read_error_cls = read_error_cls
        self._deadline_error_cls = deadline_error_cls
        self._cap_error_cls = cap_error_cls

    def close(self) -> None:
        """Safe to call more than once."""
        self._client.close()

    def source_key(self) -> str:
        return str(self._client.base_url)

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        """POST, retrying 5xx responses and transport errors.

        An absolute monotonic `deadline` bounds each timeout and retry wait. A timeout the deadline
        bound raises the deadline error, any other stays retryable.
        """
        return self.request("POST", path, payload=payload, deadline=deadline)

    def post_node(
        self, payload: dict, *, deadline: float | None, max_bytes: int | None = None
    ) -> dict | None:
        """POST a `/v2/node` read, returning `None` when the front door refuses it."""
        return self.post_node_counted(payload, deadline=deadline, max_bytes=max_bytes)[0]

    def post_node_counted(
        self,
        payload: dict,
        *,
        deadline: float | None,
        max_bytes: int | None,
        already_read: int = 0,
    ) -> tuple[dict | None, int]:
        """`post_node` with its decoded byte count. Pages of one read share one `max_bytes` cap."""
        if max_bytes is not None:
            try:
                return self.request_capped(
                    "POST",
                    NODE_PATH,
                    payload=payload,
                    max_bytes=max_bytes,
                    already_read=already_read,
                    deadline=deadline,
                    front_door_refusals=True,
                )
            except FrontDoorRefused:
                return None, 0
        try:
            return self.post(NODE_PATH, payload, deadline=deadline), 0
        except GraphReadError as exc:
            if isinstance(exc.__cause__, FrontDoorRefused):
                return None, 0
            raise

    def read_refused_halves(
        self, dcids: Sequence[str], read: Callable[[Sequence[str]], dict]
    ) -> dict:
        """Read `dcids` as two halves after a front-door refusal. One dcid refused raises."""
        if len(dcids) == 1:
            raise self._read_error_cls(
                f"graph front door refused a /v2/node read naming {dcids[0]!r}",
                upstream_status=403,
            ) from FrontDoorRefused(NODE_PATH)
        mid = len(dcids) // 2
        return {**read(dcids[:mid]), **read(dcids[mid:])}

    def post_capped_bytes(
        self, path: str, payload: dict, *, max_bytes: int | None, deadline: float | None = None
    ) -> dict:
        """Stream the body and raise the cap error once it exceeds `max_bytes`.

        The streamed path makes one attempt.
        """
        if max_bytes is None:
            return self.post(path, payload, deadline=deadline)
        body, _ = self.request_capped(
            "POST", path, payload=payload, max_bytes=max_bytes, deadline=deadline
        )
        return body

    def request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> dict:
        """Send one request with `post`'s retry and deadline rules.

        A doubled read whose answer has a `nextToken` is read again as given, within the same
        `max_attempts`, and that answer stands.
        """
        return self._timed(
            path,
            deadline,
            lambda end: self._request(
                method,
                path,
                payload=payload,
                params=params,
                deadline=end,
                front_door_refusals=front_door_refusals,
            ),
        )

    def _timed[T](self, path: str, deadline: float | None, read: Callable[[float | None], T]) -> T:
        endpoint = self._origin + path if path in _TIMED_PATHS else "other"
        with timed_read(endpoint, cut_by=GraphDeadlineExceededError):
            return read(bounded_deadline(deadline))

    def _request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> dict:
        sent = self._sent(path, payload)
        attempt = 0
        while True:
            attempt += 1
            request_timeout: float | None = None
            deadline_bound_attempt = False
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise self._deadline_error_cls(DEADLINE_EXCEEDED_DETAIL)
                request_timeout = min(self._timeout, remaining)
                deadline_bound_attempt = remaining <= self._timeout
            try:
                send = (
                    partial(self._client.post, path, json=sent)
                    if method == "POST"
                    else partial(self._client.get, path, params=params)
                )
                response = send() if request_timeout is None else send(timeout=request_timeout)
            except httpx.TimeoutException as exc:
                if deadline is not None and (
                    deadline_bound_attempt or time.monotonic() >= deadline
                ):
                    raise self._deadline_error_cls(
                        f"{DEADLINE_EXCEEDED_DETAIL} calling {path!r}: {exc}"
                    ) from exc
                if self._await_retry(attempt, deadline):
                    continue
                raise self._read_error_cls(
                    f"graph transport error calling {path!r}: {exc}"
                ) from exc
            except httpx.RequestError as exc:
                if self._await_retry(attempt, deadline):
                    continue
                raise self._read_error_cls(
                    f"graph transport error calling {path!r}: {exc}"
                ) from exc
            if not response.is_success:
                if 500 <= response.status_code < 600 and self._await_retry(attempt, deadline):
                    continue
                refused = is_front_door_refusal(
                    status=response.status_code,
                    content_type=response.headers.get("content-type"),
                    body=response.text,
                )
                if refused and front_door_refusals:
                    raise FrontDoorRefused(path)
                error = self._read_error_cls(
                    f"graph returned HTTP {response.status_code} for {path!r}",
                    upstream_status=response.status_code,
                )
                if isinstance(error, GraphReadError):
                    error.retry_after = _retry_after_seconds(response.headers.get("retry-after"))
                if refused:
                    raise error from FrontDoorRefused(path)
                raise error
            try:
                body = response.json()
            except ValueError as exc:
                raise self._read_error_cls(
                    f"graph returned a non-JSON body for {path!r}: {exc}",
                    upstream_status=response.status_code,
                ) from exc
            if sent is not payload and _carries_token(body):
                sent = payload
                continue
            return body

    def request_capped(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        max_bytes: int,
        already_read: int = 0,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> tuple[dict, int]:
        """Send one streamed request and return its body with its byte count.

        The cap counts `already_read`, so split reads share one cap. A discarded doubled answer
        counts towards no cap.
        """
        return self._timed(
            path,
            deadline,
            lambda end: self._request_capped(
                method,
                path,
                payload=payload,
                params=params,
                deadline=end,
                max_bytes=max_bytes,
                already_read=already_read,
                front_door_refusals=front_door_refusals,
            ),
        )

    def _request_capped(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        payload: dict | None = None,
        params: httpx.QueryParams | None = None,
        max_bytes: int,
        already_read: int = 0,
        deadline: float | None = None,
        front_door_refusals: bool = False,
    ) -> tuple[dict, int]:
        sent = self._sent(path, payload)
        body, total = self._stream_capped(
            method,
            path,
            sent=sent,
            params=params,
            max_bytes=max_bytes,
            already_read=already_read,
            deadline=deadline,
            front_door_refusals=front_door_refusals,
        )
        if sent is payload or not _carries_token(body):
            return body, total
        del body
        return self._stream_capped(
            method,
            path,
            sent=payload,
            params=params,
            max_bytes=max_bytes,
            already_read=already_read,
            deadline=deadline,
            front_door_refusals=front_door_refusals,
        )

    def _stream_capped(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        sent: dict | None,
        params: httpx.QueryParams | None,
        max_bytes: int,
        already_read: int,
        deadline: float | None,
        front_door_refusals: bool,
    ) -> tuple[dict, int]:
        request_timeout = self._timeout
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._deadline_error_cls(DEADLINE_EXCEEDED_DETAIL)
            request_timeout = min(self._timeout, remaining)
        try:
            open_stream = (
                partial(self._client.stream, "POST", path, json=sent)
                if method == "POST"
                else partial(self._client.stream, "GET", path, params=params)
            )
            with open_stream(timeout=request_timeout) as resp:
                if resp.status_code != 200:
                    snippet = bytearray()
                    for chunk in resp.iter_bytes():
                        snippet.extend(chunk)
                        if len(snippet) >= _ERROR_BODY_SNIPPET_BYTES:
                            break
                    if front_door_refusals and is_front_door_refusal(
                        status=resp.status_code,
                        content_type=resp.headers.get("content-type"),
                        body=bytes(snippet).decode("utf-8", errors="replace"),
                    ):
                        raise FrontDoorRefused(path)
                    raise self._read_error_cls(
                        f"graph returned HTTP {resp.status_code} for {path!r}: "
                        f"{bytes(snippet[:_ERROR_BODY_SNIPPET_BYTES])!r}",
                        upstream_status=resp.status_code,
                    )
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if already_read + total > max_bytes:
                        raise self._cap_error_cls(
                            f"graph read from {path!r} exceeded the byte cap of "
                            f"{max_bytes} (observed {already_read + total} bytes before "
                            "aborting)",
                            cap_kind="bytes",
                            cap=max_bytes,
                            observed=already_read + total,
                        )
                    chunks.append(chunk)
        except httpx.TimeoutException as exc:
            raise self._deadline_error_cls(
                f"{DEADLINE_EXCEEDED_DETAIL} calling {path!r}: {exc}"
            ) from exc
        except httpx.RequestError as exc:
            raise self._read_error_cls(f"graph transport error calling {path!r}: {exc}") from exc
        try:
            return json.loads(b"".join(chunks)), total
        except ValueError as exc:
            raise self._read_error_cls(
                f"graph returned a non-JSON body for {path!r}: {exc}"
            ) from exc

    def _sent(self, path: str, payload: dict | None) -> dict | None:
        return _sent_payload(path, payload) if self._duplicate_lone_node_reads else payload

    def _await_retry(self, attempt: int, deadline: float | None) -> bool:
        if attempt >= self._max_attempts:
            return False
        backoff = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= backoff:
                return False
        time.sleep(backoff)
        return True


def _sent_payload(path: str, payload: dict | None) -> dict | None:
    """Name a lone dcid twice in a one-hop, unpaged outgoing `/v2/node` read.

    api.datacommons.org, which the dev and UN mixers forward to, serves truncated answers for some
    lone reads from a cache keyed on the request bytes; naming the dcid twice changes the key. A
    mixer pages a doubled list counting each edge twice, so a doubled answer is kept only when
    complete in one page.
    """
    if path != NODE_PATH or payload is None:
        return payload
    if "limit" in payload or "nextToken" in payload:
        return payload
    nodes = payload.get("nodes")
    prop = payload.get("property")
    if not isinstance(nodes, list) or len(nodes) != 1:
        return payload
    if not isinstance(prop, str) or not _ONE_HOP_OUT_ARC.fullmatch(prop):
        return payload
    return {**payload, "nodes": [nodes[0], nodes[0]]}


_ONE_HOP_OUT_ARC: Final = re.compile(r"->(\*|[^\[\]{}+*,<>-]+|\[[^\[\]{}+*<>-]+\])")


def _carries_token(body: object) -> bool:
    return isinstance(body, dict) and bool(body.get("nextToken"))
