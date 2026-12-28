from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Generator, Sequence
from functools import partial
from time import perf_counter
from typing import Final, Literal

import httpx

from dfo_data_tools.datacommons.graph.errors import (
    CapErrorFactory,
    GraphReadError,
    ReadErrorFactory,
)
from dfo_data_tools.datacommons.graph.read_policy import (
    UNBOUNDED,
    ReadPolicy,
    read_finished,
    watching_read,
)
from dfo_data_tools.datacommons.graph.read_tally import note_answered, note_sent
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth
from dfo_data_tools.platform.telemetry.timings import count
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

logger = logging.getLogger(__name__)


_TOKEN_HEADER = "x-graph-token"


# The request extension `_count_request` stamps with the `perf_counter` time it sent the request,
# a clock kept apart from the `time.monotonic` deadlines.
_SENT_AT = "dfo_sent_at"


# The request extension `_count_request` stamps with the read tally and phase it counted the
# request on (`read_tally.note_sent`), for `_log_response` to add its time to.
_TALLIED = "dfo_read_tally"


NODE_PATH: Final[str] = "/v2/node"


DEADLINE_EXCEEDED_DETAIL = "the graph read exceeded its absolute caller deadline"


_ERROR_BODY_SNIPPET_BYTES = 4096


_FRONT_DOOR_REFUSAL_PAGE_MARKER = "<title>403</title>403 Forbidden"


# Fixed backoffs make waits deterministic. Index 0 is the first retry.
RETRY_BACKOFF_SECONDS: Final[tuple[float, ...]] = (0.5, 2.0)


# A response slower than this logs at WARNING instead of DEBUG (`_log_response`).
SLOW_RESPONSE_SECONDS: Final[float] = 2.0


def is_front_door_refusal(*, status: int, content_type: str | None, body: str) -> bool:
    """Whether a response is the UN front door's refusal: HTTP 403 with the Cloud Armor default
    HTML page, whose body includes `<title>403</title>403 Forbidden`. It refuses observation GETs
    naming certain places, and some `/v2/node` POSTs whose dcids it accepts one by one. A 403 in
    any other shape comes from somewhere else and is an upstream error."""
    return (
        status == 403
        and (content_type or "").startswith("text/html")
        and _FRONT_DOOR_REFUSAL_PAGE_MARKER in body
    )


def _retry_after_seconds(header: str | None) -> float | None:
    """The non-negative seconds a `Retry-After` header names, `None` for none or an HTTP date."""
    if header is None:
        return None
    try:
        seconds = float(header.strip())
    except ValueError:
        return None
    return seconds if 0 <= seconds < float("inf") else None


class FrontDoorRefused(Exception):
    """A request met the front door's refusal (`is_front_door_refusal`). `post` attaches it as the
    `__cause__` of the `GraphReadError` it raises, so an adapter reading through `post` recognises
    the refusal with `isinstance(exc.__cause__, FrontDoorRefused)`. Observation GETs catch it
    inside the client."""


def _continue_trace(request: httpx.Request) -> None:
    request.headers.update(outbound_trace_headers())


def _count_request(request: httpx.Request) -> None:
    """Count each request this client sends, retries included, on the calling door's timings
    as `graph_requests` and on the bound read tally (`read_tally`), and note when it was sent
    for `_log_response`."""
    count("graph_requests")
    request.extensions[_TALLIED] = note_sent()
    request.extensions[_SENT_AT] = perf_counter()


def _log_response(response: httpx.Response) -> None:
    """Log each response with its method, path, status and the milliseconds from sending the
    request to its response headers, retries each on their line. The line is DEBUG, or
    WARNING with the threshold when the response took longer than `SLOW_RESPONSE_SECONDS`.
    The milliseconds also add to the read tally `_count_request` counted the request on."""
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


class _WatchedBody(httpx.SyncByteStream):
    """Stop reading a losing response even if bytes keep arriving before each socket timeout."""

    def __init__(self, stream: httpx.SyncByteStream, error: ReadErrorFactory) -> None:
        self.stream = stream
        self.error = error

    def __iter__(self) -> Generator[bytes]:
        if read_finished():
            raise self.error(DEADLINE_EXCEEDED_DETAIL)
        for chunk in self.stream:
            if read_finished():
                raise self.error(DEADLINE_EXCEEDED_DETAIL)
            yield chunk

    def close(self) -> None:
        self.stream.close()


class GraphTransport:
    """The one `httpx.Client` a `GraphClient` reads through, and the rules every request
    follows: retries, deadlines, byte caps, the lone-read doubling (`_sent_payload`) and the
    front door's refusal (`is_front_door_refusal`). It knows nothing of arcs or caches.
    `pool_slots` sizes the connection pool."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None,
        un_system: bool = False,
        interactive_reads: bool = False,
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

        def watch_body(response: httpx.Response) -> None:
            if watching_read() and isinstance(response.stream, httpx.SyncByteStream):
                response.stream = _WatchedBody(response.stream, deadline_error_cls)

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
                "response": [_log_response, watch_body],
            },
        )
        self._policy = ReadPolicy(slots=pool_slots) if interactive_reads else UNBOUNDED
        self._origin = "un" if un_system else ""
        self._timeout = timeout
        self._max_attempts = max_attempts
        self._duplicate_lone_node_reads = duplicate_lone_node_reads
        self._read_error_cls = read_error_cls
        self._deadline_error_cls = deadline_error_cls
        self._cap_error_cls = cap_error_cls

    def close(self) -> None:
        """Close the underlying httpx client. Safe to call more than once."""
        self._policy.close()
        self._client.close()

    def source_key(self) -> str:
        """The API root this client reads, which identifies its backend."""
        return str(self._client.base_url)

    def post(self, path: str, payload: dict, *, deadline: float | None = None) -> dict:
        """POST with retries for 5xx responses and transport errors, using `RETRY_BACKOFF_SECONDS`
        up to `max_attempts`. 4xx responses and non-JSON 2xx bodies fail immediately.

        An absolute monotonic `deadline` bounds each request timeout and retry wait. An exhausted
        budget fails before the request. A timeout raises the deadline error when the deadline bound
        the attempt or expired before the exception arrived. Otherwise, it remains retryable.
        """
        return self.request("POST", path, payload=payload, deadline=deadline)

    def post_node(
        self, payload: dict, *, deadline: float | None, max_bytes: int | None = None
    ) -> dict | None:
        """POST a `/v2/node` read through `post`, or through `post_capped_bytes`'s one streamed
        attempt when `max_bytes` caps the decoded body. Returns `None` when the front door
        refuses it (`is_front_door_refusal`), which `request` records as the read error's
        cause."""
        return self.post_node_counted(payload, deadline=deadline, max_bytes=max_bytes)[0]

    def post_node_counted(
        self,
        payload: dict,
        *,
        deadline: float | None,
        max_bytes: int | None,
        already_read: int = 0,
    ) -> tuple[dict | None, int]:
        """`post_node` with the decoded bytes of its body, `0` when `max_bytes` is `None`. The
        cap error fires once `already_read` plus the body's bytes pass `max_bytes`, so pages
        of one read share one cap (`request_capped`)."""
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
        """Read `dcids` as two halves with `read` after the front door refused a `/v2/node` POST
        naming them all, and merge the per-dcid results. A refusal naming one dcid raises the
        read error from `FrontDoorRefused`, as `post` does."""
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
        """Stream the decoded body and raise the cap error as soon as it exceeds `max_bytes`.
        `None` delegates to `post`. The streamed path makes one attempt, so oversized bodies and
        5xx responses fail immediately.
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
        """Send one request with `post`'s retry and deadline rules. With `front_door_refusals`,
        the front door's refusal raises `FrontDoorRefused`; without it, the read error it raises
        has a `FrontDoorRefused` cause (`post_node`). A bound request deadline narrows
        `deadline` (`dfo_data_tools.platform.runtime.request_deadline`). A read `_sent_payload` doubled whose answer
        includes a `nextToken` is read again as given, and that answer stands. The reread counts
        as an attempt of the same `max_attempts` budget, and always runs once, so a failed
        reread is retried only while attempts remain."""
        return self._policy.for_request().run(
            self._origin + path,
            deadline,
            lambda end: self._request(
                method,
                path,
                payload=payload,
                params=params,
                deadline=end,
                front_door_refusals=front_door_refusals,
            ),
            self._deadline_error_cls,
            admission_timeout=self._timeout,
        )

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
        """Send one streamed request and return its body with its byte count. The cap error fires
        once `already_read` plus this body's bytes exceed `max_bytes`, so split reads share one cap.
        `front_door_refusals`, the bound request deadline and the reread as given of a doubled
        read whose answer includes a `nextToken` follow `request`. The discarded doubled answer
        counts towards no cap, and only the reread's bytes are returned.
        """
        return self._policy.for_request().run(
            self._origin + path,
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
            self._deadline_error_cls,
            admission_timeout=self._timeout,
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
        """One streamed request of `request_capped`, sending `sent` as the POST body."""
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
        """`payload` as this client sends it: `_sent_payload` with `duplicate_lone_node_reads`,
        as given without."""
        return _sent_payload(path, payload) if self._duplicate_lone_node_reads else payload

    def _await_retry(self, attempt: int, deadline: float | None) -> bool:
        if read_finished() or attempt >= self._max_attempts:
            return False
        backoff = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= backoff:
                return False
        time.sleep(backoff)
        return not read_finished()


def _sent_payload(path: str, payload: dict | None) -> dict | None:
    """`payload` with a lone dcid named twice when it is a one-hop outgoing `/v2/node` read
    naming one dcid (a property of `->*`, `->p` or `->[p1,p2,...]`) with no `limit` and no
    `nextToken`; every other body as given. api.datacommons.org, which the dev and UN mixers
    forward base-graph reads to, serves truncated answers from a response cache keyed on the
    exact request bytes for some lone reads (no `name` for `country/JPN`, only `typeOf` from
    its `->*`), and naming the dcid twice changes the key and returns the whole answer under
    that dcid once.

    A mixer pages a doubled list counting each edge once per copy, so a doubled read is kept
    only when it is complete in one page (`_carries_token`). A paged or limited read goes as
    given, and so does every page after the first."""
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
"""One outgoing hop with no transitive `+`, no `{...}` filter and no chained `->` or `<-`:
`->*`, `->p` or `->[p1,p2,...]` (`_sent_payload`)."""


def _carries_token(body: object) -> bool:
    """Whether a `/v2/node` answer names a further page."""
    return isinstance(body, dict) and bool(body.get("nextToken"))
