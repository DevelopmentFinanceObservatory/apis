"""HTTP client for the mixer's SDMX endpoints.

OR-lists use commas. Containment filters expand to `containedInPlace+` and
`typeOf` selectors. Values containing `+` or `,` are rejected because the
mixer treats them as filter syntax.
"""

from __future__ import annotations

import threading
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Final, Literal, Self

import httpx
import pyarrow as pa

from dfo_data_tools.datacommons.sdmx.concurrency import (
    ActiveRequests,
    ConcurrentChunkRead,
    TotalSlotLease,
    slot_lease,
)
from dfo_data_tools.datacommons.sdmx.deadline import (
    DeadlineGuard,
    ReadStoppedError,
    batches_before_deadline,
    rows_before_deadline,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxQueryError,
    SdmxResponseError,
    SdmxTransportError,
)
from dfo_data_tools.datacommons.sdmx.hedge import HedgedSender
from dfo_data_tools.datacommons.sdmx.query import (
    DEFAULT_URL_BUDGET_BYTES,
    EntityFilter,
    availability_time_period_param,
    entity_params,
    or_list,
    plan_availability_chunks,
    plan_variable_chunks,
    time_period_param,
    validate_component_id,
)
from dfo_data_tools.datacommons.sdmx.request_tally import note_sent
from dfo_data_tools.datacommons.sdmx.response import (
    CappedByteReader,
    check_csv_content_type,
    check_expected_roles,
    parse_availability_json_bytes,
    raise_for_non_success,
    read_availability_body,
    reproject_batch,
    rescale_chunk_cap_error,
    stream_batches,
    stream_rows,
)
from dfo_data_tools.datacommons.sdmx.results import (
    SdmxAvailabilityResult,
    SdmxDataResult,
    SdmxObservation,
    parse_availability_json,
)
from dfo_data_tools.platform.cloud_run_auth import cloud_run_auth
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.request_metrics import ReadAttempt, timed_read
from dfo_data_tools.platform.telemetry.timings import count
from dfo_data_tools.platform.telemetry.trace import outbound_trace_headers

_DATAFLOW_AGENCY = "DC"
_DATAFLOW_ID = "DF_OBS"
_DATAFLOW_VERSION = "1.0.0"
_KEY_WILDCARD = "*"

_DATA_PATH = (
    f"/sdmx/v3/data/dataflow/{_DATAFLOW_AGENCY}/{_DATAFLOW_ID}/{_DATAFLOW_VERSION}/{_KEY_WILDCARD}"
)
_AVAILABILITY_PATH_PREFIX = f"/sdmx/v3/availability/dataflow/{_DATAFLOW_AGENCY}/{_DATAFLOW_ID}/{_DATAFLOW_VERSION}/{_KEY_WILDCARD}"

_ACCEPT_DATA_CSV = "application/vnd.sdmx.data+csv;version=2.0.0"
_ACCEPT_AVAILABILITY_JSON = "application/vnd.sdmx.structure+json;version=2.0.0"

_TOKEN_HEADER = "x-graph-token"

# Keep this literal to avoid importing Search. WAF-fronted deployments can
# challenge it. Callers can override it with the `user_agent` argument.
_DEFAULT_USER_AGENT = "dfo-apis (+https://github.com/DevelopmentFinanceObservatory/apis)"

# A purpose-open CRS read has 354 chunks at a 0.31 s median, or 108 s sequential.
# Eight workers fit the 45 s deadline and httpx's default pool. Head-of-line
# waits make actual time exceed 108/8. Override with `chunk_concurrency`.
_DEFAULT_CHUNK_CONCURRENCY = 8

# Per-instance GET cap, shared by all methods and concurrent calls. A shared
# semaphore can coordinate several clients. Each instance has a separate one by default.
_DEFAULT_TOTAL_CONCURRENCY = 8


# `httpx.Request.extensions` keys: the tally a request counted on, and when it was sent.
_TALLIED: Final = "dfo_sdmx_tallied"
_SENT_AT: Final = "dfo_sdmx_sent_at"


def _count_request(request: httpx.Request) -> None:
    """Count each request this client sends, retries and hedge duplicates included, on the
    calling door's timings as `sdmx_requests` and on the bound request tally
    (`request_tally`), and note when it was sent for `_time_response`. The `sdmx_hedges` count
    is the duplicates' share."""
    count("sdmx_requests")
    request.extensions[_TALLIED] = note_sent()
    request.extensions[_SENT_AT] = perf_counter()


def _time_response(response: httpx.Response) -> None:
    """Add the milliseconds from sending the request to its response headers to the tally
    `_count_request` counted it on."""
    extensions = response.request.extensions
    if (tallied := extensions.get(_TALLIED)) is not None:
        tallied.answered((perf_counter() - extensions[_SENT_AT]) * 1000)


def _continue_trace(request: httpx.Request) -> None:
    request.headers.update(outbound_trace_headers())


@dataclass(frozen=True, slots=True)
class _BufferedChunk:
    """One fully read `/data` chunk, before its roles join the result's union."""

    roles: tuple[str, ...]
    rows: tuple[SdmxObservation, ...]
    bytes_read: int


class SdmxClient:
    """Sync client for the mixer's `/data` and `/availability` endpoints on `DC/DF_OBS/1.0.0`.

    Each instance owns one `httpx.Client`. `base_url` is the API root and
    `transport` can supply an `httpx.MockTransport` for tests. Query strings
    over `url_budget_bytes` are split and merged. `chunk_concurrency` limits
    concurrent chunks in `data()` and `availability()`. Single-chunk calls
    skip the pool. Streaming methods read chunks sequentially so callers can
    stop early.

    `total_concurrency` limits all GETs from this instance. Pass a shared
    `threading.BoundedSemaphore` to coordinate several instances. An integer
    creates a per-instance limit. Defaults are defined by the module constants.

    A request to a `*.run.app` host includes a Cloud Run ID token
    (`dfo_data_tools.platform.cloud_run_auth`).

    With `hedge_after`, a `/data` request that has no response headers after that many seconds
    is sent once more (`DATA_HEDGE_AFTER_SECONDS` is the mint's value). The first 2xx SDMX-CSV
    response, or the first client error other than 401, 403, 408 and 429, decides the race.
    Once the duplicate is in flight, any other outcome (401, 403, 408, 429, 5xx, a transport
    error, or 2xx with another content type) waits for the other send. A request that fails
    before the duplicate is sent, or with none sent, ends the read. Every wait ends when its
    read's deadline passes or the read is stopped.

    `HedgedSender` sends the duplicate and bounds the extra load. `/availability` requests
    are sent once.
    """

    def __init__(
        self,
        *,
        base_url: str,
        token: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        user_agent: str = _DEFAULT_USER_AGENT,
        url_budget_bytes: int = DEFAULT_URL_BUDGET_BYTES,
        chunk_concurrency: int = _DEFAULT_CHUNK_CONCURRENCY,
        total_concurrency: int | threading.BoundedSemaphore = _DEFAULT_TOTAL_CONCURRENCY,
        hedge_after: float | None = None,
    ) -> None:
        if hedge_after is not None and hedge_after <= 0:
            raise ValueError(f"hedge_after must be positive or None, got {hedge_after}")
        headers = {"User-Agent": user_agent}
        if token:
            headers[_TOKEN_HEADER] = token
        self._client = httpx.Client(
            base_url=base_url,
            headers=headers,
            auth=cloud_run_auth(),
            timeout=timeout,
            transport=transport,
            event_hooks={
                "request": [_count_request, _continue_trace],
                "response": [_time_response],
            },
        )
        self._timeout = timeout
        self._url_budget_bytes = url_budget_bytes
        self._chunk_concurrency = chunk_concurrency
        self._total_semaphore = (
            total_concurrency
            if isinstance(total_concurrency, threading.BoundedSemaphore)
            else threading.BoundedSemaphore(total_concurrency)
        )
        self._requests = ActiveRequests(self._client.close)
        self._sender = HedgedSender(
            hedge_after=hedge_after, timeout=timeout, requests=self._requests
        )

    @property
    def url_budget_bytes(self) -> int:
        """This instance's query-string byte limit. Construct a new client to change it."""
        return self._url_budget_bytes

    def source_key(self) -> str:
        """The API root this client reads, which identifies its backend."""
        return str(self._client.base_url)

    def close(self) -> None:
        """Reject new work and close once active requests have settled."""
        self._requests.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def data(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None = None,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> SdmxDataResult:
        """Fetch observations for `variables` filtered by entity roles.

        `entities` maps roles to OR-lists of dcids or `ContainedIn` filters.
        Without `time_period`, the full matched indicator is returned. Explicit
        periods form an OR-list. `"LATEST"` returns one latest row per
        variable/entity/facet indicator. A USA `Count_Person` query returned 16
        latest rows from its 496-row full indicator. This deployment ignores
        standard SDMX time parameters, so `time_period` is its only time filter.

        Query strings over `url_budget_bytes` split into chunks. One chunk
        makes one request through `stream_data`. Multiple chunks use a bounded
        pool and merge rows and role columns in plan order, issuing exactly
        one request per chunk. `chunk_concurrency` bounds active chunks.

        `max_rows` and `max_bytes` default to uncapped. The mixer has no
        server-side `/data` cap. Chunked reads cap each response body and
        check cumulative totals as chunks land. A cap raises
        `SdmxCapExceededError` and aborts sibling requests. Concurrent worker
        byte-cap errors report a lower bound for total
        bytes consumed. `deadline` is an absolute `time.monotonic()` value
        for the full read.

        Raises `SdmxQueryError` before HTTP for empty `variables` or `entities`,
        duplicate variables, reserved filter characters, a non-`LATEST` bare
        `time_period` string, an empty period list, or `LATEST` in a list.
        A variable that exceeds the URL budget also raises this error.
        Non-2xx responses raise a typed `SdmxHttpError`, transport failures
        raise `SdmxTransportError`, and malformed 2xx responses raise
        `SdmxResponseError` with the upstream HTTP status. A non-2xx body
        over `max_bytes` raises `SdmxCapExceededError` before HTTP mapping.
        """
        self._requests.begin()
        try:
            chunks = plan_variable_chunks(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                url_budget_bytes=self._url_budget_bytes,
            )
            if len(chunks) == 1:
                with self.stream_data(
                    variables=variables,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    deadline=deadline,
                    _operation_active=True,
                ) as (roles, rows):
                    return SdmxDataResult(roles=roles, rows=tuple(rows))
            return self._buffered_chunked_data(
                chunks,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                max_rows=max_rows,
                max_bytes=max_bytes,
                deadline=deadline,
            )
        finally:
            self._requests.end()

    def _buffered_chunked_data(
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        max_rows: int | None,
        max_bytes: int | None,
        deadline: float | None,
    ) -> SdmxDataResult:
        """Fetch and merge multiple chunks in plan order on a bounded thread pool.

        The driving loop checks each landed chunk's byte and row totals in
        plan order, independent of `chunk_concurrency`. Each response is
        capped at `max_bytes`. Cumulative bytes are checked before rows, as
        in the sequential reader. Rows are checked against the remaining
        `max_rows`. These incremental checks limit over-read to at most
        `chunk_concurrency - 1` in-flight chunks. A worker byte-cap error is
        rescaled to the cumulative total, a lower bound under concurrency.

        The loop acquires each total-concurrency slot before submission and
        transfers it to a future lease released when that worker settles.
        Slot waits wake when a sibling completes. A future failure aborts all
        armed responses immediately. The coordinator reports the earliest
        genuine failure in plan order. Open body reads are interrupted, while
        workers stalled in transport setup drain in the background with their
        leases active. The abort path cancels queued futures and returns without
        waiting for those workers. One shared guard enforces the whole-read
        deadline and sibling cancellation, including when no deadline is set.
        """
        guard = DeadlineGuard(bounded_deadline(deadline))
        max_workers = max(1, min(self._chunk_concurrency, len(chunks)))
        controller = ConcurrentChunkRead(
            self._requests, self._total_semaphore, guard, max_workers=max_workers
        )
        seen: set[str] = set()
        union: list[str] = []
        all_rows: list[SdmxObservation] = []
        rows_so_far = 0

        def fetch(chunk: tuple[str, ...], slot: TotalSlotLease) -> _BufferedChunk:
            return self._fetch_chunk_buffered(
                chunk,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                guard=guard,
                max_bytes=max_bytes,
                slot=slot,
            )

        def land(chunk: _BufferedChunk, bytes_so_far: int) -> int:
            nonlocal rows_so_far
            for role in chunk.roles:
                if role not in seen:
                    seen.add(role)
                    union.append(role)
            bytes_so_far += chunk.bytes_read
            if max_bytes is not None and bytes_so_far > max_bytes:
                raise SdmxCapExceededError(
                    f"SDMX /data read exceeded the byte cap of {max_bytes} "
                    f"(observed {bytes_so_far} bytes before aborting)",
                    cap_kind="bytes",
                    cap=max_bytes,
                    observed=bytes_so_far,
                )
            if max_rows is None:
                all_rows.extend(chunk.rows)
            else:
                remaining = max_rows - rows_so_far
                for local_count, row in enumerate(chunk.rows, start=1):
                    if local_count > remaining:
                        observed = rows_so_far + local_count
                        raise SdmxCapExceededError(
                            f"SDMX /data read exceeded the row cap of {max_rows} "
                            f"(observed {observed} rows before aborting)",
                            cap_kind="rows",
                            cap=max_rows,
                            observed=observed,
                        )
                    all_rows.append(row)
            rows_so_far += len(chunk.rows)
            return bytes_so_far

        try:
            controller.run(chunks, fetch=fetch, land=land)
        except BaseException:
            # Abort open responses and cancel queued futures without joining workers
            # stalled before headers. Those workers retain their leases until they settle.
            controller.finish(aborted=True)
            raise
        controller.finish(aborted=False)
        return SdmxDataResult(roles=tuple(union), rows=tuple(all_rows))

    def _fetch_chunk_buffered(
        self,
        chunk: tuple[str, ...],
        *,
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        guard: DeadlineGuard,
        max_bytes: int | None,
        slot: TotalSlotLease,
    ) -> _BufferedChunk:
        """Read one chunk fully on a worker and return its rows and byte count.

        `max_bytes` caps this response. Cumulative bytes and all row counts
        are checked by the coordinator as chunks land. The shared guard
        enforces the deadline and aborts sibling responses. The coordinator
        has this worker's total-concurrency slot (`slot`) until its future settles.
        Raises `TimeoutError` when the deadline expires mid-read.
        """
        with self._open_chunk_rows(
            variables=chunk,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
            max_rows=None,
            max_bytes=max_bytes,
            guard=guard,
            slot=slot,
        ) as (roles, rows, reader):
            rows_iter = rows if guard is None else rows_before_deadline(rows, guard)
            buffered_rows = tuple(rows_iter)
        return _BufferedChunk(roles=roles, rows=buffered_rows, bytes_read=reader.bytes_read)

    @contextmanager
    def stream_data(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None = None,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
        roles: Sequence[str] | None = None,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        _operation_active: bool = False,
    ) -> Generator[tuple[tuple[str, ...], Iterator[SdmxObservation]]]:
        """Yield `(roles, rows)` with roles resolved eagerly and rows parsed lazily.

        Callers may stop `rows` early. The open response closes when the
        context exits. For one chunk, the header is resolved in one request.
        Multiple chunks are read sequentially, with one response open at a
        time, and merged in request order. The method pre-scans every header
        to return the full role union before yielding rows. This doubles
        chunked request count to avoid with all connections open. Supplying
        `roles` skips the pre-scan and requires each chunk's header to match
        that role set, in the caller's order. Mismatches raise
        `SdmxResponseError` with the chunk's variables and differing roles.
        Pre-scanning avoids keeping every response open, which could exhaust
        httpx's connection pool and deadlock a large read.

        `entities`, `facet_ids`, and `time_period` follow `data()`. Row and
        decoded-byte caps apply across the full read, including pre-scan bytes.
        Byte caps can trip on the header before rows are yielded. Row caps are
        checked as rows are pulled. Caps raise `SdmxCapExceededError`, and a
        non-2xx body over `max_bytes` raises it before HTTP error mapping.
        `deadline` is an absolute monotonic bound covering requests and the
        pre-scan. Expiry aborts the open response.

        Raises `SdmxQueryError` before HTTP for empty or duplicate variables,
        empty entities, reserved filter characters, invalid time filters, or
        a variable that exceeds the URL budget. Non-2xx responses raise typed
        `SdmxHttpError` subclasses. Transport failures raise
        `SdmxTransportError`. Malformed 2xx responses raise
        `SdmxResponseError` with the upstream status.
        """
        if not _operation_active:
            self._requests.begin()
        caller_roles = None if roles is None else tuple(roles)
        guard: DeadlineGuard | None = None
        try:
            chunks = plan_variable_chunks(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                url_budget_bytes=self._url_budget_bytes,
            )
            deadline = bounded_deadline(deadline)
            guard = DeadlineGuard(deadline) if deadline is not None else None
            if len(chunks) == 1:
                with self._open_chunk_rows(
                    variables=chunks[0],
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    guard=guard,
                    expected_roles=caller_roles,
                ) as (resolved_roles, rows, _reader):
                    if guard is not None:
                        guard.check()
                    out_roles = caller_roles if caller_roles is not None else resolved_roles
                    yield out_roles, rows if guard is None else rows_before_deadline(rows, guard)
            else:
                if caller_roles is not None:
                    known_roles: tuple[str, ...] = caller_roles
                    prescan_bytes = 0
                else:
                    known_roles, prescan_bytes = self._resolve_chunk_roles(
                        chunks,
                        entities=entities,
                        facet_ids=facet_ids,
                        time_period=time_period,
                        max_bytes=max_bytes,
                        guard=guard,
                    )
                rows = self._merged_rows(
                    chunks,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    roles=known_roles,
                    expected_roles=caller_roles,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    initial_bytes_read=prescan_bytes,
                    guard=guard,
                )
                try:
                    if guard is not None:
                        guard.check()
                    yield known_roles, rows if guard is None else rows_before_deadline(rows, guard)
                finally:
                    # Close the child generator on early exit to release its open response.
                    rows.close()
        finally:
            if guard is not None:
                guard.cancel()
            if not _operation_active:
                self._requests.end()

    @contextmanager
    def stream_data_batches(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None = None,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
        roles: Sequence[str] | None = None,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> Generator[tuple[tuple[str, ...], Iterator[pa.RecordBatch]]]:
        """Yield `(roles, batches)` with eager roles and lazy `RecordBatch` output.

        Shares `stream_data()`'s request planning, chunk order, parameters,
        deadline, and errors. Batches use `observation_schema(roles)`. With
        inferred roles, missing columns in a chunk become null. Supplied
        roles are checked against each header and allow reordering without
        null fills.

        `max_rows` is checked per batch, so `observed` can exceed the cap by
        up to one batch. PyArrow's pinned block size bounds read-ahead. If
        byte and row caps trip within that window, `max_bytes` fires first.
        The row-based `stream_data()` checks rows before requesting more bytes.
        """
        self._requests.begin()
        caller_roles = None if roles is None else tuple(roles)
        guard: DeadlineGuard | None = None
        try:
            chunks = plan_variable_chunks(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                url_budget_bytes=self._url_budget_bytes,
            )
            deadline = bounded_deadline(deadline)
            guard = DeadlineGuard(deadline) if deadline is not None else None
            if len(chunks) == 1:
                with self._open_chunk_batches(
                    variables=chunks[0],
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    guard=guard,
                    expected_roles=caller_roles,
                ) as (resolved_roles, batches, _reader):
                    if guard is not None:
                        guard.check()
                    out_roles = caller_roles if caller_roles is not None else resolved_roles
                    if caller_roles is not None and resolved_roles != caller_roles:
                        batches = (reproject_batch(b, caller_roles) for b in batches)
                    yield (
                        out_roles,
                        batches if guard is None else batches_before_deadline(batches, guard),
                    )
            else:
                if caller_roles is not None:
                    known_roles: tuple[str, ...] = caller_roles
                    prescan_bytes = 0
                else:
                    known_roles, prescan_bytes = self._resolve_chunk_roles(
                        chunks,
                        entities=entities,
                        facet_ids=facet_ids,
                        time_period=time_period,
                        max_bytes=max_bytes,
                        guard=guard,
                    )
                batches = self._merged_batches(
                    chunks,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    roles=known_roles,
                    expected_roles=caller_roles,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    initial_bytes_read=prescan_bytes,
                    guard=guard,
                )
                try:
                    if guard is not None:
                        guard.check()
                    yield (
                        known_roles,
                        batches if guard is None else batches_before_deadline(batches, guard),
                    )
                finally:
                    # Close the child generator on early exit to release its open response.
                    batches.close()
        finally:
            if guard is not None:
                guard.cancel()
            self._requests.end()

    @contextmanager
    def _open_chunk_rows(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        max_rows: int | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        slot: TotalSlotLease | None = None,
        expected_roles: tuple[str, ...] | None = None,
    ) -> Generator[tuple[tuple[str, ...], Iterator[SdmxObservation], CappedByteReader]]:
        """Open one `/data` chunk and resolve its header before returning `(roles, rows, reader)`.

        Header errors include the response status. `reader.bytes_read` lets
        merge callers count cumulative bytes after draining rows. Caps apply
        to this chunk. Merge callers pass the remaining budget, while buffered
        workers cap each body at the caller's full `max_bytes`.

        `slot` is the coordinator's lease on the concurrency slot for this GET.
        With `expected_roles`, the header must match the supplied role set. A
        mismatch raises `SdmxResponseError` naming the variables and roles.
        Otherwise the header is unchecked against an expected set.
        """
        with self._open_data_response(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
            max_bytes=max_bytes,
            guard=guard,
            slot=slot,
        ) as response:
            try:
                roles, rows, reader = stream_rows(
                    response, max_rows=max_rows, max_bytes=max_bytes, deadline_guard=guard
                )
            except SdmxResponseError as exc:
                raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc
            if expected_roles is not None:
                check_expected_roles(
                    roles, expected_roles, variables=variables, upstream_status=response.status_code
                )
            # Keep the yield outside parse-error handling so row-consumption
            # errors retain their type.
            yield roles, rows, reader

    @contextmanager
    def _open_chunk_batches(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        max_rows: int | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        expected_roles: tuple[str, ...] | None = None,
    ) -> Generator[tuple[tuple[str, ...], Iterator[pa.RecordBatch], CappedByteReader]]:
        """`_open_chunk_rows`'s batch-oriented counterpart. See its
        docstring, including `expected_roles`."""
        with self._open_data_response(
            variables=variables,
            entities=entities,
            facet_ids=facet_ids,
            time_period=time_period,
            max_bytes=max_bytes,
            guard=guard,
        ) as response:
            try:
                roles, batches, reader = stream_batches(
                    response, max_rows=max_rows, max_bytes=max_bytes, deadline_guard=guard
                )
            except SdmxResponseError as exc:
                raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc
            if expected_roles is not None:
                check_expected_roles(
                    roles, expected_roles, variables=variables, upstream_status=response.status_code
                )
            # Keep the yield outside parse-error handling as in `_open_chunk_rows`.
            yield roles, batches, reader

    def _resolve_chunk_roles(
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
    ) -> tuple[tuple[str, ...], int]:
        """Read each chunk's header to compute the role union before yielding rows.

        Returns the roles in first-seen order and header bytes consumed.
        Merge readers include those bytes in the total cap and give each
        pre-scan request only the remaining byte budget.
        """
        seen: set[str] = set()
        union: list[str] = []
        bytes_so_far = 0
        for chunk in chunks:
            chunk_max_bytes = None if max_bytes is None else max_bytes - bytes_so_far
            try:
                with self._open_chunk_rows(
                    variables=chunk,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=None,
                    max_bytes=chunk_max_bytes,
                    guard=guard,
                ) as (chunk_roles, _rows, reader):
                    for role in chunk_roles:
                        if role not in seen:
                            seen.add(role)
                            union.append(role)
            except SdmxCapExceededError as exc:
                raise rescale_chunk_cap_error(
                    exc,
                    max_rows=None,
                    max_bytes=max_bytes,
                    rows_so_far=0,
                    bytes_so_far=bytes_so_far,
                ) from exc
            bytes_so_far += reader.bytes_read
        return tuple(union), bytes_so_far

    def _merged_rows(
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        roles: tuple[str, ...],
        max_rows: int | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        initial_bytes_read: int = 0,
        expected_roles: tuple[str, ...] | None = None,
    ) -> Generator[SdmxObservation, None, None]:
        """Stream chunks in request order with cumulative caps, one response at a time.

        `roles` is the resolved union or the caller's supplied tuple.
        Rows omit role keys absent from their chunk. Supplied roles are
        checked against each chunk's header. `initial_bytes_read` includes
        pre-scan bytes into the total byte cap.
        """
        rows_so_far = 0
        bytes_so_far = initial_bytes_read
        for chunk in chunks:
            chunk_max_rows = None if max_rows is None else max_rows - rows_so_far
            chunk_max_bytes = None if max_bytes is None else max_bytes - bytes_so_far
            chunk_row_count = 0
            try:
                # Header resolution can trip `max_bytes` in `__enter__`, before the target binds.
                with self._open_chunk_rows(
                    variables=chunk,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=chunk_max_rows,
                    max_bytes=chunk_max_bytes,
                    guard=guard,
                    expected_roles=expected_roles,
                ) as (_chunk_roles, chunk_rows, reader):
                    for row in chunk_rows:
                        chunk_row_count += 1
                        yield row
            except SdmxCapExceededError as exc:
                raise rescale_chunk_cap_error(
                    exc,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    rows_so_far=rows_so_far,
                    bytes_so_far=bytes_so_far,
                ) from exc
            rows_so_far += chunk_row_count
            bytes_so_far += reader.bytes_read

    def _merged_batches(
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        roles: tuple[str, ...],
        max_rows: int | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        initial_bytes_read: int = 0,
        expected_roles: tuple[str, ...] | None = None,
    ) -> Generator[pa.RecordBatch, None, None]:
        """Stream chunk batches in request order with cumulative caps and fixed columns.

        Chunks missing union roles receive null columns. Differing role order
        is reprojected by name. Supplied roles are checked as a set. Header
        pre-scan bytes seed the cumulative byte count.
        """
        rows_so_far = 0
        bytes_so_far = initial_bytes_read
        for chunk in chunks:
            chunk_max_rows = None if max_rows is None else max_rows - rows_so_far
            chunk_max_bytes = None if max_bytes is None else max_bytes - bytes_so_far
            chunk_row_count = 0
            try:
                # Header resolution can trip `max_bytes` in `__enter__`, before the target binds.
                with self._open_chunk_batches(
                    variables=chunk,
                    entities=entities,
                    facet_ids=facet_ids,
                    time_period=time_period,
                    max_rows=chunk_max_rows,
                    max_bytes=chunk_max_bytes,
                    guard=guard,
                    expected_roles=expected_roles,
                ) as (chunk_roles, chunk_batches, reader):
                    needs_reprojection = chunk_roles != roles
                    for batch in chunk_batches:
                        chunk_row_count += batch.num_rows
                        yield reproject_batch(batch, roles) if needs_reprojection else batch
            except SdmxCapExceededError as exc:
                raise rescale_chunk_cap_error(
                    exc,
                    max_rows=max_rows,
                    max_bytes=max_bytes,
                    rows_so_far=rows_so_far,
                    bytes_so_far=bytes_so_far,
                ) from exc
            rows_so_far += chunk_row_count
            bytes_so_far += reader.bytes_read

    @contextmanager
    def _open_data_response(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None,
        time_period: Literal["LATEST"] | Sequence[str] | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        slot: TotalSlotLease | None = None,
    ) -> Generator[httpx.Response]:
        """Build and open one `/data` request, map errors, and check its content type.

        Callers validate variables and entities first. The caller owns a
        shared guard across chunks. `max_bytes` caps successful and error
        bodies. The caller reads successful bodies and applies row caps.

        By default this method acquires the GET slot and releases it on exit. `slot`
        is a coordinator's lease, released when its worker settles. A hedged send has the
        slot too, until it settles (`HedgedSender.send`). Guarded slot waits and requests use the
        remaining deadline.
        """
        params = {"c[variableMeasured]": or_list("variableMeasured", variables)}
        params.update(entity_params(entities))
        if facet_ids:
            params["c[facetId]"] = or_list("facetId", facet_ids)
        if time_period is not None:
            params["c[TIME_PERIOD]"] = time_period_param(time_period)
        with (
            slot_lease(self._total_semaphore, guard, slot) as lease,
            timed_read("sdmx/data") as attempt,
        ):
            try:
                if guard is not None:
                    guard.preflight()
                request_timeout = (
                    self._timeout if guard is None else min(self._timeout, guard.remaining())
                )
                with self._data_response(
                    params, timeout=request_timeout, guard=guard, slot=lease, attempt=attempt
                ) as response:
                    if guard is not None:
                        guard.arm(response)
                    try:
                        if not response.is_success:
                            raise_for_non_success(response, guard=guard, max_bytes=max_bytes)
                        check_csv_content_type(response)
                        yield response
                    finally:
                        # Drop this response before other chunks finish using the shared guard.
                        if guard is not None:
                            guard.disarm(response)
            except httpx.RequestError as exc:
                if guard is not None and guard.stopped.is_set():
                    # Closing an aborted response raises `RequestError`. Treat it as a stop marker.
                    raise ReadStoppedError() from exc
                if guard is not None:
                    guard.raise_if_expired(exc)
                raise SdmxTransportError(
                    f"SDMX transport error calling {_DATA_PATH!r}: {exc}"
                ) from exc

    @contextmanager
    def _data_response(
        self,
        params: Mapping[str, str],
        *,
        timeout: float,
        guard: DeadlineGuard | None,
        slot: TotalSlotLease,
        attempt: ReadAttempt | None = None,
    ) -> Generator[httpx.Response]:
        """Send one `/data` GET, hedged when the client has `hedge_after`, and close its
        response on exit. `slot` is the read's lease on its total-concurrency slot."""

        sent = threading.Event()

        def send(timeout: float) -> httpx.Response:
            if attempt is not None:
                if sent.is_set():
                    attempt.hedged = True
                sent.set()
            request = self._client.build_request(
                "GET",
                _DATA_PATH,
                params=params,
                headers={"Accept": _ACCEPT_DATA_CSV},
                timeout=timeout,
            )
            return self._client.send(request, stream=True)

        if self._sender.hedge_after is not None:
            with self._sender.send(send, timeout=timeout, guard=guard, slot=slot) as response:
                yield response
            return
        response = send(timeout)
        try:
            yield response
        finally:
            response.close()

    def availability(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        time_period: str | Sequence[str] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> SdmxAvailabilityResult:
        """Fetch member values for one component and a set of variables.

        `component` is a filterable SDMX component id. The `all` wildcard and
        non-filterable `TIME_PERIOD` are unsupported. Optional `filters` use
        role/value lists or `ContainedIn`. Omit them for an unfiltered read.
        Supply `variableMeasured` through the `variables` parameter. A period
        string is exact. A sequence is a deduplicated
        first-seen OR-list. `LATEST`, empty values, and range operators are
        rejected before HTTP.

        Query strings over `url_budget_bytes` split across concurrent chunks.
        Components are unioned in chunk-plan order with duplicate values
        removed. A multi-chunk result has `raw={}`. `max_values` caps the
        requested component's union. `max_bytes` caps each body and the
        cumulative bytes. Caps raise `SdmxCapExceededError`. `deadline` is an
        absolute monotonic bound over the full read. `read_seconds` also bounds
        it, counted from when its first GET has a slot, so a wait for a slot
        does not count. Either expiry raises `TimeoutError`.

        Raises `SdmxQueryError` for empty or duplicate variables, invalid
        component/filter keys, reserved filter characters, or an oversized
        variable. Unsupported time filters raise `SdmxUnsupportedFilterError`.
        Non-2xx responses raise typed `SdmxHttpError` subclasses, transport
        failures raise `SdmxTransportError`, and malformed 2xx bodies raise
        `SdmxResponseError` with the upstream status.
        """
        if not variables:
            raise SdmxQueryError("availability() requires at least one variable")
        validate_component_id(component, what="availability component")
        if filters and "variableMeasured" in filters:
            raise SdmxQueryError(
                "availability() filters must not include 'variableMeasured'; "
                "pass it via the variables parameter instead"
            )
        self._requests.begin()
        try:
            chunks = plan_availability_chunks(
                variables=variables,
                filters=filters,
                time_period=time_period,
                url_budget_bytes=self._url_budget_bytes,
            )
            deadline = bounded_deadline(deadline)
            guard = (
                DeadlineGuard(deadline, window_seconds=read_seconds)
                if deadline is not None or read_seconds is not None
                else None
            )
            if len(chunks) == 1:
                try:
                    components, raw, _bytes_read = self._fetch_availability_chunk(
                        variables=chunks[0],
                        component=component,
                        filters=filters,
                        time_period=time_period,
                        max_bytes=max_bytes,
                        guard=guard,
                    )
                    if max_values is not None:
                        value_count = len(components.get(component, ()))
                        if value_count > max_values:
                            raise SdmxCapExceededError(
                                f"SDMX /availability read exceeded the value cap of "
                                f"{max_values} (observed {value_count} values)",
                                cap_kind="values",
                                cap=max_values,
                                observed=value_count,
                            )
                    return SdmxAvailabilityResult(components=components, raw=raw)
                finally:
                    if guard is not None:
                        guard.cancel()
            return self._chunked_availability(
                chunks,
                component=component,
                filters=filters,
                time_period=time_period,
                max_values=max_values,
                max_bytes=max_bytes,
                guard=guard,
            )
        finally:
            self._requests.end()

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]:
        """`availability`'s values for `component` alone, in its order."""
        result = self.availability(
            variables=variables,
            component=component,
            filters=filters,
            max_values=max_values,
            max_bytes=max_bytes,
            deadline=deadline,
            read_seconds=read_seconds,
        )
        return list(result.components.get(component, ()))

    def _fetch_availability_chunk(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None,
        time_period: str | Sequence[str] | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
        slot: TotalSlotLease | None = None,
    ) -> tuple[Mapping[str, tuple[str, ...]], dict, int]:
        """Fetch, cap, and parse one `/availability` chunk.

        Returns its component map, raw body, and decoded bytes read. Each
        chunk is capped at the caller's `max_bytes`. The coordinator checks
        cumulative bytes and value unions as chunks land. This method reads
        the full body before returning.

        By default it acquires the GET slot itself. With `slot`, the
        coordinator's lease has the slot until the worker settles. A guard
        bounds slot acquisition and the request deadline.
        """
        params = {"c[variableMeasured]": or_list("variableMeasured", variables)}
        if filters:
            params.update(entity_params(filters))
        if time_period is not None:
            params["c[TIME_PERIOD]"] = availability_time_period_param(time_period)
        path = f"{_AVAILABILITY_PATH_PREFIX}/{component}"

        with slot_lease(self._total_semaphore, guard, slot), timed_read("sdmx/availability"):
            try:
                if guard is not None:
                    guard.open_window()
                    guard.preflight()
                request_timeout = (
                    self._timeout if guard is None else min(self._timeout, guard.remaining())
                )
                with self._client.stream(
                    "GET",
                    path,
                    params=params,
                    headers={"Accept": _ACCEPT_AVAILABILITY_JSON},
                    timeout=request_timeout,
                ) as response:
                    if guard is not None:
                        guard.arm(response)
                    try:
                        if not response.is_success:
                            raise_for_non_success(response, guard=guard, max_bytes=max_bytes)
                        reader = CappedByteReader(
                            response, max_bytes=max_bytes, deadline_guard=guard
                        )
                        raw_bytes = read_availability_body(
                            reader, response, component=component, max_bytes=max_bytes
                        )
                        if guard is not None:
                            guard.check()
                        body = parse_availability_json_bytes(
                            raw_bytes, upstream_status=response.status_code
                        )
                        try:
                            result = parse_availability_json(body)
                        except SdmxResponseError as exc:
                            raise SdmxResponseError(
                                str(exc), upstream_status=response.status_code
                            ) from exc
                        return result.components, result.raw, reader.bytes_read
                    finally:
                        if guard is not None:
                            guard.disarm(response)
            except httpx.RequestError as exc:
                if guard is not None and guard.stopped.is_set():
                    # Closing an aborted response raises `RequestError`. Treat it as a stop marker.
                    raise ReadStoppedError() from exc
                if guard is not None:
                    guard.raise_if_expired(exc)
                raise SdmxTransportError(f"SDMX transport error calling {path!r}: {exc}") from exc

    def _chunked_availability(
        self,
        chunks: Sequence[tuple[str, ...]],
        *,
        component: str,
        filters: Mapping[str, EntityFilter] | None,
        time_period: str | Sequence[str] | None,
        max_values: int | None,
        max_bytes: int | None,
        guard: DeadlineGuard | None,
    ) -> SdmxAvailabilityResult:
        """Fetch multiple chunks concurrently and union component values in plan order.

        `max_values` applies to the deduplicated union for `component`.
        `max_bytes` caps each response and the cumulative read. Incremental
        checks limit over-read to `chunk_concurrency - 1` chunks. A worker's
        byte-cap error reports a lower bound under concurrency. The result's
        `raw` is `{}` because a chunked read has no single response body. Keep
        `url_budget_bytes` small relative to `max_bytes` for a tighter byte bound.

        The coordinator acquires each GET slot before submission and assigns
        it to a future lease. Completed siblings wake slot waits. Any genuine
        failure aborts the read immediately. The reported failure is the
        earliest in plan order. Armed responses close, while workers stalled
        in transport setup drain in the background with their leases active.
        The abort path cancels queued futures without waiting for those
        workers. A shared guard enforces the whole-read deadline and sibling
        cancellation, including when no deadline is set.
        """
        if guard is None:
            guard = DeadlineGuard(None)
        max_workers = max(1, min(self._chunk_concurrency, len(chunks)))
        controller = ConcurrentChunkRead(
            self._requests, self._total_semaphore, guard, max_workers=max_workers
        )
        seen: dict[str, set[str]] = {}
        union: dict[str, list[str]] = {}

        def fetch(
            chunk: tuple[str, ...], slot: TotalSlotLease
        ) -> tuple[Mapping[str, tuple[str, ...]], dict, int]:
            return self._fetch_availability_chunk(
                variables=chunk,
                component=component,
                filters=filters,
                time_period=time_period,
                guard=guard,
                max_bytes=max_bytes,
                slot=slot,
            )

        def land(landed: tuple[Mapping[str, tuple[str, ...]], dict, int], bytes_so_far: int) -> int:
            chunk_components, _raw, bytes_read = landed
            # Checked per landed chunk, in the order bytes then values,
            # before merging (see the docstring above): the incremental
            # check bounds the overread to `chunk_concurrency - 1`.
            bytes_so_far += bytes_read
            if max_bytes is not None and bytes_so_far > max_bytes:
                raise SdmxCapExceededError(
                    f"SDMX /availability read exceeded the byte cap of {max_bytes} "
                    f"(observed {bytes_so_far} bytes before aborting)",
                    cap_kind="bytes",
                    cap=max_bytes,
                    observed=bytes_so_far,
                )
            for comp_id, values in chunk_components.items():
                comp_seen = seen.setdefault(comp_id, set())
                comp_union = union.setdefault(comp_id, [])
                for value in values:
                    if value not in comp_seen:
                        comp_seen.add(value)
                        comp_union.append(value)
            if max_values is not None:
                value_count = len(union.get(component, ()))
                if value_count > max_values:
                    raise SdmxCapExceededError(
                        f"SDMX /availability read exceeded the value cap of "
                        f"{max_values} (observed {value_count} values)",
                        cap_kind="values",
                        cap=max_values,
                        observed=value_count,
                    )
            return bytes_so_far

        try:
            controller.run(chunks, fetch=fetch, land=land)
        except BaseException:
            # Abort open responses and cancel queued futures without joining workers
            # stalled before headers. Those workers retain their leases until they settle.
            controller.finish(aborted=True)
            raise
        controller.finish(aborted=False)
        return SdmxAvailabilityResult(
            components={comp_id: tuple(values) for comp_id, values in union.items()},
            raw={},
        )
