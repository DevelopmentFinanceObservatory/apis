"""HTTP client for the mixer's SDMX endpoints.

Values containing `+` or `,` are rejected, since the mixer reads them as filter syntax.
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

# Kept literal to avoid importing Search. WAF-fronted deployments can challenge it.
_DEFAULT_USER_AGENT = "dfo-apis (+https://github.com/DevelopmentFinanceObservatory/apis)"

# Fits large chunked reads within their deadline and httpx's default pool.
_DEFAULT_CHUNK_CONCURRENCY = 8

# Per-instance GET cap, shared by all methods and concurrent calls.
_DEFAULT_TOTAL_CONCURRENCY = 8


_TALLIED: Final = "dfo_sdmx_tallied"
_SENT_AT: Final = "dfo_sdmx_sent_at"


def _count_request(request: httpx.Request) -> None:
    count("sdmx_requests")
    request.extensions[_TALLIED] = note_sent()
    request.extensions[_SENT_AT] = perf_counter()


def _time_response(response: httpx.Response) -> None:
    extensions = response.request.extensions
    if (tallied := extensions.get(_TALLIED)) is not None:
        tallied.answered((perf_counter() - extensions[_SENT_AT]) * 1000)


def _continue_trace(request: httpx.Request) -> None:
    request.headers.update(outbound_trace_headers())


@dataclass(frozen=True, slots=True)
class _BufferedChunk:
    """One fully read `/data` chunk."""

    roles: tuple[str, ...]
    rows: tuple[SdmxObservation, ...]
    bytes_read: int


class SdmxClient:
    """Sync client for the mixer's `/data` and `/availability` endpoints.

    Query strings over `url_budget_bytes` are split and merged. With `hedge_after`, a `/data`
    request with no response headers by then is sent once more: the first success or non-retryable
    client error decides the race, and other failures wait for the other send. `/availability`
    requests are sent once.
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
        return self._url_budget_bytes

    def source_key(self) -> str:
        return str(self._client.base_url)

    def close(self) -> None:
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

        `time_period` is the only time filter, since the deployment ignores standard SDMX time
        parameters. `"LATEST"` is one row per variable, entity and facet series. The mixer has no
        row cap, so `max_rows` and `max_bytes` default to none. `deadline` is a `time.monotonic()`
        value for the whole read.

        Raises `SdmxQueryError` before HTTP, then `SdmxHttpError`, `SdmxTransportError`,
        `SdmxResponseError` or `SdmxCapExceededError`.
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
        """Fetch chunks on a bounded pool and merge them in plan order.

        Totals are checked as chunks land, which bounds over-read to `chunk_concurrency - 1` chunks.
        Each total-concurrency slot is acquired before submission and kept until its worker settles.
        An abort does not join workers stalled before response headers.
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
            # Workers stalled before headers keep their leases until they settle.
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
        """Read one chunk fully on a worker. `max_bytes` caps this response alone."""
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

        Chunks are read one response at a time, so a large read cannot exhaust the connection pool.
        Unless `roles` is given, every chunk's header is read first, which doubles the requests. Row
        and byte caps apply across the whole read. Raises as `data()` does.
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
        """`stream_data()` yielding `RecordBatch` output.

        `max_rows` is checked per batch, so `observed` can exceed the cap by up to one batch.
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
        """Open one `/data` chunk and resolve its header before yielding `(roles, rows, reader)`."""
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
            # Keep the yield outside parse-error handling so row-consumption errors keep their type.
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
            # Keep the yield outside parse-error handling so batch-consumption errors keep their
            # type.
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
        """Read each chunk's header for the role union, with the bytes that took."""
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
        """Stream chunks in request order with cumulative caps, one response at a time."""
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
        """Stream chunk batches in request order, with null columns for roles a chunk lacks."""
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
        """Open one `/data` request, map errors and check its content type.

        `max_bytes` caps error bodies too. `slot` is a coordinator's lease; without one the slot is
        acquired here.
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

        The `all` wildcard, `TIME_PERIOD` as component, `LATEST` and range operators are rejected. A
        chunked result has `raw={}`. `read_seconds` counts from when the first GET has a slot.

        Raises `SdmxQueryError`, `SdmxUnsupportedFilterError`, `SdmxHttpError`,
        `SdmxTransportError`, `SdmxResponseError`, `SdmxCapExceededError` or `TimeoutError`.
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
        """Fetch, cap and parse one `/availability` chunk."""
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
        """Fetch chunks concurrently and union component values in plan order.

        `max_values` applies to the deduplicated union. Failure and slot handling follow the `data`
        read: abort at once and do not join workers stalled before headers.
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
            # Checked per landed chunk before merging, which bounds the over-read.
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
            # Workers stalled before headers keep their leases until they settle.
            controller.finish(aborted=True)
            raise
        controller.finish(aborted=False)
        return SdmxAvailabilityResult(
            components={comp_id: tuple(values) for comp_id, values in union.items()},
            raw={},
        )
