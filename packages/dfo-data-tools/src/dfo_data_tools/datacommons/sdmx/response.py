from __future__ import annotations

import io
import json
import re
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

import httpx
import pyarrow as pa

from dfo_data_tools.datacommons.sdmx.deadline import DeadlineGuard
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxContainmentFilterError,
    SdmxHttpError,
    SdmxIncompatibleVariablesError,
    SdmxMissingFilterError,
    SdmxResponseError,
    SdmxRoleCeilingError,
    SdmxUnexpectedResponseShapeError,
    SdmxUnsupportedFilterError,
)
from dfo_data_tools.datacommons.sdmx.results import (
    SdmxObservation,
    iter_data_csv_batches,
    iter_data_csv_rows,
    observation_schema,
    parse_availability_json,
)
from dfo_data_tools.platform.telemetry.timings import count

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer


# Some deployments return HTTP 200 `{}` on `/data` before Envoy routes SDMX.
# This marker makes `data()` reject that response as `SdmxResponseError`.
_CSV_CONTENT_TYPE_MARKER = "csv"


# Content-Type marker for HTML challenge pages in place of mixer error JSON.
_HTML_CONTENT_TYPE_MARKER = "html"


# The mixer sends `application/vnd.sdmx.structure+json;version=2.0.0` on `/availability`.
_JSON_CONTENT_TYPE_MARKER = "json"


# A whole string, a string the end of the bytes cuts, or a structural character.
_JSON_TOKEN = re.compile(rb'"[^"\\]*+(?:\\.[^"\\]*+)*+(?:"|\\?\Z)|[\[\]{},]', re.DOTALL)


# An `/availability` answer nests 10 brackets. The bound keeps a body that is
# none from exhausting the JSON parser's stack.
_AVAILABILITY_MAX_DEPTH = 32


# More bytes than one listed value takes. A dcid has some tens.
_LONGEST_ELEMENT = 1024


# Match upstream gRPC message substrings to typed HTTP errors, in order.
_ERROR_SUBSTRING_MAP: tuple[tuple[tuple[str, ...], type[SdmxHttpError]], ...] = (
    (("missing required SDMX component filter",), SdmxMissingFilterError),
    (("require containedInPlace+ and typeOf",), SdmxContainmentFilterError),
    (("incompatible observationProperties",), SdmxIncompatibleVariablesError),
    (("max supported entity slots is",), SdmxRoleCeilingError),
    (
        ("unsupported SDMX component filter", "unsupported SDMX availability component"),
        SdmxUnsupportedFilterError,
    ),
)


# PyArrow requires rows to fit within two blocks. 64 KiB is the smallest
# power of two above the renderers' 32,767-character Excel cell cap.
# `open_csv()` primes about 34 blocks of read-ahead regardless of threads,
# bounding early over-read to roughly 2.2 MiB.
STREAM_BATCH_BLOCK_SIZE = 1 << 16


def raise_for_non_success(
    response: httpx.Response,
    *,
    guard: DeadlineGuard | None,
    max_bytes: int | None = None,
) -> None:
    """Read a non-2xx response and raise its typed error.

    Error bodies obey `max_bytes` and the absolute deadline. Error mapping
    consumes the bytes collected by the capped reader.
    """
    try:
        raw_bytes = CappedByteReader(response, max_bytes=max_bytes, deadline_guard=guard).readall()
    except BaseException as exc:
        if guard is not None:
            guard.raise_if_expired(exc)
        raise
    if guard is not None:
        guard.check()
    raise _typed_http_error(response, raw_bytes=raw_bytes)


def _typed_http_error(response: httpx.Response, *, raw_bytes: bytes) -> SdmxHttpError:
    unexpected_shape = _unexpected_shape_error(response, raw_bytes=raw_bytes)
    if unexpected_shape is not None:
        return unexpected_shape
    message = _upstream_message(response, raw_bytes=raw_bytes)
    for substrings, error_cls in _ERROR_SUBSTRING_MAP:
        if any(substring in message for substring in substrings):
            return error_cls(message, upstream_status=response.status_code)
    return SdmxHttpError(message, upstream_status=response.status_code)


def _unexpected_shape_error(
    response: httpx.Response, *, raw_bytes: bytes
) -> SdmxUnexpectedResponseShapeError | None:
    """Recognize HTML challenge pages when the content type is HTML and JSON parsing fails."""
    content_type = response.headers.get("content-type", "")
    if _HTML_CONTENT_TYPE_MARKER not in content_type.lower():
        return None
    try:
        json.loads(raw_bytes)
    except ValueError:
        pass
    else:
        return None
    snippet = _response_text(response, raw_bytes=raw_bytes)[:200]
    return SdmxUnexpectedResponseShapeError(
        f"SDMX request failed with status {response.status_code} and content-type "
        f"{content_type!r}, not the transcoded-gRPC JSON error shape -- body starts "
        f"with {snippet!r}",
        upstream_status=response.status_code,
    )


def stream_rows(
    response: httpx.Response,
    *,
    max_rows: int | None,
    max_bytes: int | None,
    deadline_guard: DeadlineGuard | None = None,
) -> tuple[tuple[str, ...], Iterator[SdmxObservation], CappedByteReader]:
    """Resolve the header eagerly and return lazy, row-capped streaming output.

    Preserve line terminators in `TextIOWrapper` so `csv.reader` can rejoin
    quoted-field newlines. `max_bytes` is enforced while bytes arrive and can
    trip on the header. `max_rows` is checked one row at a time. Both raise
    `SdmxCapExceededError`. The returned reader exposes bytes consumed for
    chunk merging.
    """
    capped = CappedByteReader(
        response, max_bytes=max_bytes, deadline_guard=deadline_guard, require_line_end=True
    )
    reader = io.TextIOWrapper(capped, encoding="utf-8", newline="")
    try:
        roles, rows = iter_data_csv_rows(reader)
    except UnicodeDecodeError as exc:
        raise SdmxResponseError(
            f"SDMX /data response body contained malformed UTF-8: {exc}"
        ) from exc

    def _capped_rows() -> Iterator[SdmxObservation]:
        read = 0
        try:
            for row in rows:
                read += 1
                if max_rows is not None and read > max_rows:
                    raise SdmxCapExceededError(
                        f"SDMX /data read exceeded the row cap of {max_rows} "
                        f"(observed {read} rows before aborting)",
                        cap_kind="rows",
                        cap=max_rows,
                        observed=read,
                    )
                yield row
        except UnicodeDecodeError as exc:
            raise SdmxResponseError(
                f"SDMX /data response body contained malformed UTF-8: {exc}",
                upstream_status=response.status_code,
            ) from exc
        except SdmxResponseError as exc:
            # Attach the response status to lazy row-parse errors.
            raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc
        finally:
            # As `stream_batches` counts them.
            count("sdmx_rows", read)

    return roles, _capped_rows(), capped


def stream_batches(
    response: httpx.Response,
    *,
    max_rows: int | None,
    max_bytes: int | None,
    deadline_guard: DeadlineGuard | None = None,
) -> tuple[tuple[str, ...], Iterator[pa.RecordBatch], CappedByteReader]:
    """Resolve the header eagerly and return lazy, batch-capped Arrow output.

    PyArrow reads the capped byte stream directly and reports malformed
    UTF-8 as `ArrowInvalid`. The parser maps it and column-count errors to
    `SdmxResponseError`. Byte caps apply as chunks arrive. Row caps are
    checked at each batch's end and can overshoot by one batch.
    """
    source = CappedByteReader(
        response, max_bytes=max_bytes, deadline_guard=deadline_guard, require_line_end=True
    )
    roles, batches = iter_data_csv_batches(source, block_size=STREAM_BATCH_BLOCK_SIZE)

    def _capped_batches() -> Iterator[pa.RecordBatch]:
        cumulative = 0
        try:
            for batch in batches:
                cumulative += batch.num_rows
                # Every row read, kept or not, on the door's timings, beside the rows a build
                # keeps (`dfo_apis.datasets.serving.reads.serve`), so its line states the fetch's filter ratio.
                count("sdmx_rows", batch.num_rows)
                if max_rows is not None and cumulative > max_rows:
                    raise SdmxCapExceededError(
                        f"SDMX /data read exceeded the row cap of {max_rows} "
                        f"(observed {cumulative} rows before aborting)",
                        cap_kind="rows",
                        cap=max_rows,
                        observed=cumulative,
                    )
                yield batch
        except SdmxResponseError as exc:
            # Attach the response status to lazy batch-parse errors.
            raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc

    return roles, _capped_batches(), source


def check_expected_roles(
    roles: tuple[str, ...],
    expected_roles: tuple[str, ...],
    *,
    variables: Sequence[str],
    upstream_status: int | None,
) -> None:
    """Require matching role sets. Mismatches raise `SdmxResponseError` with both differences.

    Order is ignored for comparison. The caller's supplied order is used in
    output, so matching batches only need column reordering.
    """
    reported = set(roles)
    expected = set(expected_roles)
    if reported == expected:
        return
    detail = []
    unexpected = sorted(reported - expected)
    if unexpected:
        detail.append(f"unexpected role(s) {unexpected!r}")
    missing = sorted(expected - reported)
    if missing:
        detail.append(f"missing role(s) {missing!r}")
    raise SdmxResponseError(
        f"SDMX response for variables {list(variables)!r} declared role(s) "
        f"{sorted(reported)!r}, {' and '.join(detail)}, against the "
        f"caller-supplied roles={sorted(expected)!r}",
        upstream_status=upstream_status,
    )


def reproject_batch(batch: pa.RecordBatch, roles: tuple[str, ...]) -> pa.RecordBatch:
    """Rebuild a chunk's batch on the union schema, looking up columns by name.

    Missing roles become all-null columns. Name lookup preserves values when
    chunks declare roles in different orders.
    """
    schema = observation_schema(roles)
    names = frozenset(batch.schema.names)
    arrays = [
        batch.column(name) if name in names else pa.nulls(batch.num_rows, type=pa.string())
        for name in schema.names
    ]
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def rescale_chunk_cap_error(
    exc: SdmxCapExceededError,
    *,
    max_rows: int | None,
    max_bytes: int | None,
    rows_so_far: int,
    bytes_so_far: int,
) -> SdmxCapExceededError:
    """Translate a chunk-local cap error to the caller's cumulative limit and count.

    A chunk cap can only trip when the matching caller limit is set.
    """
    if exc.cap_kind == "rows":
        assert max_rows is not None
        cap, observed = max_rows, rows_so_far + exc.observed
        message = f"SDMX /data read exceeded the row cap of {cap} (observed {observed} rows before aborting)"
    else:
        assert max_bytes is not None
        cap, observed = max_bytes, bytes_so_far + exc.observed
        message = f"SDMX /data read exceeded the byte cap of {cap} (observed {observed} bytes before aborting)"
    return SdmxCapExceededError(message, cap_kind=exc.cap_kind, cap=cap, observed=observed)


def rescale_worker_byte_cap_error(
    exc: SdmxCapExceededError, *, bytes_so_far: int
) -> SdmxCapExceededError:
    """Add already-landed bytes to a worker's byte-cap count.

    Under concurrency, unpopped chunks are excluded, so `observed` is a
    lower bound. Non-byte cap errors pass through unchanged.
    """
    if exc.cap_kind != "bytes":
        return exc
    cap = exc.cap
    observed = bytes_so_far + exc.observed
    message = f"SDMX /data or /availability read exceeded the byte cap of {cap} (observed {observed} bytes before aborting)"
    return SdmxCapExceededError(
        message, cap_kind="bytes", cap=cap, observed=observed, list_open=exc.list_open
    )


class CappedByteReader(io.RawIOBase):
    """Stream decoded response bytes and enforce `max_bytes` before parsing them.

    The counter includes headers and partial records. It is maintained here
    because `response.num_bytes_downloaded` misses pre-buffered bodies.
    `bytes_read` lets chunk mergers include the total into the next response.
    `pending` is what the last network chunk still holds, which after a cap error
    includes the bytes that passed the cap.

    With `require_line_end`, a non-empty body whose last byte is not a line
    feed raises `SdmxResponseError` at end of stream. The mixer ends every
    CSV record, the last included, with CRLF and does not send any `Content-Length`,
    so a body that stops mid-record is truncated. The CSV parser alone
    accepts a record cut inside its last field as a complete row.
    """

    # TextIOWrapper requires `.name`. Streamed responses have no filesystem path.
    name = "<sdmx-data-stream>"

    def __init__(
        self,
        response: httpx.Response,
        *,
        max_bytes: int | None,
        deadline_guard: DeadlineGuard | None = None,
        require_line_end: bool = False,
    ) -> None:
        self._chunks = response.iter_bytes()
        self._max_bytes = max_bytes
        self._deadline_guard = deadline_guard
        self._require_line_end = require_line_end
        self._last_byte = b""
        self._pending = b""
        self.bytes_read = 0

    @property
    def pending(self) -> bytes:
        return self._pending

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: WriteableBuffer, /) -> int:
        if not self._pending:
            if self._deadline_guard is not None:
                self._deadline_guard.check()
            try:
                self._pending = next(self._chunks)
            except StopIteration:
                if self._deadline_guard is not None:
                    self._deadline_guard.check()
                if self._require_line_end and self._last_byte not in (b"", b"\n"):
                    raise SdmxResponseError(
                        f"SDMX /data response body ended mid-record after {self.bytes_read} "
                        "bytes; the body is truncated"
                    ) from None
                return 0
            except BaseException as exc:
                if self._deadline_guard is not None:
                    self._deadline_guard.raise_if_expired(exc)
                raise
            if self._deadline_guard is not None:
                self._deadline_guard.check()
            if self._pending:
                self._last_byte = self._pending[-1:]
            self.bytes_read += len(self._pending)
            if self._max_bytes is not None and self.bytes_read > self._max_bytes:
                raise SdmxCapExceededError(
                    f"SDMX /data read exceeded the byte cap of {self._max_bytes} "
                    f"(observed {self.bytes_read} bytes before aborting)",
                    cap_kind="bytes",
                    cap=self._max_bytes,
                    observed=self.bytes_read,
                )
        view = memoryview(buffer)
        chunk, self._pending = self._pending[: len(view)], self._pending[len(view) :]
        view[: len(chunk)] = chunk
        return len(chunk)


def is_csv(response: httpx.Response) -> bool:
    return _CSV_CONTENT_TYPE_MARKER in response.headers.get("content-type", "").lower()


def check_csv_content_type(response: httpx.Response) -> None:
    if is_csv(response):
        return
    content_type = response.headers.get("content-type", "")
    raise SdmxResponseError(
        f"SDMX /data returned a 2xx response with content-type {content_type!r}, "
        "not SDMX-CSV -- refusing to parse this as an empty result",
        upstream_status=response.status_code,
    )


def read_availability_body(
    reader: CappedByteReader, response: httpx.Response, *, component: str, max_bytes: int | None
) -> bytes:
    """The whole body of a 2xx `/availability` response. A body past `max_bytes` raises
    `SdmxCapExceededError`, with `list_open` set when the response is JSON and its first
    `max_bytes` bytes stop in the list of `component` (`stops_in_values`)."""
    blocks: list[bytes] = []
    try:
        while block := reader.read(io.DEFAULT_BUFFER_SIZE):
            blocks.append(block)
    except SdmxCapExceededError as exc:
        if _JSON_CONTENT_TYPE_MARKER in response.headers.get("content-type", "").lower():
            kept = b"".join((*blocks, reader.pending))[:max_bytes]
            exc.list_open = stops_in_values(kept, component=component)
        raise
    return b"".join(blocks)


def stops_in_values(raw: bytes, *, component: str) -> bool:
    """Whether `raw`, the first bytes of a body, are the start of an `/availability` answer that
    stops inside the values of `component`.

    `raw` is cut after the last whole element of its innermost open array, a marker is added as
    the next element, and every open bracket is closed. The result has to be valid JSON,
    pass `parse_availability_json`, and list the marker under `component`. That proves that the
    bytes up to the cut are the answer's own structure and that the list had not ended there. A
    component's `id` has to come before its `values`, as the mixer sends it: a list whose `id`
    is still to come is not shown to be the component's. What follows the cut is at most
    `_LONGEST_ELEMENT` bytes, taken to be the start of the next element. Nothing is known of the
    bytes past `raw`."""
    # Each open bracket, with where the last whole element or member inside it ends.
    opened: list[tuple[bytes, int | None]] = []
    for token in _JSON_TOKEN.finditer(raw):
        match token[0]:
            case b"[" | b"{" as bracket:
                opened.append((bracket, None))
                if len(opened) > _AVAILABILITY_MAX_DEPTH:
                    return False
            case b"]" | b"}":
                if not opened:
                    return False
                opened.pop()
            case b",":
                if not opened:
                    return False
                opened[-1] = (opened[-1][0], token.start())
    while opened and opened[-1][0] == b"{":
        opened.pop()
    if not opened or (end := opened[-1][1]) is None or len(raw) - end > _LONGEST_ELEMENT:
        return False
    closing = b"".join(b"]" if bracket == b"[" else b"}" for bracket, _ in reversed(opened))
    marker = "<cut>"
    try:
        body = json.loads(raw[:end] + b"," + json.dumps(marker).encode() + closing)
        values = parse_availability_json(body).components.get(component, ())
    except (ValueError, SdmxResponseError):
        return False
    return values[-1:] == (marker,)


def parse_availability_json_bytes(raw: bytes, *, upstream_status: int) -> dict:
    """Decode an already byte-capped `/availability` body and require a JSON object."""
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise SdmxResponseError(
            f"SDMX availability returned a 2xx response that isn't valid JSON: {exc}",
            upstream_status=upstream_status,
        ) from exc
    if not isinstance(body, dict):
        raise SdmxResponseError(
            f"SDMX availability returned a 2xx response whose JSON body is not an object: {body!r}",
            upstream_status=upstream_status,
        )
    return body


def _response_text(response: httpx.Response, *, raw_bytes: bytes) -> str:
    """Decode already-bounded response bytes as httpx would for `.text`."""
    return raw_bytes.decode(response.encoding or "utf-8", errors="replace")


def _upstream_message(response: httpx.Response, *, raw_bytes: bytes) -> str:
    """Return the transcoded gRPC message or the response body text as fallback."""
    try:
        body = json.loads(raw_bytes)
    except ValueError:
        return _response_text(response, raw_bytes=raw_bytes)
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return body["message"]
    return _response_text(response, raw_bytes=raw_bytes)
