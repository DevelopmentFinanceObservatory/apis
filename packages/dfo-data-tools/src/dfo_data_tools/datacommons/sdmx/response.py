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


# Rejects the HTTP 200 `{}` that `/data` returns before Envoy routes SDMX.
_CSV_CONTENT_TYPE_MARKER = "csv"


_HTML_CONTENT_TYPE_MARKER = "html"


_JSON_CONTENT_TYPE_MARKER = "json"


_JSON_TOKEN = re.compile(rb'"[^"\\]*+(?:\\.[^"\\]*+)*+(?:"|\\?\Z)|[\[\]{},]', re.DOTALL)


# Keeps a body that is no answer from exhausting the JSON parser's stack.
_AVAILABILITY_MAX_DEPTH = 32


# More bytes than one listed value takes.
_LONGEST_ELEMENT = 1024


# Order matters: the first match wins.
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


# PyArrow requires a row to fit within two blocks, and an Excel cell can take 32,767 characters.
STREAM_BATCH_BLOCK_SIZE = 1 << 16


def raise_for_non_success(
    response: httpx.Response,
    *,
    guard: DeadlineGuard | None,
    max_bytes: int | None = None,
) -> None:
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

    Line terminators must be preserved so `csv.reader` can rejoin quoted newlines.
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
            raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc
        finally:
            count("sdmx_rows", read)

    return roles, _capped_rows(), capped


def stream_batches(
    response: httpx.Response,
    *,
    max_rows: int | None,
    max_bytes: int | None,
    deadline_guard: DeadlineGuard | None = None,
) -> tuple[tuple[str, ...], Iterator[pa.RecordBatch], CappedByteReader]:
    """Resolve the header eagerly and return lazy, capped Arrow output.

    The row cap is checked at each batch's end and can overshoot by one batch.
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
                # Every row read counts, kept or not, so the fetch's filter ratio can be seen.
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
            raise SdmxResponseError(str(exc), upstream_status=response.status_code) from exc

    return roles, _capped_batches(), source


def check_expected_roles(
    roles: tuple[str, ...],
    expected_roles: tuple[str, ...],
    *,
    variables: Sequence[str],
    upstream_status: int | None,
) -> None:
    """Require matching role sets, ignoring order."""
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
    """Rebuild a batch on the union schema by column name, since chunks order roles differently."""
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
    """Add landed bytes to a worker's byte-cap count; `observed` stays a lower bound."""
    if exc.cap_kind != "bytes":
        return exc
    cap = exc.cap
    observed = bytes_so_far + exc.observed
    message = f"SDMX /data or /availability read exceeded the byte cap of {cap} (observed {observed} bytes before aborting)"
    return SdmxCapExceededError(
        message, cap_kind="bytes", cap=cap, observed=observed, list_open=exc.list_open
    )


class CappedByteReader(io.RawIOBase):
    """Stream decoded response bytes, enforcing `max_bytes` before parsing.

    Counted here because `num_bytes_downloaded` misses pre-buffered bodies. With `require_line_end`,
    a body not ending in a line feed raises: the mixer sends no `Content-Length`, and a row cut
    inside its last field would parse as complete.
    """

    # `TextIOWrapper` requires `.name`.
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
    """The whole 2xx `/availability` body, setting `list_open` when a capped one stops in its list."""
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
    """Whether `raw`, the start of an `/availability` answer, stops inside `component`'s values.

    `raw` is cut after the last whole element, closed with a marker and parsed, which proves the
    list had not ended. A component's `id` must precede its `values`, as the mixer sends it.
    """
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
    return raw_bytes.decode(response.encoding or "utf-8", errors="replace")


def _upstream_message(response: httpx.Response, *, raw_bytes: bytes) -> str:
    try:
        body = json.loads(raw_bytes)
    except ValueError:
        return _response_text(response, raw_bytes=raw_bytes)
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return body["message"]
    return _response_text(response, raw_bytes=raw_bytes)
