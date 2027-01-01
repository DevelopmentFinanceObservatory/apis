"""The stored CSV of a version with only the asked columns, for route 11's `columns=`. Nothing of it
is stored. Columns a row cannot be read right without are always kept.
"""

from __future__ import annotations

import asyncio
import csv
import io
import time
import weakref
from codecs import BOM_UTF8
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from contextlib import ExitStack
from typing import Any, BinaryIO

import anyio
import pyarrow as pa
from dfo_frame_grammar.columnar import array_kernel, scalar_kernel
from fastapi import Response
from fastapi.responses import StreamingResponse
from pyarrow.csv import ConvertOptions, ParseOptions, ReadOptions, read_csv
from starlette.concurrency import run_in_threadpool
from starlette.types import Message, Receive, Scope, Send

from dfo_apis.datasets.serving.builds.files import droppable_columns
from dfo_apis.datasets.serving.builds.keeping import file_location
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.head import read_method
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_data_tools.platform.web.unfinished import mark_unfinished

BLOCK_BYTES = 1 << 20
SEND_STALL_SECONDS = 30.0
STREAM_SECONDS = 600.0
"""Under the service's request timeout."""
RETRY_AFTER_SECONDS = 10
NAMED_AT_MOST = 5

_EOL = b"\r\n"


class StoredFileDiffers(RuntimeError):
    """The stored file has another size than the version records."""


def asked_columns(columns: str, *, file_format: str) -> tuple[str, ...]:
    """Raises `ProblemError` (`400 request_invalid`) for an empty name or a format but csv."""
    if file_format != "csv":
        raise _invalid(f"format={file_format} has every column. Choose columns with format=csv.")
    names = tuple(columns.split(","))
    if not all(names):
        raise _invalid("columns is a comma-separated list of column names, none of them empty.")
    return names


def _invalid(detail: str) -> ProblemError:
    return ProblemError("request_invalid", detail=detail, parameter="columns")


def _kept(header: Sequence[str], asked: Sequence[str]) -> list[str]:
    """Raises `ProblemError` (`400 request_invalid`) for a name `header` does not have."""
    if unknown := [name for name in dict.fromkeys(asked) if name not in header]:
        named = unknown[:NAMED_AT_MOST]
        more = f" and {len(unknown) - len(named)} more" if len(unknown) > len(named) else ""
        raise _invalid(
            f"The version has no column {', '.join(named)}{more}. Its columns: {', '.join(header)}."
        )
    left_out = droppable_columns(header) - set(asked)
    return [name for name in header if name not in left_out]


def _whole_rows(source: BinaryIO, *, size: int) -> Generator[bytes]:
    """`source` in parts of whole rows.

    `pyarrow.csv.open_csv` also splits rows, but reads ahead on another thread, which can outlast
    the open file.

    Raises:
        StoredFileDiffers: before the end, where the bytes read are not `size`.
    """
    held = b""
    read = 0
    odd = False
    while block := source.read(BLOCK_BYTES):
        read += len(block)
        if read > size:
            break
        new = max(len(held) - 1, 0)
        held += block
        odd ^= block.count(b'"') % 2 == 1
        if end := _last_row_end(held, start=new, odd=odd):
            yield held[:end]
            held = held[end:]
    if read != size:
        raise StoredFileDiffers(f"read {read} bytes of a file recorded with {size}")
    if held:
        yield held


def _last_row_end(held: bytes, *, start: int, odd: bool) -> int:
    """A line end inside a quoted cell follows an odd number of quotes. `odd` says whether `held`
    has one.
    """
    upto = len(held)
    while (at := held.rfind(_EOL, start, upto)) >= 0:
        odd ^= held.count(b'"', at, upto) % 2 == 1
        if not odd:
            return at + len(_EOL)
        upto = at
    return 0


def _written(cells: pa.Array) -> pa.Array:
    """`pyarrow.csv`'s writer quotes every text, so quote here as `csv.writer` does."""
    special = array_kernel("match_substring_regex", cells, '[",\r\n]')
    doubled = array_kernel("replace_substring", cells, '"', '""')
    return array_kernel("if_else", special, _joined('"', doubled, '"', separator=""), cells)


def _joined(*cells: pa.Array | str, separator: str) -> pa.Array:
    return array_kernel("binary_join_element_wise", *cells, separator)


def _cut(rows: bytes, *, header: Sequence[str], kept: Sequence[str]) -> bytes:
    if not rows:
        return b""
    # The reader drops one byte order mark at the start of what it is given.
    table = read_csv(
        io.BytesIO(BOM_UTF8 + rows),
        read_options=ReadOptions(
            column_names=list(header), block_size=len(rows) + len(BOM_UTF8) + 1, use_threads=False
        ),
        parse_options=ParseOptions(newlines_in_values=True),
        convert_options=ConvertOptions(
            include_columns=list(kept), column_types=dict.fromkeys(kept, pa.string())
        ),
    )
    columns = [column.combine_chunks() for column in table.columns]
    # A cell that needs quotes has them in the stored file too.
    if b'"' in rows:
        columns = [_written(column) for column in columns]
    last = _joined(columns[-1], _EOL.decode(), separator="")
    lines = _joined(*columns[:-1], last, separator=",")
    length = scalar_kernel("sum", array_kernel("binary_length", lines)).as_py()
    data = lines.buffers()[2]
    return b"" if data is None else data.slice(0, length).to_pybytes()


def cut_csv(source: BinaryIO, *, size: int, asked: Sequence[str]) -> Generator[bytes]:
    """The names are checked here, before any part is made.

    Raises:
        ProblemError: `400 request_invalid` for a name the file does not have.
        StoredFileDiffers: here or as a part is read, where the bytes read are not `size`.
    """
    parts = _whole_rows(source, size=size)
    line, _, rest = next(parts, b"").partition(_EOL)
    (header,) = csv.reader([line.decode()])
    kept = _kept(header, asked)
    written = io.StringIO(newline="")
    csv.writer(written).writerow(kept)

    def cut() -> Generator[bytes]:
        yield written.getvalue().encode() + _cut(rest, header=header, kept=kept)
        for rows in parts:
            yield _cut(rows, header=header, kept=kept)

    return cut()


async def _in_turn(blocks: Generator[bytes], turn: asyncio.Lock) -> AsyncGenerator[bytes]:
    """Keep the turn for as long again as each block took, so all streams use at most half a
    processor, and release it before sending, so a slow reader does not block other streams.
    """
    while True:
        async with turn:
            started = time.monotonic()
            block = await run_in_threadpool(lambda: next(blocks, b""))
            await anyio.sleep(time.monotonic() - started)
        if not block:
            return
        yield block


class ColumnsStream(StreamingResponse):
    """A stalled send, an overlong stream or a failed read raises, so the body ends unfinished. The
    first block is made before the `200`.
    """

    def __init__(
        self,
        blocks: AsyncGenerator[bytes],
        *,
        held: ExitStack[Any],
        headers: Mapping[str, str],
    ) -> None:
        super().__init__(blocks, media_type="text/csv", headers=headers)
        self._started = False
        self.release = weakref.finalize(self, held.close)

    async def stream_response(self, send: Send) -> None:
        async def accepted(message: Message) -> None:
            with anyio.fail_after(SEND_STALL_SECONDS):
                await send(message)

        start = {"type": "http.response.start", "status": 200, "headers": self.raw_headers}
        with anyio.fail_after(STREAM_SECONDS):
            async for block in self.body_iterator:
                if not self._started:
                    self._started = True
                    await accepted(start)
                await accepted({"type": "http.response.body", "body": block, "more_body": True})
            await accepted({"type": "http.response.body", "body": b"", "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
            if not self._started:
                # The client left before the first block. Without an answer `BaseHTTPMiddleware`
                # raises, and the log reports a service fault.
                mark_unfinished(scope)
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        except BaseException:
            if self._started:
                mark_unfinished(scope)
            raise
        finally:
            self.release()


def selected_csv(
    runtime: DatasetsRuntime,
    version: Version,
    recorded: RecordedFile,
    *,
    caller: V2Caller,
    asked: Sequence[str],
) -> Response:
    """The names are checked before a slot is taken, and a `HEAD` ends there.

    Raises:
        ProblemError: `400 request_invalid` for an unknown name, `503 capacity_exhausted` with no
            slot free, `429 allowance_exhausted` past the caller's files of the day.
        ObjectMissing: the bucket has no such file.
    """
    headers = {
        "Cache-Control": CacheClass.NO_STORE.cache_control,
        "Content-Disposition": (
            f'attachment; filename="{version.version_id}-selected-columns.csv"'
        ),
    }
    with ExitStack() as held:
        tier, name = file_location(version, "csv")
        source = held.enter_context(runtime.files.open(tier, name, size=recorded.bytes))
        blocks = cut_csv(source, size=recorded.bytes, asked=asked)
        if read_method() == "HEAD":
            return StreamingResponse(iter(()), media_type="text/csv", headers=headers)
        if not held.enter_context(runtime.column_streams.holding(caller.key)):
            raise ProblemError(
                "capacity_exhausted",
                detail="A caller has one download of chosen columns at a time, and an instance has "
                "a few in all. Ask again when one ends, or leave out columns for the whole file.",
                retry_after=RETRY_AFTER_SECONDS,
            )
        runtime.admission.count_file(caller)
        return ColumnsStream(
            _in_turn(blocks, runtime.column_turn), held=held.pop_all(), headers=headers
        )
