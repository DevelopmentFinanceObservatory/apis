"""Classify failures from direct writes to `dataset_store`.

`LiveVersionRecordWriter` and `LiveArtifactReferenceWriter` wrap driver
errors as `DatasetsStoreUnavailable`. SQLSTATE class determines whether a
failure is permanent. Transient writes retry safely because version inserts
and artefact-reference upserts are idempotent. Permanent errors map to
non-retryable 500 responses. Other failures map to retryable 503 responses.

A spec registry read or write that fails in its store raises
`SpecRegistryStoreError`, which maps to a retryable 503 response on every door.

A Datasets reader takes a version's stored frame through `read_stored_frame`, its rows
through `stored_frame_rows`, or one column's distinct cells through `stored_frame_distinct`
(after `stored_frame_row_count` has bounded them), and each refuses a stored frame that does not read as one with
`StoredFrameUnreadable`.

A read that decides whether a stored version may be served runs under `store_answering`, so a
store that cannot answer refuses the request.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager

import pg8000.exceptions
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import STATUS_COLUMN, Frame

from dfo_apis.stores.database.connection import default_is_broken
from dfo_apis.stores.database.errors import DatasetStoreError
from dfo_apis.stores.specs.errors import SpecRegistryStoreError
from dfo_data_tools.materialise.output import formats
from dfo_data_tools.platform.wire.problem import ProblemSpec
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate, store_failure_is_permanent


class DatasetsStoreUnavailable(Exception):
    """Safe summary of a store failure, with its SQLSTATE class.

    Wrap sites raise after leaving the driver's `except` block, so the
    The original exception and its bound SQL parameters stay out of caller
    and log text. `sqlstate` is `None` when the driver supplied none. The classifier
    maps permanent failures to non-retryable 500 and transient failures to
    retryable 503 responses. `connection_broken` says the connection itself failed
    (`dataset_store.default_is_broken`), so a retry on a fresh one can pass.
    """

    def __init__(
        self, message: str, *, sqlstate: str | None = None, connection_broken: bool = False
    ) -> None:
        self.sqlstate = sqlstate
        self.connection_broken = connection_broken
        super().__init__(message)


@contextmanager
def store_answering(action: str) -> Generator[None]:
    """Raise a failure of the store inside the block as `DatasetsStoreUnavailable`, which names
    `action` and leaves the driver's text out. Any other exception propagates."""
    try:
        yield
    except (DatasetStoreError, pg8000.exceptions.Error, OSError) as exc:
        failed = DatasetsStoreUnavailable(
            f"{action} failed",
            sqlstate=extract_sqlstate(exc),
            connection_broken=default_is_broken(exc),
        )
    else:
        return
    raise failed


class StoredFrameUnreadable(Exception):
    """A stored frame artefact does not read as a frame (`read_stored_frame`), a stored-artefact
    fault. It is classified by no door, so it answers `internal_error` as a stored canonical
    frame that does not decode does, and its message names only the digest."""

    def __init__(self, *, digest: str) -> None:
        self.digest = digest
        super().__init__(f"stored frame artifact_digest {digest!r} does not read as a frame")


@contextmanager
def _decoding(digest: str) -> Generator[None]:
    """Refuse a failure of the block to decode the stored frame at `digest` as
    `StoredFrameUnreadable`. `MemoryError`, which `pa.ArrowMemoryError` subclasses, says nothing
    about the bytes and propagates."""
    try:
        yield
    except MemoryError:
        raise
    except formats.STORED_FRAME_DECODE_ERRORS as exc:
        raise StoredFrameUnreadable(digest=digest) from exc


def read_stored_frame(data: bytes, *, media_type: str, digest: str) -> Frame:
    """A version's stored frame `data`, at `digest`, as a `Frame`: its frame1 document when
    `media_type` names one, read by `read_frame1`, else its canonical frame. The one way a
    Datasets reader reads a stored frame, so every door refuses the same artefact alike.

    Raises:
        StoredFrameUnreadable: The bytes do not decode as a stored frame (`_decoding`).
    """
    with _decoding(digest):
        return formats.read_stored_frame(data, media_type=media_type)


def stored_frame_row_count(data: bytes, *, media_type: str, digest: str) -> int | None:
    """The rows of a version's stored canonical frame `data`, at `digest`, from its Parquet
    metadata alone, with no cell decoded. `None` for a frame1 document, whose rows are known
    only once it is decoded.

    Raises:
        StoredFrameUnreadable: The bytes do not read as Parquet (`_decoding`).
    """
    if media_type == formats.FRAME1_MEDIA_TYPE:
        return None
    with _decoding(digest):
        return pq.ParquetFile(pa.BufferReader(data)).metadata.num_rows


def stored_frame_distinct(
    data: bytes, *, media_type: str, digest: str, column: str
) -> list[object]:
    """The distinct cells of `column` in a version's stored frame `data`, at `digest`: of its
    frame1 document read by `read_frame1`, or of its canonical frame's `column` alone.

    Raises:
        StoredFrameUnreadable: The bytes do not decode as a stored frame (`_decoding`).
    """
    with _decoding(digest):
        if media_type == formats.FRAME1_MEDIA_TYPE:
            cells = formats.read_frame1(data).table.column(column)
        else:
            cells = formats.read_canonical_frame_table(data, columns=[column]).column(column)
        if pa.types.is_dictionary(cells.type):
            cells = cells.cast(cells.type.value_type)
        return pc.unique(cells).to_pylist()


def stored_frame_rows(
    data: bytes, *, media_type: str, digest: str
) -> tuple[tuple[str, ...], Iterator[tuple[object, ...]]]:
    """The columns and rows of a version's stored frame `data`, at `digest`, without its
    `status` column: its frame1 document read by `read_frame1`, or its canonical frame read by
    `read_canonical_frame_table`, the check Presentation reads one by. The rows are built a
    slice at a time (`canonical_frame_rows`).

    Raises:
        StoredFrameUnreadable: The bytes do not decode as a stored frame (`_decoding`), when
            they are read or while the rows are built.
    """
    with _decoding(digest):
        if media_type == formats.FRAME1_MEDIA_TYPE:
            table = formats.read_frame1(data).table
        else:
            table = formats.read_canonical_frame_table(data)
    table = table.drop_columns(STATUS_COLUMN)
    return tuple(table.column_names), _readable_rows(formats.canonical_frame_rows(table), digest)


def _readable_rows(rows: Iterator[tuple[object, ...]], digest: str) -> Iterator[tuple[object, ...]]:
    """`rows`, with a cell that does not read raising `StoredFrameUnreadable` at `digest`."""
    with _decoding(digest):
        yield from rows


def classify_store_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, DatasetsStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return ProblemSpec(
                status=500,
                code="internal_error",
                detail="a datasets store write failed with a non-retryable cause",
                retryable=False,
                log=f"Datasets store write failed with a permanent cause: {exc}",
            )
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="a datasets store write failed; retry",
            retryable=True,
            log=f"Datasets store write failed: {exc}",
        )
    if isinstance(exc, SpecRegistryStoreError):
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="a spec registry store call failed; retry",
            retryable=True,
            log=f"Spec registry store call failed: {exc}",
        )
    return None
