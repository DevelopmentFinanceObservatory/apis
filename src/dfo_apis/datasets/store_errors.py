"""Classify store failures. Permanent SQLSTATE classes answer a non-retryable 500 and others a
retryable 503. A read that decides whether a stored version may be served runs under
`store_answering`, so a store that cannot answer refuses the request.
"""

from __future__ import annotations

from collections.abc import Generator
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
    """Safe summary of a store failure. Raise it after leaving the driver's `except` block, so that
    the exception and its bound SQL parameters stay out of caller and log text.
    """

    def __init__(
        self, message: str, *, sqlstate: str | None = None, connection_broken: bool = False
    ) -> None:
        self.sqlstate = sqlstate
        self.connection_broken = connection_broken
        super().__init__(message)


@contextmanager
def store_answering(action: str) -> Generator[None]:
    """Raise a store failure as `DatasetsStoreUnavailable` without the driver's text."""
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
    """A stored frame does not read as a frame. No door classifies it, so it answers
    `internal_error`, and its message names only the digest.
    """

    def __init__(self, *, digest: str) -> None:
        self.digest = digest
        super().__init__(f"stored frame artifact_digest {digest!r} does not read as a frame")


@contextmanager
def _decoding(digest: str) -> Generator[None]:
    """`MemoryError`, which `pa.ArrowMemoryError` subclasses, says nothing about the bytes and
    propagates.
    """
    try:
        yield
    except MemoryError:
        raise
    except formats.STORED_FRAME_DECODE_ERRORS as exc:
        raise StoredFrameUnreadable(digest=digest) from exc


def read_stored_frame(data: bytes, *, media_type: str, digest: str) -> Frame:
    """The one way a Datasets reader reads a stored frame, so every door refuses alike.

    Raises:
        StoredFrameUnreadable: the bytes do not decode.
    """
    with _decoding(digest):
        return formats.read_stored_frame(data, media_type=media_type)


def stored_frame_row_count(data: bytes, *, media_type: str, digest: str) -> int | None:
    """Rows from Parquet metadata alone, `None` for a frame1 document, which must be decoded.

    Raises:
        StoredFrameUnreadable: the bytes do not read as Parquet.
    """
    if media_type == formats.FRAME1_MEDIA_TYPE:
        return None
    with _decoding(digest):
        return pq.ParquetFile(pa.BufferReader(data)).metadata.num_rows


def stored_frame_distinct(
    data: bytes, *, media_type: str, digest: str, column: str
) -> list[object]:
    """Raises:
    StoredFrameUnreadable: the bytes do not decode.
    """
    with _decoding(digest):
        if media_type == formats.FRAME1_MEDIA_TYPE:
            cells = formats.read_frame1(data).table.column(column)
        else:
            cells = formats.read_canonical_frame_table(data, columns=[column]).column(column)
        if pa.types.is_dictionary(cells.type):
            cells = cells.cast(cells.type.value_type)
        return pc.unique(cells).to_pylist()


def stored_frame_table(data: bytes, *, media_type: str, digest: str) -> pa.Table:
    """The stored frame as a table without its `status` column, read by the check Presentation uses.

    Raises:
        StoredFrameUnreadable: the bytes do not decode.
    """
    with _decoding(digest):
        if media_type == formats.FRAME1_MEDIA_TYPE:
            table = formats.read_frame1(data).table
        else:
            table = formats.read_canonical_frame_table(data)
        return table.drop_columns(STATUS_COLUMN)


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
