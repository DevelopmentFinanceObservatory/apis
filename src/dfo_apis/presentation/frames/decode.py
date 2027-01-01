"""Decode a version's stored frame into the document the assembler reads.

Cells are shared objects, so a large frame costs far less memory than parsed JSON. A frame past
`MAX_OUTPUT_ROWS` is refused, on its recorded count before fetching where there is one.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import cast

from dfo_apis.presentation.frames.admission import frame_refusal, io_failure, refused
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.assembler.core.errors import BindingInvalid
from dfo_data_tools.assembler.core.frame_view import compute_structural_view
from dfo_data_tools.assembler.core.ports import Continuation, FrameUnavailable, StructuralView
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    STORED_FRAME_DECODE_ERRORS,
    canonical_frame_document,
    read_canonical_frame_table,
    read_frame1,
)

logger = logging.getLogger(__name__)


# The errors Datasets refuses the same bytes by.
_MALFORMED_CONTENT = STORED_FRAME_DECODE_ERRORS


DECODE_RETRY_AFTER_S = 30


@contextmanager
def _decoding(location: StoredArtifactLocation) -> Generator[None]:
    """The bytes are in memory and passed their digest check, so no failure here is a failed read.

    Malformed content refuses `missing_rendering`. `MemoryError` (including `pa.ArrowMemoryError`)
    says nothing about the bytes, so it refuses retryable `io`.
    """
    try:
        yield
    except MemoryError as exc:
        raise io_failure(
            action="decoding",
            digest=location.artifact_digest,
            exc=exc,
            retry_after_s=DECODE_RETRY_AFTER_S,
        ) from exc
    except _MALFORMED_CONTENT as exc:
        logger.error(
            "artifact_digest %r did not decode as a frame: %s: %s",
            location.artifact_digest,
            type(exc).__name__,
            exc,
            exc_info=exc,
        )
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=(
                f"artifact_digest {location.artifact_digest!r} did not decode as a frame: "
                f"{type(exc).__name__}"
            ),
        ) from exc
    except (FrameUnavailable, BindingInvalid):
        raise
    except Exception as exc:
        exc.add_note(f"while reading artifact_digest {location.artifact_digest!r}")
        raise


def stored_structural_view(
    frame: Mapping[str, object],
    *,
    continuation: Continuation | None,
    location: StoredArtifactLocation,
) -> StructuralView:
    with _decoding(location):
        return compute_structural_view(frame=frame, continuation=continuation)


def decode_frame(
    data: bytes, *, location: StoredArtifactLocation, max_rows: int
) -> tuple[Mapping[str, object], int]:
    """The frame1 document and the bytes the cache counts for it.

    Read through the readers Datasets uses, so both surfaces accept the same bytes. A frame1
    document is not row-bounded, since it predates canonical frames.
    """
    with _decoding(location):
        if location.media_type == FRAME1_MEDIA_TYPE:
            table = read_frame1(data).table
        else:
            refusal = frame_refusal(location.media_type, data=data, max_rows=max_rows)
            if refusal is not None:
                raise refused(location, refusal)
            table = read_canonical_frame_table(data)
        doc = canonical_frame_document(table)
    rows = cast("Sequence[Sequence[object]]", doc["rows"])
    return doc, document_bytes(rows=len(rows), columns=len(cast("Sequence[str]", doc["columns"])))


_ROW_LIST_BYTES = 56
"""CPython's size of an empty list, a built document's per-row container."""


_VALUE_CELL_BYTES = 32
"""A value cell's float or int, with allocator overhead."""


def document_bytes(*, rows: int, columns: int) -> int:
    """Strings and units are shared across rows, so they are not counted."""
    return rows * (_ROW_LIST_BYTES + 8 * columns + _VALUE_CELL_BYTES)
