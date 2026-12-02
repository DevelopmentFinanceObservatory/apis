"""Counts, when a read serves a stored dataset version, the reporting organisations its frame's
rows set side by side, and states the version's reporter warning from that count.

A version's frame is fixed by its content version, so the count is read once per process for
each content version and overlap policy (`FrameReporters`), from the `reporting_organisation`
column chunks of the version's stored canonical frame alone, through ranged reads requested
`RANGE_READS_AT_ONCE` at a time (`artifact_store.ArtifactStore.open_range`), never the whole
object. The rows counted are those whose reporter is a member provenance of a dataset the serving code index declares
`members_report_overlapping_accounts` for (`overlapping_reporters`), the set an analysis run
counts under, through the one rule the engine counts by
(`dfo_analysis_engine.engine.columnar.named_reporters`).

A read states `reporters_combined` from that count and drops any the version stored
(`manifest.served_reporter_warnings`), so a version recorded before versions counted their reporters,
or under another policy, warns as its rows do. A stored `reporters_summed`, the verdict its
collapse recorded on the values it added, stands and serves alone. A read that finds no stored
canonical frame to count keeps the stored warnings.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import batched
from typing import TYPE_CHECKING, Any, Final

import pyarrow as pa
import pyarrow.parquet as pq
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import TransportError

from artifact_store import ArtifactStore, RangedObject, Tier
from artifact_store.errors import ArtifactNotFoundError, ArtifactStoreError
from artifact_store.store import RANGE_READS_AT_ONCE
from code_index import CodeIndex
from code_index.members import reports_overlapping_accounts
from dataset_store.snapshot import ManifestFacts, ServableVersion, StoredArtifactLocation
from datasets_api.manifest import trace_datasets
from datasets_api.render import is_canonical_frame_rendering, reporter_warnings
from dfo_analysis_engine.engine.columnar import named_reporters
from dfo_platform.columns import REPORTING_ORGANISATION_COLUMN
from materialise.codes import MaterialisationWarning
from materialise.formats import Frame
from materialise.trace import ManifestTrace

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

logger = logging.getLogger(__name__)

__all__ = [
    "FrameReporters",
    "FramedReporters",
    "ReporterCount",
    "counted_reporters",
    "overlapping_reporters",
]

ReporterCount = Callable[[ServableVersion], int | None]
"""How many reporting organisations a stored version's frame sets side by side, `None` when
its frame cannot be read (`FrameReporters`)."""

_COUNTS_KEPT: Final = 4096
"""How many `(subject, content version, policy)` counts a process keeps."""

UNREAD_KEPT_SECONDS: Final = 60.0
"""How long a process keeps a count that found no frame to read (`None`), so a version whose
object is gone or whose store failed reads its stored warnings again without a request until
then."""

_counts: OrderedDict[tuple[str, str, frozenset[str]], tuple[int | None, float]] = OrderedDict()
"""Each count by key, with the monotonic time it lapses: never for a count of a frame read."""
_counts_lock = threading.Lock()
_now: Callable[[], float] = time.monotonic


def overlapping_reporters(codes: CodeIndex | None) -> frozenset[str]:
    """The member provenances of every dataset `codes` declares
    `members_report_overlapping_accounts` for (`reports_overlapping_accounts`, the predicate a
    Datasets groupby sum reads), the `reporting_organisation` cells whose rows the engine counts
    when one value adds them (`dfo_analysis_engine.evaluate.Policy.overlapping_reporters`).
    Empty with no code index. One set spans every such dataset, so a value adding a member of
    one dataset to a member of another counts both, where a Datasets groupby judges one
    dataset at a time. The export refuses a code index that declares two such datasets
    (`code_index.export.verify_one_overlapping_dataset`), so the two readings agree."""
    if codes is None:
        return frozenset()
    return frozenset(
        provenance
        for dataset in codes.datasets
        if reports_overlapping_accounts(codes, dataset)
        for provenance in codes.provenances_of(dataset)
    )


def _declaring_datasets(codes: CodeIndex) -> frozenset[str]:
    """The datasets `codes` declares `members_report_overlapping_accounts` for."""
    return frozenset(
        dataset for dataset in codes.datasets if reports_overlapping_accounts(codes, dataset)
    )


def _reads_declaring(declaring: frozenset[str], trace: ManifestTrace | Mapping[str, Any]) -> bool:
    """Whether a version with `trace` reads rows from a dataset of `declaring`
    (`manifest.trace_datasets`). Only such a version's frame can name the overlap policy's
    members, so a version reading none counts none."""
    return not declaring.isdisjoint(trace_datasets(trace))


def counted_reporters(
    codes: CodeIndex, *, trace: ManifestTrace | Mapping[str, Any]
) -> frozenset[str]:
    """The reporting organisations a version with `trace` counts: the overlap policy's members
    (`overlapping_reporters`) when its trace names a dataset declaring overlapping accounts,
    else none. A mint counting its frame as it streams (`FramedReporters`) and a read counting
    the stored frame (`FrameReporters`) both count under it, so they agree."""
    if not _reads_declaring(_declaring_datasets(codes), trace):
        return frozenset()
    return overlapping_reporters(codes)


class FramedReporters:
    """The reporting organisations a frame being built sets side by side, counted chunk by chunk
    as it streams (`tap`), under the members a version with `trace` counts under the overlap
    policy of `index` (`counted_reporters`), so a first mint warns as a later read of its stored
    frame does (`warnings`)."""

    def __init__(self, index: CodeIndex, *, trace: ManifestTrace | Mapping[str, Any]) -> None:
        self._overlapping = counted_reporters(index, trace=trace)
        self._reporters: set[str] = set()

    def tap(self, frames: Iterable[Frame]) -> Iterator[Frame]:
        """`frames`, each noted as it passes."""
        for frame in frames:
            if REPORTING_ORGANISATION_COLUMN in frame.table.column_names:
                self._reporters.update(
                    named_reporters(
                        frame.table.column(REPORTING_ORGANISATION_COLUMN), self._overlapping
                    )
                )
            yield frame

    @property
    def count(self) -> int:
        """How many reporting organisations the frames noted so far set side by side."""
        return len(self._reporters)

    def warnings(self) -> list[MaterialisationWarning]:
        """The frame's reporter warning, `reporters_combined` when the frames noted so far set
        two or more reporting organisations side by side, else none. A frame being built adds
        no rows together."""
        return reporter_warnings(summed=0, framed=len(self._reporters))


class FrameReporters:
    """A `ReporterCount` over `artifact_store`, under the overlap policy of `code_index`
    (`overlapping_reporters`), reading the first canonical frame among a version's servable
    locations. A version whose trace names no dataset declaring overlapping accounts counts none
    and reads nothing, as its mint counted none (`counted_reporters`). A count that reads no
    frame, its object gone or its store failing, is `None` and kept `UNREAD_KEPT_SECONDS`."""

    def __init__(self, *, artifact_store: ArtifactStore, code_index: CodeIndex) -> None:
        self._store = artifact_store
        self._overlapping = overlapping_reporters(code_index)
        self._declaring = _declaring_datasets(code_index)

    def __call__(self, stored: ServableVersion) -> int | None:
        facts = stored.version.facts
        if not isinstance(facts, ManifestFacts) or not _reads_declaring(
            self._declaring, facts.trace
        ):
            return 0
        key = (stored.version.subject_id, stored.version.content_version, self._overlapping)
        with _counts_lock:
            kept = _counts.get(key)
            if kept is not None and _now() < kept[1]:
                _counts.move_to_end(key)
                return kept[0]
        named = self._named(stored.servable)
        count = None if named is None else len(named)
        lapses = math.inf if count is not None else _now() + UNREAD_KEPT_SECONDS
        with _counts_lock:
            _counts[key] = (count, lapses)
            _counts.move_to_end(key)
            while len(_counts) > _COUNTS_KEPT:
                _counts.popitem(last=False)
        return count

    def _named(self, locations: Sequence[StoredArtifactLocation]) -> frozenset[str] | None:
        """The members of the overlap policy the rows of the first canonical frame among
        `locations` that reads name, none for a frame holding no `reporting_organisation`
        column, or `None` when none reads. A frame1 document holds its columns row by row, so
        it is not read and a version holding only one keeps its stored warnings. A store or
        transport failure reads as a frame that does not read, and is logged."""
        for link in locations:
            if not is_canonical_frame_rendering(link.rendering):
                continue
            try:
                with self._store.open_range(
                    artifact_digest=link.artifact_digest, tier=Tier(link.tier)
                ) as ranged:
                    named = _named_in(ranged, self._overlapping)
            except ArtifactNotFoundError:
                continue
            except (
                ArtifactStoreError,
                GoogleAPIError,
                TransportError,
                OSError,
                pa.ArrowException,
            ) as error:
                logger.warning(
                    "reporter count of %s at %s failed: %r",
                    link.artifact_digest,
                    link.tier,
                    error,
                )
                continue
            if named is not None:
                return named
        return None


_FOOTER_READ: Final = 64 * 1024
"""How many trailing bytes the first request fetches, which hold the footer of most frames."""


_MAGIC: Final = b"PAR1"
_EMPTY_FRAME_BYTES: Final = 12
"""The fewest bytes a Parquet file holds: its leading and trailing magic and footer length."""


def _named_in(ranged: RangedObject, overlapping: frozenset[str]) -> frozenset[str] | None:
    """The members of `overlapping` the `reporting_organisation` column of the Parquet frame
    `ranged` holds names, or `None` when its trailing bytes are no Parquet footer, before any
    request past the first. The only byte ranges requested are the footer and that column's
    chunks, fetched `RANGE_READS_AT_ONCE` row groups at a time, which bounds the bytes held to
    that many chunks."""
    size = ranged.size
    if size < _EMPTY_FRAME_BYTES:
        return None
    tail_start = max(0, size - _FOOTER_READ)
    (tail,) = ranged.fetch([(tail_start, size)])
    footer_start = size - 8 - int.from_bytes(tail[-8:-4], "little")
    if tail[-4:] != _MAGIC or footer_start < len(_MAGIC):
        return None
    if footer_start < tail_start:
        (head,) = ranged.fetch([(footer_start, tail_start)])
        tail_start, tail = footer_start, head + tail
    footer = {tail_start: tail}
    metadata = pq.read_metadata(pa.PythonFile(_Spans(footer, size=size), mode="r"))
    paths = [metadata.schema.column(index).path for index in range(metadata.num_columns)]
    if REPORTING_ORGANISATION_COLUMN not in paths:
        return frozenset()
    column = paths.index(REPORTING_ORGANISATION_COLUMN)
    chunks = [
        (group, _chunk_range(metadata.row_group(group).column(column)))
        for group in range(metadata.num_row_groups)
    ]
    # A chunk inside the trailing bytes already fetched, the whole of a small frame, is read
    # from them.
    held = [group for group, (start, _) in chunks if start >= tail_start]
    named = _named_in_groups(held, footer, size=size, metadata=metadata, overlapping=overlapping)
    remote = [(group, span) for group, span in chunks if span[0] < tail_start]
    for batch in batched(remote, RANGE_READS_AT_ONCE):
        fetched = ranged.fetch([span for _, span in batch])
        spans = {
            **footer,
            **{span[0]: data for (_, span), data in zip(batch, fetched, strict=True)},
        }
        groups = [group for group, _ in batch]
        named |= _named_in_groups(
            groups, spans, size=size, metadata=metadata, overlapping=overlapping
        )
    return frozenset(named)


def _named_in_groups(
    groups: Sequence[int],
    spans: Mapping[int, bytes],
    *,
    size: int,
    metadata: pq.FileMetaData,
    overlapping: frozenset[str],
) -> set[str]:
    """The members of `overlapping` named in the reporter column chunks of `groups`, read from
    the fetched `spans` of a `size`-byte frame whose footer `metadata` holds."""
    if not groups:
        return set()
    source = pa.PythonFile(_Spans(spans, size=size), mode="r")
    frame = pq.ParquetFile(source, metadata=metadata, pre_buffer=False)
    named: set[str] = set()
    for group in groups:
        cells = frame.read_row_group(group, columns=[REPORTING_ORGANISATION_COLUMN])
        named.update(named_reporters(cells[REPORTING_ORGANISATION_COLUMN], overlapping))
    return named


def _chunk_range(chunk: pq.ColumnChunkMetaData) -> tuple[int, int]:
    """The `[start, end)` bytes of a column chunk, its dictionary page first where it has one."""
    start = (
        chunk.dictionary_page_offset
        if chunk.has_dictionary_page and chunk.dictionary_page_offset
        else chunk.data_page_offset
    )
    return start, start + chunk.total_compressed_size


class _Spans(io.RawIOBase):
    """A file of `size` bytes of which only `spans`, bytes by start offset, were fetched. A
    read outside them raises, so a Parquet reader over it reads nothing else."""

    def __init__(self, spans: Mapping[int, bytes], *, size: int) -> None:
        super().__init__()
        self._spans = sorted(spans.items())
        self._size = size
        self._position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = base + offset
        return self._position

    def readinto(self, buffer: WriteableBuffer) -> int:
        view = memoryview(buffer).cast("B")
        wanted = min(len(view), self._size - self._position)
        if wanted <= 0:
            return 0
        for start, data in self._spans:
            offset = self._position - start
            if offset >= 0 and offset + wanted <= len(data):
                view[:wanted] = data[offset : offset + wanted]
                self._position += wanted
                return wanted
        raise OSError(f"bytes {self._position} to {self._position + wanted} were not fetched")
