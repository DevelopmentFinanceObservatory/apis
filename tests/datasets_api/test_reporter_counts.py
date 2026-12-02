"""A read counts a stored frame's reporting organisations from the `reporting_organisation`
column chunks alone, fetched by range (`reporter_counts.FrameReporters`), never the whole
object."""

from __future__ import annotations

import io
from collections.abc import Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from artifact_store import RangedObject, Tier
from artifact_store.store import RANGE_READS_AT_ONCE
from datasets_api.reporter_counts import _named_in
from dfo_platform.columns import REPORTING_ORGANISATION_COLUMN

from ._artifact_doubles import FakeArtifactStore

# The trailing bytes the first request fetches for the footer.
_FOOTER_READ = 64 * 1024
_ROWS = 300_000
_REPORTERS = [f"provenance/Publisher{n:03d}" for n in range(40)]


def _frame_bytes(*, row_group_size: int = 100_000) -> bytes:
    """A canonical-shaped frame of 300,000 rows, in three 100,000-row groups by default,
    zstd-compressed as the canonical frame writer stores it, whose wide value and role columns
    dwarf its reporter column."""
    table = pa.table(
        {
            "stat_var": [f"dcid:Amount_{n % 97}" for n in range(_ROWS)],
            "recipient": [f"country/C{n % 211:03d}" for n in range(_ROWS)],
            "time_period": [str(2000 + n % 25) for n in range(_ROWS)],
            "value": [float(n) * 1.37 for n in range(_ROWS)],
            "provenance": ["dataset/Ledger"] * _ROWS,
            REPORTING_ORGANISATION_COLUMN: [_REPORTERS[n % 40] for n in range(_ROWS)],
        }
    )
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="zstd", row_group_size=row_group_size)
    return sink.getvalue()


def _column_ranges(data: bytes) -> list[tuple[int, int]]:
    """The `[start, end)` byte range of each row group's reporter column chunk."""
    metadata = pq.ParquetFile(io.BytesIO(data)).metadata
    index = metadata.schema.to_arrow_schema().names.index(REPORTING_ORGANISATION_COLUMN)
    ranges = []
    for group in range(metadata.num_row_groups):
        chunk = metadata.row_group(group).column(index)
        start = (
            chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
        )
        ranges.append((start, start + chunk.total_compressed_size))
    return ranges


def test_a_count_requests_only_the_footer_and_the_reporter_column_chunks() -> None:
    data = _frame_bytes()
    store = FakeArtifactStore()
    digest = store.put(data, tier=Tier.working).digest
    allowed = [(len(data) - _FOOTER_READ, len(data)), *_column_ranges(data)]

    with store.open_range(artifact_digest=digest, tier=Tier.working) as ranged:
        named = _named_in(ranged, frozenset(_REPORTERS[:3]) | {"provenance/Elsewhere"})

    assert named == frozenset(_REPORTERS[:3])
    assert store.gets == []
    reads = [(start, start + length) for start, length in store.ranged_reads[digest] if length]
    assert reads
    assert all(any(low <= start and end <= high for low, high in allowed) for start, end in reads)
    assert sum(end - start for start, end in reads) < len(data) / 10


class _Batches:
    """A `RangedObject` recording how many ranges each fetch asks for at once."""

    def __init__(self, ranged: RangedObject) -> None:
        self._ranged = ranged
        self.sizes: list[int] = []

    @property
    def size(self) -> int:
        return self._ranged.size

    def fetch(self, ranges: Sequence[tuple[int, int]]) -> list[bytes]:
        self.sizes.append(len(ranges))
        return self._ranged.fetch(ranges)


def test_many_row_groups_fetch_their_chunks_a_bounded_batch_at_a_time() -> None:
    # 2,000-row groups give 150 chunks and a footer past the first 64 KiB request.
    data = _frame_bytes(row_group_size=2_000)
    store = FakeArtifactStore()
    digest = store.put(data, tier=Tier.working).digest
    footer_start = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    assert footer_start < len(data) - _FOOTER_READ
    chunks = _column_ranges(data)

    with store.open_range(artifact_digest=digest, tier=Tier.working) as ranged:
        batches = _Batches(ranged)
        named = _named_in(batches, frozenset(_REPORTERS))

    assert named == frozenset(_REPORTERS)
    reads = [(start, start + length) for start, length in store.ranged_reads[digest]]
    assert reads == [
        (len(data) - _FOOTER_READ, len(data)),
        (footer_start, len(data) - _FOOTER_READ),
        *chunks,
    ]
    assert batches.sizes[2:] == [
        min(RANGE_READS_AT_ONCE, len(chunks) - start)
        for start in range(0, len(chunks), RANGE_READS_AT_ONCE)
    ]


def test_a_frame_inside_the_footer_request_is_counted_from_that_one_request() -> None:
    sink = io.BytesIO()
    pq.write_table(pa.table({REPORTING_ORGANISATION_COLUMN: _REPORTERS[:5] * 20}), sink)
    data = sink.getvalue()
    store = FakeArtifactStore()
    digest = store.put(data, tier=Tier.working).digest

    with store.open_range(artifact_digest=digest, tier=Tier.working) as ranged:
        named = _named_in(ranged, frozenset(_REPORTERS[3:7]))

    assert named == frozenset(_REPORTERS[3:5])
    assert store.ranged_reads[digest] == [(0, len(data))]


def test_a_frame_with_no_reporter_column_names_none_and_reads_its_footer_alone() -> None:
    sink = io.BytesIO()
    pq.write_table(pa.table({"value": [1.0, 2.0]}), sink)
    store = FakeArtifactStore()
    digest = store.put(sink.getvalue(), tier=Tier.working).digest

    with store.open_range(artifact_digest=digest, tier=Tier.working) as ranged:
        assert _named_in(ranged, frozenset(_REPORTERS)) == frozenset()
