"""A read counts a stored frame's reporting organisations from the `reporting_organisation`
column chunks alone, fetched by range (`reporter_counts.FrameReporters`), never the whole
object."""

from __future__ import annotations

import io
import logging
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.auth.exceptions import TransportError

from artifact_store import RangedObject, Tier
from artifact_store.errors import ArtifactNotFoundError
from artifact_store.store import RANGE_READS_AT_ONCE
from dataset_store.snapshot import ManifestFacts
from datasets_api import reporter_counts
from datasets_api.render import CANONICAL_FRAME_RENDERING
from datasets_api.reporter_counts import FramedReporters, FrameReporters, _named_in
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


# A code index whose one dataset, the ledger, declares overlapping accounts, its members the
# frame's reporters.
_LEDGER = "provenance/Ledger"
_INDEX = SimpleNamespace(
    datasets={_LEDGER: SimpleNamespace(members_report_overlapping_accounts=True)},
    provenances_of=lambda dataset: tuple(_REPORTERS) if dataset == _LEDGER else (),
)
_LEDGER_TRACE = {"facets": [{"axis": "provenance", "ref": _LEDGER}]}


def _stored(digest: str, *, trace: Mapping[str, object] = _LEDGER_TRACE) -> Any:
    """A servable version of the ledger whose canonical frame is the object `digest`."""
    facts = ManifestFacts(
        prepared_at=datetime(2026, 1, 1, tzinfo=UTC),
        definition={},
        coverage={},
        citation={},
        trace=trace,
        warnings=[],
    )
    location = SimpleNamespace(
        artifact_digest=digest, tier="working", rendering=CANONICAL_FRAME_RENDERING
    )
    version = SimpleNamespace(
        facts=facts, subject_id="spec_" + digest[-32:], content_version="cv_1"
    )
    return SimpleNamespace(version=version, servable=[location], aged_out=[location])


@pytest.fixture(autouse=True)
def _no_kept_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter_counts, "_counts", OrderedDict())


class _Failing(FakeArtifactStore):
    """A store whose ranged opens fail as `error` does, each recorded in `opens`."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error
        self.opens = 0

    def open_range(self, *, artifact_digest: str, tier: Tier) -> Any:
        self.opens += 1
        raise self._error


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(ServiceUnavailable("reload"), id="503-on-reload"),
        pytest.param(TransportError("connection reset"), id="transport"),
    ],
)
def test_a_store_failure_reads_as_an_unread_frame_and_is_logged(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    store = _Failing(error)
    count = FrameReporters(artifact_store=store, code_index=_INDEX)  # ty: ignore[invalid-argument-type]

    with caplog.at_level(logging.WARNING, logger=reporter_counts.__name__):
        assert count(_stored("sha256:" + "a" * 64)) is None

    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_an_unread_count_is_kept_a_while_and_aged_out_locations_are_not_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version whose object is gone pays one open, the servable location's alone, and none
    again until `UNREAD_KEPT_SECONDS` pass."""
    clock = [1_000.0]
    monkeypatch.setattr(reporter_counts, "_now", lambda: clock[0])
    store = _Failing(ArtifactNotFoundError(digest="sha256:" + "b" * 64, tier=Tier.working))
    count = FrameReporters(artifact_store=store, code_index=_INDEX)  # ty: ignore[invalid-argument-type]
    stored = _stored("sha256:" + "b" * 64)

    assert count(stored) is None
    assert count(stored) is None
    assert store.opens == 1
    clock[0] += reporter_counts.UNREAD_KEPT_SECONDS
    assert count(stored) is None
    assert store.opens == 2


@pytest.mark.parametrize(
    ("trace", "counted"),
    [
        pytest.param(_LEDGER_TRACE, 3, id="reads-the-declaring-dataset"),
        pytest.param(
            {"components": [{"provenance": _LEDGER}], "facets": []},
            3,
            id="composite-of-the-declaring-dataset",
        ),
        pytest.param(
            {"components": [{"provenance": "provenance/Other"}], "facets": []},
            0,
            id="composite-of-another-dataset",
        ),
    ],
)
def test_a_mint_and_a_later_read_of_its_frame_count_alike(
    trace: Mapping[str, object], counted: int
) -> None:
    """The mint counts the frame as it streams under the members its trace counts, and a read
    of the stored frame counts it under the same rule (`counted_reporters`), so a composite
    whose trace names no declaring dataset warns at neither, whatever cells its rows hold."""
    table = pa.table({REPORTING_ORGANISATION_COLUMN: _REPORTERS[:3] * 4, "value": [1.0] * 12})
    sink = io.BytesIO()
    pq.write_table(table, sink)
    store = FakeArtifactStore()
    digest = store.put(sink.getvalue(), tier=Tier.working).digest
    framed = FramedReporters(_INDEX, trace=trace)  # ty: ignore[invalid-argument-type]
    for _ in framed.tap([SimpleNamespace(table=table)]):  # ty: ignore[invalid-argument-type]
        pass

    read = FrameReporters(artifact_store=store, code_index=_INDEX)(_stored(digest, trace=trace))  # ty: ignore[invalid-argument-type]

    assert framed.count == read == counted


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"not a parquet file at all, just bytes", id="no-magic"),
        pytest.param(b"PAR1" + b"\x00" * 8 + (10_000).to_bytes(4, "little") + b"PAR1", id="long"),
        pytest.param(b"PAR1", id="shorter-than-a-footer"),
    ],
)
def test_bytes_ending_in_no_parquet_footer_read_as_unread_after_one_request(data: bytes) -> None:
    store = FakeArtifactStore()
    digest = store.put(data, tier=Tier.working).digest

    with store.open_range(artifact_digest=digest, tier=Tier.working) as ranged:
        assert _named_in(ranged, frozenset(_REPORTERS)) is None

    assert all(start >= 0 for start, _ in store.ranged_reads.get(digest, []))
    assert len(store.ranged_reads.get(digest, [])) <= 1
