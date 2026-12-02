"""Counts, when a read serves a stored dataset version, the reporting organisations its frame's
rows set side by side, and states the version's reporter warning from that count.

A version's frame is fixed by its content version, so the count is read once per process for
each content version and overlap policy (`FrameReporters`), from the `reporting_organisation`
column chunks of the version's stored canonical frame alone, through ranged reads
(`artifact_store.ArtifactStore.open_range`), never the whole object. The rows counted are those whose reporter is a
member provenance of a dataset the serving code index declares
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

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import BinaryIO, Final

import pyarrow as pa
import pyarrow.parquet as pq

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactStoreError
from code_index import CodeIndex
from code_index.members import reports_overlapping_accounts
from dataset_store.snapshot import ManifestFacts, ServableVersion, StoredArtifactLocation
from datasets_api.manifest import trace_datasets
from datasets_api.render import is_canonical_frame_rendering, reporter_warnings
from dfo_analysis_engine.engine.columnar import named_reporters
from dfo_platform.columns import REPORTING_ORGANISATION_COLUMN
from materialise.codes import MaterialisationWarning
from materialise.formats import Frame

__all__ = [
    "FrameReporters",
    "FramedReporters",
    "ReporterCount",
    "overlapping_reporters",
]

ReporterCount = Callable[[ServableVersion], int | None]
"""How many reporting organisations a stored version's frame sets side by side, `None` when
its frame cannot be read (`FrameReporters`)."""

_COUNTS_KEPT: Final = 4096
"""How many `(subject, content version, policy)` counts a process keeps."""

_counts: OrderedDict[tuple[str, str, frozenset[str]], int] = OrderedDict()
_counts_lock = threading.Lock()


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


class FramedReporters:
    """The reporting organisations a frame being built sets side by side, counted chunk by chunk
    as it streams (`tap`), under the overlap policy of `index` (`overlapping_reporters`), so a
    first mint warns as a later read of its stored frame does (`warnings`)."""

    def __init__(self, index: CodeIndex) -> None:
        self._overlapping = overlapping_reporters(index)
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
    (`overlapping_reporters`), reading a version's servable locations first and then those
    past retention, whose objects may outlive it. A version whose trace names no dataset
    declaring overlapping accounts (`manifest.trace_datasets`) counts none and reads nothing."""

    def __init__(self, *, artifact_store: ArtifactStore, code_index: CodeIndex) -> None:
        self._store = artifact_store
        self._overlapping = overlapping_reporters(code_index)
        self._declaring = frozenset(
            dataset
            for dataset in code_index.datasets
            if reports_overlapping_accounts(code_index, dataset)
        )

    def __call__(self, stored: ServableVersion) -> int | None:
        facts = stored.version.facts
        if not isinstance(facts, ManifestFacts) or not self._declaring.intersection(
            trace_datasets(facts.trace)
        ):
            return 0
        key = (stored.version.subject_id, stored.version.content_version, self._overlapping)
        with _counts_lock:
            if key in _counts:
                _counts.move_to_end(key)
                return _counts[key]
        named = self._named([*stored.servable, *stored.aged_out])
        if named is None:
            return None
        count = len(named)
        with _counts_lock:
            _counts[key] = count
            while len(_counts) > _COUNTS_KEPT:
                _counts.popitem(last=False)
        return count

    def _named(self, locations: Sequence[StoredArtifactLocation]) -> frozenset[str] | None:
        """The members of the overlap policy the rows of the first canonical frame among
        `locations` that reads name, none for a frame holding no `reporting_organisation`
        column, or `None` when none reads. A frame1 document holds its columns row by row, so
        it is not read and a version holding only one keeps its stored warnings."""
        for link in locations:
            if not is_canonical_frame_rendering(link.rendering):
                continue
            try:
                with self._store.open_range(
                    artifact_digest=link.artifact_digest, tier=Tier(link.tier)
                ) as reader:
                    return _named_in(reader, self._overlapping)
            except (ArtifactStoreError, OSError, pa.ArrowException):
                continue
        return None


def _named_in(reader: BinaryIO, overlapping: frozenset[str]) -> frozenset[str]:
    """The members of `overlapping` the `reporting_organisation` column of the Parquet frame
    `reader` holds names, read one row group at a time: the footer and that column's chunks are
    the only byte ranges requested, and one row group's chunk the most held at once."""
    frame = pq.ParquetFile(reader, pre_buffer=False)
    if REPORTING_ORGANISATION_COLUMN not in frame.schema_arrow.names:
        return frozenset()
    named: set[str] = set()
    for group in range(frame.num_row_groups):
        cells = frame.read_row_group(group, columns=[REPORTING_ORGANISATION_COLUMN])
        named.update(named_reporters(cells[REPORTING_ORGANISATION_COLUMN], overlapping))
    return frozenset(named)
