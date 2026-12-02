"""Counts, when a read serves a stored dataset version, the reporting organisations its frame's
rows set side by side, and states the version's reporter warning from that count.

A version's frame is fixed by its content version, so the count is read once per process for
each content version and overlap policy (`FrameReporters`), from the `reporting_organisation`
column of the version's stored frame alone. The rows counted are those whose reporter is a
member provenance of a dataset the serving code index declares
`members_report_overlapping_accounts` for (`overlapping_reporters`), the set an analysis run
counts under, through the one rule the engine counts by
(`dfo_analysis_engine.engine.columnar.named_reporters`).

A read states `reporters_combined` from that count and drops any the version stored
(`manifest.served_reporter_warnings`), so a version recorded before versions counted their reporters,
or under another policy, warns as its rows do. A stored `reporters_summed`, the verdict its
collapse recorded on the values it added, stands and serves alone. A read that finds no stored
frame to count keeps the stored warnings.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Final

import pyarrow as pa
import pyarrow.parquet as pq

from artifact_store import ArtifactStore, Tier
from artifact_store.errors import ArtifactStoreError
from code_index import CodeIndex
from code_index.members import reports_overlapping_accounts
from dataset_store.snapshot import ManifestFacts, ServableVersion, StoredArtifactLocation
from datasets_api.manifest import trace_datasets
from datasets_api.render import is_canonical_frame_rendering, reporter_warnings
from datasets_api.store_errors import StoredFrameUnreadable, read_stored_frame
from dfo_analysis_engine.engine.columnar import named_reporters
from dfo_platform.columns import REPORTING_ORGANISATION_COLUMN
from materialise.codes import MaterialisationWarning
from materialise.formats import CANONICAL_FRAME_MEDIA_TYPE, FRAME1_MEDIA_TYPE, Frame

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
        cells = self._reporter_cells([*stored.servable, *stored.aged_out])
        if cells is None:
            return None
        count = len(named_reporters(cells, self._overlapping))
        with _counts_lock:
            _counts[key] = count
            while len(_counts) > _COUNTS_KEPT:
                _counts.popitem(last=False)
        return count

    def _reporter_cells(
        self, locations: Sequence[StoredArtifactLocation]
    ) -> pa.ChunkedArray | pa.Array | None:
        """The `reporting_organisation` column of the first stored frame among `locations`
        that reads, an empty column for a frame holding none, or `None` when none reads. A
        canonical frame is read for that one column."""
        frames = sorted(
            (
                link
                for link in locations
                if is_canonical_frame_rendering(link.rendering)
                or link.media_type == FRAME1_MEDIA_TYPE
            ),
            key=lambda link: not is_canonical_frame_rendering(link.rendering),
        )
        for link in frames:
            try:
                data = self._store.get(artifact_digest=link.artifact_digest, tier=Tier(link.tier))
            except ArtifactStoreError:
                continue
            try:
                return _reporter_column(data, link)
            except (StoredFrameUnreadable, pa.ArrowException):
                continue
        return None


def _reporter_column(data: bytes, link: StoredArtifactLocation) -> pa.ChunkedArray | pa.Array:
    """The `reporting_organisation` column of the stored frame `data` at `link`, empty when the
    frame holds none."""
    if link.media_type == CANONICAL_FRAME_MEDIA_TYPE:
        source = pa.BufferReader(data)
        if REPORTING_ORGANISATION_COLUMN not in pq.read_schema(source).names:
            return pa.array([], pa.string())
        return pq.read_table(pa.BufferReader(data), columns=[REPORTING_ORGANISATION_COLUMN])[
            REPORTING_ORGANISATION_COLUMN
        ]
    table = read_stored_frame(data, media_type=link.media_type, digest=link.artifact_digest).table
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return pa.array([], pa.string())
    return table[REPORTING_ORGANISATION_COLUMN]
