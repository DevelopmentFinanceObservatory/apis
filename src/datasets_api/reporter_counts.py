"""The overlap policy a frame's reporting organisations are counted under, and the count a
mint makes of the frame it streams.

`overlapping_reporters` is the policy: the member provenances of every dataset the serving
code index declares `members_report_overlapping_accounts` for. `FramedReporters` counts, as a
frame streams into the store, the members of that policy its rows name, through the one rule
the engine counts by (`dfo_analysis_engine.engine.columnar.named_reporters`), and states the
version's `reporters_combined` warning from that count. The mint stores the warning with the
version, and every read serves it as stored (`warnings`).

A member provenance belongs to one dataset (`code_index.query.CodeIndex`) and a row names a
member only where its `provenance` cell is that dataset (`materialise.columnar.dataset_cells`),
so the policy's members appear only on rows of a declaring dataset and the count needs no gate
on the datasets a version reads.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from code_index import CodeIndex
from code_index.members import reports_overlapping_accounts
from datasets_api.render import reporter_warnings
from dfo_analysis_engine.engine.columnar import named_reporters
from dfo_platform.columns import REPORTING_ORGANISATION_COLUMN
from materialise.codes import MaterialisationWarning
from materialise.formats import Frame

__all__ = ["FramedReporters", "overlapping_reporters"]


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
    as it streams (`tap`), under the overlap policy of `index` (`overlapping_reporters`), and the
    warning that count gives (`warnings`)."""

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
