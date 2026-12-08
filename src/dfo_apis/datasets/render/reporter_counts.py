"""The overlap policy a frame's reporting organisations are counted under, and the count a
mint makes of the frame it streams.

`overlapping_reporters` (`dfo_data_tools.indexes.code_index.views.members`) is the policy: the member provenances of every
dataset the serving code index declares `members_report_overlapping_accounts` for. `FramedReporters` counts, as a
frame streams into the store, the members of that policy its rows name, through the one rule
the engine counts by (`dfo_analysis_engine.kernel.columnar.named_reporters`), and states the
version's `reporters_combined` warning from that count. The mint stores the warning with the
version, and every read serves it as stored (`warnings`).

A member provenance belongs to one dataset (`dfo_data_tools.indexes.code_index.model.query.CodeIndex`) and a row identifies a
member only where its `provenance` cell is that dataset (`dfo_data_tools.materialise.frames.columnar.dataset_cells`),
so the policy's members appear only on rows of a declaring dataset and the count does not need any gate
on the datasets a version reads.

`overlap_policy_key` names a policy. A run's answer and its warning row are keyed by it, and a
dataset version's row stores the key its reporter verdict was counted under
(`datasets.version_record.reporter_policy_key`), so a verdict counted under another policy is
found without reading a frame (`policy_key_of`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator

import rfc8785

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_apis.datasets.render.collapse import reporter_warnings
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters
from dfo_data_tools.materialise.output.formats import Frame
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN

__all__ = ["FramedReporters", "overlap_policy_key", "overlapping_reporters", "policy_key_of"]


def overlap_policy_key(reporters: Iterable[str]) -> str:
    """The key of an overlap policy: the sha256 of the canonical JSON of `reporters` sorted, the
    `overlapping_reporters` a run evaluates under. A run's answer (`analysis.request_key`) and
    its warning row (`recipe_store.RunWarnings`) are keyed by it, so the two name one policy."""
    return hashlib.sha256(rfc8785.dumps(sorted(reporters))).hexdigest()


def policy_key_of(index: CodeIndex | None) -> str:
    """The key of the overlap policy of `index` (`overlapping_reporters`), which a dataset
    version's row stores with the reporter verdict counted under it."""
    return overlap_policy_key(overlapping_reporters(index))


class FramedReporters:
    """The reporting organisations a frame being built sets side by side, counted chunk by chunk
    as it streams (`tap`), under the overlap policy of `index` (`overlapping_reporters`), and the
    warning that count gives (`warnings`)."""

    def __init__(self, index: CodeIndex) -> None:
        self._overlapping = overlapping_reporters(index)
        self._reporters: set[str] = set()

    @property
    def policy_key(self) -> str:
        """The key of the policy the count reads (`overlap_policy_key`), which the version row
        stores with the warning."""
        return overlap_policy_key(self._overlapping)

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
        two or more reporting organisations side by side, else none. A frame being built does not add
        any rows together."""
        return reporter_warnings(summed=0, framed=len(self._reporters))
