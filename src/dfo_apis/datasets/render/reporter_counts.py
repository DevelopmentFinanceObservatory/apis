"""The overlap policy a frame's reporting organisations are counted under.

`overlapping_reporters` (`dfo_data_tools.indexes.code_index.views.members`) is the policy: the member provenances of every
dataset the serving code index declares `members_report_overlapping_accounts` for.

A member provenance belongs to one dataset (`dfo_data_tools.indexes.code_index.model.query.CodeIndex`) and a row identifies a
member only where its `provenance` cell is that dataset (`dfo_data_tools.materialise.frames.columnar.dataset_cells`),
so the policy's members appear only on rows of a declaring dataset.

`overlap_policy_key` names a policy. A run's stored warning row is keyed by it, and a version 1
dataset version's row stores the key its reporter verdict was counted under
(`datasets.version_record.reporter_policy_key`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

import rfc8785

from dfo_data_tools.indexes.code_index.views.members import overlapping_reporters

__all__ = [
    "overlap_policy_key",
    "overlapping_reporters",
]


def overlap_policy_key(reporters: Iterable[str]) -> str:
    """The key of an overlap policy: the sha256 of the canonical JSON of `reporters` sorted, the
    `overlapping_reporters` a run evaluates under. A run's stored warning row
    (`recipe_store.RunWarnings`) is keyed by it."""
    return hashlib.sha256(rfc8785.dumps(sorted(reporters))).hexdigest()
