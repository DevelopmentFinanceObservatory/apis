"""The overlap policy a frame's reporting organisations are counted under, and its key. Stored run
warnings and version 1 reporter verdicts are keyed by it.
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
    return hashlib.sha256(rfc8785.dumps(sorted(reporters))).hexdigest()
