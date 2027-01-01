"""Whether a recalled flow family speaks for the query over the subject-only ones beside it.

Recall keeps families down to its relevance floor, so a weakly recalled flow family can enter the
pool beside better ones. It governs only when it leads or its score clears
``SEARCH_UNKNOWN_SCORE_THRESHOLD``.
"""

from __future__ import annotations

from dfo_apis.search.runtime.config import settings


def governs(*, top: bool, score: float | None) -> bool:
    """A family with no measured score governs only from the top."""
    return top or (score is not None and score >= settings().unknown_score_threshold)
