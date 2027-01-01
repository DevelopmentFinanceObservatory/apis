"""A weak recall score is stated as `retrieval_score_weak` and lowers confidence beside a rival. It
sets no status.
"""

from __future__ import annotations

from dfo_apis.search.runtime.config import settings


def _representative_score_is_weak(score: float | None) -> bool:
    """A missing score is no evidence of weakness."""
    return (
        score is not None
        and settings().relevance_threshold < score < settings().weak_score_threshold
    )
