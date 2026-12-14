"""Nightly degradation counts shared by the runner and offline reports."""

from collections.abc import Iterable
from enum import StrEnum


class ModalAnswer(StrEnum):
    """One grouping tag per nightly case, independent of check verdicts."""

    HEALTHY = "modal/healthy"
    DEGRADED = "modal/degraded"
    UNANSWERED = "modal/unanswered"


def degradation_summary(tags: Iterable[str]) -> str:
    """Count each modal 2xx once, even when a check failed or a retry succeeded."""
    values = list(tags)
    degraded = values.count(ModalAnswer.DEGRADED)
    answered = degraded + values.count(ModalAnswer.HEALTHY)
    share = f"{degraded / answered:.2%}" if answered else "unavailable"
    return f"Degraded answers {degraded}/{answered} ({share}) among modal 2xx responses."
