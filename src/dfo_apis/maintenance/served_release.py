"""Bind the served graph release before a maintenance command opens a store.

A command starts with no release bound, and a version's figure reads the bound release's code index,
so the whole run must read one release.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack

from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text
from dfo_data_tools.release.serving.service import get_release_service

logger = logging.getLogger(__name__)

RELEASE_UNAVAILABLE = "graph_release_unavailable"


def bind_served_release(stack: ExitStack, *, task: str) -> bool:
    """Returns False, having logged why, when no release opens; the caller exits 1 with nothing
    written.
    """
    try:
        stack.enter_context(bound_served_release(get_release_service()))
    except Exception as exc:
        logger.exception("opening the served graph release failed")
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task=task,
            reason=RELEASE_UNAVAILABLE,
            error=failure_text(exc),
        )
        return False
    return True


__all__ = ["RELEASE_UNAVAILABLE", "bind_served_release"]
