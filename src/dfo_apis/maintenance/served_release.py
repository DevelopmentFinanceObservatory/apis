"""The graph release a maintenance command runs under.

A command starts in a process with no release bound, and a figure of a version reads the code
index of the bound release (`dfo_data_tools.indexes.binding.release`). A command that computes
one binds the served release once, before it opens a store, so its whole run reads one release.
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
"""The `reason` of the line a command writes when it can open no graph release."""


def bind_served_release(stack: ExitStack, *, task: str) -> bool:
    """Bind the release the process serves until `stack` closes, and return whether it could.

    When `GRAPH_RELEASE_URI` is unset, names no published release or names one that does not
    open, write one `datasets_maintenance_failed` `ERROR` line for `task` with `reason`
    `RELEASE_UNAVAILABLE` and return False. The caller exits 1 with nothing written."""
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
