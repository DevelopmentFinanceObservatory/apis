"""The presence-check scope for label and type reads.

A label or type read (`GraphClient.node_labels_batch`, `node_types_batch`) that the graph
answers without a requested dcid, on the read and on its retry, has failed for that dcid. A
display reader takes the dcids it did read and goes on. A presence check, which refuses a dcid
the graph does not hold, runs its read inside `presence_checked()`, where the same omission
raises the client's read error, so a failed read reaches the caller as a failure."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar

_PRESENCE_CHECKED: ContextVar[bool] = ContextVar("dc_graph_presence_checked", default=False)


@contextmanager
def presence_checked() -> Generator[None]:
    """Make a label or type read in this context raise the client's read error for a dcid the
    graph leaves out of the read and of its retry."""
    token = _PRESENCE_CHECKED.set(True)
    try:
        yield
    finally:
        _PRESENCE_CHECKED.reset(token)


def presence_is_checked() -> bool:
    """Whether the current context runs a presence check (`presence_checked`)."""
    return _PRESENCE_CHECKED.get()
