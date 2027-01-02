"""Presence checks for label and type reads, and a record of the nodes a read finds.

A display read goes on without a dcid the graph leaves out. A presence check, which refuses an
unknown dcid, must instead raise, so that a failed read is not taken as absence.
"""

from __future__ import annotations

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar

_PRESENCE_CHECKED: ContextVar[bool] = ContextVar("dc_graph_presence_checked", default=False)


@contextmanager
def presence_checked() -> Generator[None]:
    """Make a label or type read here raise for a dcid left out of the read and its retry."""
    token = _PRESENCE_CHECKED.set(True)
    try:
        yield
    finally:
        _PRESENCE_CHECKED.reset(token)


def presence_is_checked() -> bool:
    return _PRESENCE_CHECKED.get()


_RECORD: ContextVar[dict[str, bool] | None] = ContextVar("dc_graph_presence_record", default=None)


@contextmanager
def recording_presence() -> Generator[dict[str, bool]]:
    """Record whether the graph has a node for each dcid `node_arcs_many` settles in this context.

    A read still running can write to it later, so a caller copies it.
    """
    record: dict[str, bool] = {}
    token = _RECORD.set(record)
    try:
        yield record
    finally:
        _RECORD.reset(token)


def note_presence(dcids: Iterable[str], *, held: bool) -> None:
    if (record := _RECORD.get()) is not None:
        record.update(dict.fromkeys(dcids, held))
