"""The presence-check scope for label and type reads, and the record of the nodes a read finds.

A label or type read (`GraphClient.node_labels_batch`, `node_types_batch`) that the graph
answers without a requested dcid, on the read and on its retry, has failed for that dcid. A
display reader takes the dcids it did read and goes on. A presence check, which refuses a dcid
the graph does not have, runs its read inside `presence_checked()`, where the same omission
raises the client's read error, so a failed read reaches the caller as a failure.

A `node_arcs_many` read of many dcids sends one request per chunk, and raises when one of them
fails. A caller that runs it inside `recording_presence()` still has the answers of the requests
that finished. A dcid of a request that failed or was not sent has no answer there."""

from __future__ import annotations

from collections.abc import Generator, Iterable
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


_RECORD: ContextVar[dict[str, bool] | None] = ContextVar("dc_graph_presence_record", default=None)


@contextmanager
def recording_presence() -> Generator[dict[str, bool]]:
    """Bind a record of whether the graph has a node for each dcid a `node_arcs_many` read in
    this context settles, written from every thread the context reaches. A read still running
    when the caller's own read ends can write to it later, so a caller copies it."""
    record: dict[str, bool] = {}
    token = _RECORD.set(record)
    try:
        yield record
    finally:
        _RECORD.reset(token)


def note_presence(dcids: Iterable[str], *, held: bool) -> None:
    """Record that the graph has a node for each of `dcids`, or for none, if a record is
    bound."""
    if (record := _RECORD.get()) is not None:
        record.update(dict.fromkeys(dcids, held))
