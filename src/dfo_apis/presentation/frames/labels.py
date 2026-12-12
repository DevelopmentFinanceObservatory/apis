from __future__ import annotations

import threading
import time
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_data_tools.assembler.catalogue.limits import joined_label
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name

_DESCRIPTION_READ_SECONDS = 10.0


_DESCRIPTION_READ_SHARE = 1 / 3
"""The description label read (`_described_labels`) stops at whichever comes first: the
load's deadline, `_DESCRIPTION_READ_SECONDS` after it starts, or `_DESCRIPTION_READ_SHARE` of
the load's time left when it starts. On the default 30 s load budget (29 s after the grace)
that is 9.7 s. The Datasets description door bounds the same label read, with its source
reads, at 10 s (`datasets_api.doors.description._GRAPH_READ_SECONDS`). A join of two
64-member sums sends three serial rounds: its 128 refs in three chunk POSTs at once, one
group retry of the refs answered empty, and one round of at most `_DESCRIPTION_PROBE_SLOTS`
probes, which leaves about 3 s a round on a cold graph. The anchor, World Development
Indicators and citation reads that follow keep two thirds of the load's time."""


_DESCRIPTION_PROBE_SLOTS = 8
"""Description label probes in flight at once, process-wide: half the 16 workers of the graph
client's shared probe pool, so description reads can never fill it ahead of a frame's row
probes or search's. A description read takes what is free when it starts, up to all of it."""


_GRAPH_BACKENDS = 2
"""The backends one graph read can span. `OriginGraphClient` gives each of its two backends a
read's whole `individual_probe_budget`, so a description read reserves this many probe slots
for each probe its budget allows."""


class _ProbeSlots:
    """A process-wide count of probe slots, which description label reads reserve while they
    run and return when they end."""

    def __init__(self, slots: int) -> None:
        self._lock = threading.Lock()
        self._free = slots

    @contextmanager
    def budget(self) -> Generator[int]:
        """The `individual_probe_budget` a read takes: the free slots divided among
        `_GRAPH_BACKENDS`, reserved for the block. If the result is zero, skip group
        retries and individual probes. The read fails with every empty dcid marked
        unread (`LiveFrameStore._described_labels`)."""
        with self._lock:
            budget = self._free // _GRAPH_BACKENDS
            self._free -= budget * _GRAPH_BACKENDS
        try:
            yield budget
        finally:
            with self._lock:
                self._free += budget * _GRAPH_BACKENDS


_DESCRIPTION_PROBES = _ProbeSlots(_DESCRIPTION_PROBE_SLOTS)


_DESCRIPTION_LABEL_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-description-labels"
)
"""Threads, process-wide, that run a load's description label read beside the frame's own
label read (`_label_refs`). A description read still queued when the frame's read ends is
cancelled and made on the load's own thread, so a busy pool delays no load beyond a serial
read."""


_PROVENANCE_NAME_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-provenance-names"
)
"""Threads, process-wide, that read a load's provenance names beside its label read
(`_label_refs`). A name read still queued when the label read ends is cancelled and made on
the load's own thread, so a busy pool delays no load beyond a serial read."""


def _named_by_arcs(
    arcs_by_bare: Mapping[str, Mapping[str, Sequence[str]] | None],
    bare_to_refs: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """Each ref of `bare_to_refs` labelled by the `name` arcs of its bare dcid in
    `arcs_by_bare` (`label_or_self_name`). A dcid with no name labels none of its refs."""
    labels: dict[str, str] = {}
    for bare, arcs in arcs_by_bare.items():
        label = None if arcs is None else label_or_self_name(arcs.get("name", ()), bare)
        if label is None or bare not in bare_to_refs:
            continue
        for ref in bare_to_refs[bare]:
            labels[ref] = label
    return labels


def _description_deadline(deadline: float) -> float:
    """The absolute monotonic time a description label read started now stops at
    (`_DESCRIPTION_READ_SHARE`), never after the load's `deadline`."""
    now = time.monotonic()
    share = max(0.0, deadline - now) * _DESCRIPTION_READ_SHARE
    return min(deadline, now + min(_DESCRIPTION_READ_SECONDS, share))


def _joined_within_label_max(first: str, joiner: str, second: str) -> str:
    """Two sides of a variable's name joined within `LABEL_MAX` (`joined_label`), so both
    sides and the joiner stay in the name."""
    return joined_label(first, second, joiner=f" {joiner} ")


@dataclass(frozen=True, slots=True)
class _Words:
    """A frame's labels as `LiveFrameStore._resolve_labels` reads them: every label, the ref
    labels the computed variables' names were worded from, the World Development Indicators
    descriptions, whether the frame's reads succeeded, and the refs a card's description labels
    that their read left unread."""

    labels: dict[str, str]
    ref_labels: dict[str, str]
    descriptions: dict[str, str]
    resolved: bool
    unread: tuple[str, ...]
