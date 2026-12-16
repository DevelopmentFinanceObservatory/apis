"""Work deadlines for the writers of a version's objects that no worker request bounds.

Takedown trusts that no upload or copy for a version lands later than
`takedown.WRITER_DEADLINE` after its withdrawal (`dfo_apis.datasets.serving.builds.takedown`).
Every writer reads the withdrawal after its work deadline starts counting, so a writer that
lands nothing past its deadline keeps that fence when the deadline is shorter. Two writers run
outside a worker request and take their deadline here: the build thread an inline route 8
request starts (`INLINE_BUILD_SECONDS`, `dfo_apis.v2.builds`) and each pin's keep in
`datasets-maintenance admin migrate-pins` (`PIN_KEEP_SECONDS`,
`dfo_apis.maintenance.pin_migration`). The checks below keep both under the fence at import.

`DeadlineObjects` checks the deadline before it opens an object and again before the upload
completes, since a resumable upload stores the object only as it closes, and a raise before
then stores nothing. `DeadlineCopies` checks it before each copy. Past the deadline both raise
`WorkDeadlinePassed`.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import timedelta

from dfo_apis.datasets.serving.builds.takedown import WRITER_DEADLINE
from dfo_apis.datasets.serving.reads.persisted_responses import WorkDeadlinePassed
from dfo_apis.stores.artifacts.named import NamedCopies, NamedObjects, ObjectSink

# An inline build's work deadline, as long as a worker run's (`lease.RUN_DEADLINE_SECONDS`). The
# 300 seconds under the fence cover the completion of an upload begun before it.
INLINE_BUILD_SECONDS = 1_500
# One pin's keep in `migrate-pins`: it copies or places a version's few files.
PIN_KEEP_SECONDS = 600

# The clock deadlines are counted on, the one `DefinitionDeps.deadline` is read against.
_now = time.monotonic

for _bound in (INLINE_BUILD_SECONDS, PIN_KEEP_SECONDS):
    if timedelta(seconds=_bound) >= WRITER_DEADLINE:
        raise RuntimeError("a writer's work deadline must end before the writer deadline")


def deadline_after(seconds: float) -> float:
    """The monotonic instant `seconds` from now."""
    return _now() + seconds


def check_deadline(deadline: float, step: str) -> None:
    """Raise `WorkDeadlinePassed` when the monotonic `deadline` has passed before `step`."""
    if _now() >= deadline:
        raise WorkDeadlinePassed(f"the work deadline passed before {step}")


class DeadlineObjects:
    """`NamedObjects` whose objects land only before `deadline`, a monotonic instant."""

    def __init__(self, objects: NamedObjects, *, deadline: float) -> None:
        self._objects = objects
        self._deadline = deadline

    @property
    def bucket(self) -> str:
        return self._objects.bucket

    @contextmanager
    def create(self, object_name: str, *, content_type: str) -> Generator[ObjectSink]:
        check_deadline(self._deadline, f"creating {object_name!r}")
        with self._objects.create(object_name, content_type=content_type) as sink:
            yield sink
            check_deadline(self._deadline, f"completing {object_name!r}")


class DeadlineCopies:
    """`NamedCopies` that start a copy only before `deadline`, a monotonic instant."""

    def __init__(self, copies: NamedCopies, *, deadline: float) -> None:
        self._copies = copies
        self._deadline = deadline

    def copy(self, object_name: str, *, size: int, sha256: str) -> bool:
        check_deadline(self._deadline, f"copying {object_name!r}")
        return self._copies.copy(object_name, size=size, sha256=sha256)


__all__ = [
    "INLINE_BUILD_SECONDS",
    "PIN_KEEP_SECONDS",
    "DeadlineCopies",
    "DeadlineObjects",
    "check_deadline",
    "deadline_after",
]
