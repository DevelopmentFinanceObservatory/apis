"""Record the reads a region's resolution lost or cut, so the response cache stores no answer
standing on them.

A lost read marks the region degraded. A read cut by its fail-open budget was healthy but slow:
nothing is shown to the user, but no cache stores the answer. The record travels in the context,
into worker threads. Only a read that was made and lost is noted.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Final

from dfo_apis.search.runtime.errors import (
    UPSTREAM_READ_ERRORS,
    EngineInfraError,
    may_answer_later,
)
from dfo_data_tools.datacommons.graph.errors import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline

logger = logging.getLogger(__name__)


@dataclass
class DegradedReads:
    """The reads a resolution lost or cut. `outer` receives each note, None for a detached or
    outermost record.
    """

    reads: list[str] = field(default_factory=list)
    unsettled: set[str] = field(default_factory=set)
    cut: list[str] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    unfinished: list[str] = field(default_factory=list)
    outer: DegradedReads | None = field(default=None, repr=False, compare=False)

    @property
    def degraded(self) -> bool:
        return bool(self.reads or self.unsettled)

    @property
    def storable(self) -> bool:
        return not (self.degraded or self.cut)


_BESIDE: ContextVar[bool] = ContextVar("search_reads_beside_the_figures", default=False)
_RECORD: ContextVar[DegradedReads | None] = ContextVar("search_degraded_reads", default=None)


def _bound_chain() -> Iterator[DegradedReads]:
    record = _RECORD.get()
    while record is not None:
        yield record
        record = record.outer


@contextmanager
def recording_degraded_reads(
    *, detached: bool | None = None, into: DegradedReads | None = None
) -> Generator[DegradedReads]:
    """Collect the reads noted in the block and the threads and tasks it starts.

    A record not `detached` passes each note outward as it is made, so late notes still arrive.
    `into` records into an existing record, which is detached, so `detached=False` with it raises
    `TypeError`.
    """
    if into is not None and detached is False:
        raise TypeError("a record given as `into` is detached; its owner carries it")
    outer = None if detached else _RECORD.get()
    record = into if into is not None else DegradedReads(outer=outer)
    token = _RECORD.set(record)
    try:
        yield record
    finally:
        _RECORD.reset(token)


def note_degraded_read(read: str, *, unfinished: bool = False) -> None:
    """`read` was lost. `unfinished` says asking again may give another answer."""
    for record in _bound_chain():
        record.reads.append(read)
        if unfinished and not _BESIDE.get():
            record.unfinished.append(read)


def note_cut_read(read: str) -> None:
    """`read` ran out its budget or its model did not answer."""
    for record in _bound_chain():
        record.cut.append(read)


def note_words_read(text: str) -> None:
    """The answer read `text` through a model call, which the response cache compares with its
    layer-2 key.
    """
    for record in _bound_chain():
        record.words.append(text)


def note_unsettled_scope(stat_var: str) -> None:
    """A decision used `stat_var`'s default scope while it was a countries fallback that only this
    request took.
    """
    for record in _bound_chain():
        record.unsettled.add(stat_var)


def carry(record: DegradedReads, *, consulted: bool = True) -> None:
    """Note a detached `record` in the bound one. Its consulted scopes go only when `consulted`, for
    a reading the answer stands on.
    """
    for outer in _bound_chain():
        outer.reads.extend(record.reads)
        outer.cut.extend(record.cut)
        outer.words.extend(record.words)
        outer.unfinished.extend(record.unfinished)
        if consulted:
            outer.unsettled.update(record.unsettled)


def attach(record: DegradedReads) -> None:
    """`carry` a detached record and pass its later notes on too."""
    carry(record)
    record.outer = _RECORD.get()


LOST_READ_ERRORS: Final = (
    EngineInfraError,
    TimeoutError,
    GraphCapExceededError,
    *UPSTREAM_READ_ERRORS,
)
"""What a read that fails open may lose to. A fault in the code, such as `ValueError` or
`TypeError`, is not among these and raises.
"""


@dataclass(frozen=True)
class ReadBudget:
    deadline: float
    request_deadline: float | None

    @classmethod
    def from_now(cls, budget_s: float, *, request_deadline: float | None) -> ReadBudget:
        deadline = time.monotonic() + budget_s
        if request_deadline is not None:
            deadline = min(deadline, request_deadline)
        return cls(deadline=deadline, request_deadline=request_deadline)

    def ran_out(self, exc: BaseException) -> bool:
        """Whether `exc` is a deadline error raised by this budget and not the request deadline.

        Call as the read ends: later, an earlier failure could read as a cut.
        """
        if not isinstance(exc, TimeoutError | GraphDeadlineExceededError):
            return False
        now = time.monotonic()
        return now >= self.deadline and (
            self.request_deadline is None or now < self.request_deadline
        )


_SCOPE: ContextVar[ReadBudget | None] = ContextVar("search_fail_open_scope", default=None)


def scope_budget_ran_out(exc: BaseException) -> bool:
    scope = _SCOPE.get()
    return scope is not None and scope.ran_out(exc)


def note_lost_read(
    read: str, exc: BaseException, *, cut: bool | None = None, beside: bool = False
) -> None:
    """Note `read`, lost to `exc`, or cut when its budget expired.

    Every site noting a read lost to an exception notes it here. Pass `cut` for a read joined later
    than it ended. `beside` marks a read that only fills what is shown beside the figures.
    """
    if cut is None:
        cut = scope_budget_ran_out(exc)
    if cut:
        note_cut_read(read)
    else:
        note_degraded_read(read, unfinished=not beside and may_answer_later(exc))


@contextmanager
def fail_open_reads(
    name: str,
    *,
    budget_s: float,
    about: Mapping[str, object] | None = None,
    log_error_text: bool = True,
    beside: bool = False,
) -> Generator[float]:
    """Bound the block's reads by `budget_s` and swallow the one it loses.

    A lost read ends the block and code after it runs, so set the fallback before it. A read that
    fails the request must stay outside such a block. Other exceptions propagate. Unset
    `log_error_text` for a read of a caller's ids, which the error can quote.
    """
    bound = time.monotonic() + budget_s
    ambient = bounded_deadline(None)
    deadline = bound if ambient is None else min(bound, ambient)
    outer = _SCOPE.get()
    scope = ReadBudget(
        deadline=deadline, request_deadline=ambient if outer is None else outer.request_deadline
    )
    token = _SCOPE.set(scope)
    beside_token = _BESIDE.set(beside or _BESIDE.get())
    try:
        with request_deadline(deadline):
            yield deadline
    except LOST_READ_ERRORS as exc:
        kind = type(exc).__name__
        error = f"{kind}: {exc}" if log_error_text else kind
        if scope.ran_out(exc):
            logger.info(
                "%s dropped for %s: its %.1f s budget ran out: %s",
                name,
                dict(about or {}),
                budget_s,
                error,
            )
            note_cut_read(name)
            _drop_traceback(exc)
            return
        logger.warning(
            "%s lost for %s: %s",
            name,
            dict(about or {}),
            error,
            exc_info=log_error_text
            and not isinstance(exc, TimeoutError | GraphDeadlineExceededError),
        )
        note_degraded_read(name, unfinished=not beside and may_answer_later(exc))
        _drop_traceback(exc)
    finally:
        _BESIDE.reset(beside_token)
        _SCOPE.reset(token)


def _drop_traceback(exc: BaseException) -> None:
    """`contextlib` keeps the error in the ending frame and the traceback refers back, keeping every
    caller's frame alive until a collection.
    """
    exc.__traceback__ = None
