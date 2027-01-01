"""Record the reads one region's resolution lost, so the response cache stores none of it.

A read that fails, runs past its deadline, or could not start inside a resolution often leaves
the answer using less data than the read would have returned, with no warning. The same applies
when a decision consulted a `StatVar`'s default scope while it was a countries fallback
this request alone took (`note_unsettled_scope`, called by `place.ConsultedPresence`). Two
examples include a dated read checking a sparse observation group and a re-read that names
the provenances under which a no-data answer is withheld. `recording_degraded_reads` binds a record for one region's
resolution (`pipeline.resolve_variable`, `resubmit.resolve_spec_resubmit`). Any site in its
extent notes what it lost with `note_degraded_read`, and the resolution marks its region
`RegionResult.degraded`. The record travels in the context, so the worker threads a
resolution starts with `asyncio.to_thread` or `submit_with_context` note into it. A record
bound inside another passes each note to the outer one as it is noted, unless it is detached,
so a task that outlives the record it started in, such as a trailing preview, still reaches
the records around it. A detached record keeps its notes. The UN leg's reads
(`phase_intake._un_shapes`) bear on the answer only when the UN pass runs, so
`pipeline._fill_gap` notes them then, and a place-options scope's reads
(`place_options.build_place_options_events`) mark only its options, which the response bundle
does not include.

The record spans every pass of a resolution, so a fact noted in a pass reaches the region
whichever pass answers. A reading the part may set aside records into a separate record,
and the outcome that compares readings hands each record on with `carry` under one rule: its
lost reads always, and the scopes it consulted only when the outcome's rule compared that
reading's result. A party reading withdrawn for want of data hands on both
(`pipeline.resolve_variable`), and one withdrawn for another reason its lost reads alone. A
re-election stand-in hands on both when the choice compared it, the winner and the equivalents
ahead of it (`phase_place_materialise._reelect_zero_observation_sibling`), and every
alternate admission reads hands on both (`candidate_admission`).

A read on the request's critical path whose loss the answer survives runs inside
`fail_open_reads`, which bounds it by a budget and notes it when it is lost. A read that ran
out its budget was healthy but slow. It is noted as cut (`DegradedReads.cut`), which leaves
`degraded` and so everything the user sees unchanged: no warning, no degraded leg, no
incomplete trailing event. The answer stands on less than a later request may read, so
no cache stores it. `core.resolve_events` binds one record for the whole request, which every
record not detached passes its notes to, and the response cache and part memo store nothing
of a request whose record has a cut read (`response_cache_flow.CacheScope`,
`PartMemoScope`). A cut read follows a lost read's rule: a detached record keeps it, and
`carry` always hands it on.

A model call that reads the request's words, the house move's questions over the query
(`phase_rank_bind._judge_move`), notes the text it read with `note_words_read`
(`DegradedReads.words`). It leaves `degraded` and `storable` unchanged. The response cache
compares each noted text with the text its layer-2 key contains
(`response_cache_flow.CacheScope`), and stores nothing on layer 2 for a request that read a
text its key lacks. A noted words read follows a cut read's rule: a detached record keeps
it, and `carry` always hands it on.

Only a read that was made and lost is noted. A fact left unknown because no read was made for
it is not: a one-shape bind menu skips the availability read over a named set's places
(`phase_rank_bind._phase_prune_and_rank`), so that shape's availability there is unknown,
and its region is not degraded.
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
    graph_read_cut,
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
    """The reads a resolution lost, by name, in the order they were noted, the statistical variables whose
    unsettled default scope one of its decisions consulted, the reads their fail-open
    budget cut, and the texts of the request a model call read. `unfinished` names the lost reads the
    answer rests on that may finish when the question is asked again.
    `outer` is the record each note passes on to, `None` for a detached record and the
    outermost one."""

    reads: list[str] = field(default_factory=list)
    unsettled: set[str] = field(default_factory=set)
    cut: list[str] = field(default_factory=list)
    words: list[str] = field(default_factory=list)
    unfinished: list[str] = field(default_factory=list)
    outer: DegradedReads | None = field(default=None, repr=False, compare=False)

    @property
    def degraded(self) -> bool:
        """Whether the answer stands on a lost read or an unsettled scope, which the user is
        told of (`RegionResult.degraded`). A cut read is not."""
        return bool(self.reads or self.unsettled)

    @property
    def storable(self) -> bool:
        """Whether a cache may store the result this record covers: only when it is not
        `degraded` and no read was cut."""
        return not (self.degraded or self.cut)

    def merge_into(self, other: DegradedReads) -> None:
        """Merge this record's notes into `other`."""
        other.reads.extend(self.reads)
        other.unsettled.update(self.unsettled)
        other.cut.extend(self.cut)
        other.words.extend(self.words)
        other.unfinished.extend(self.unfinished)


_BESIDE: ContextVar[bool] = ContextVar("search_reads_beside_the_figures", default=False)
"""Whether the reads made fill only what is shown beside the figures (`fail_open_reads`)."""

_RECORD: ContextVar[DegradedReads | None] = ContextVar("search_degraded_reads", default=None)


def _bound_chain() -> Iterator[DegradedReads]:
    """The bound record and each record it passes its notes to, innermost first."""
    record = _RECORD.get()
    while record is not None:
        yield record
        record = record.outer


@contextmanager
def recording_degraded_reads(
    *, detached: bool | None = None, into: DegradedReads | None = None
) -> Generator[DegradedReads]:
    """Collect, for the body of the `with` block and the tasks and threads it starts, the
    reads it swallows. A record not `detached` passes each note on to the record bound around
    it as it is noted, so a note made after the block closed still reaches the outer record. A
    `detached` record keeps them. Given `into`, the block records into that record, which
    belongs to one reading recorded over several blocks, and is detached: its owner includes it
    (`carry`), so `into` with `detached=False` raises `TypeError`."""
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
    """`read` was lost or could not start, and the answer stands without it. `unfinished` says
    that the same question may get another answer when asked again
    (`DegradedReads.unfinished`), which a fault in the code does not. Outside a record it notes
    nothing."""
    for record in _bound_chain():
        record.reads.append(read)
        if unfinished and not _BESIDE.get():
            record.unfinished.append(read)


def note_cut_read(read: str) -> None:
    """`read` ran out its fail-open budget or its model did not answer, so no cache stores the
    answer, which the user is not told of. Outside a record it notes nothing."""
    for record in _bound_chain():
        record.cut.append(read)


def note_words_read(text: str) -> None:
    """The answer read `text`, the request's words, through a model call or
    a catalogue answer's scope, which the response cache compares with the text its
    layer-2 key contains. Outside a record it notes nothing."""
    for record in _bound_chain():
        record.words.append(text)


def note_unsettled_scope(stat_var: str) -> None:
    """A decision consulted `stat_var`'s default scope while it was a countries
    fallback this request alone took, which a later request may read over every place with
    data. Outside a record it notes nothing."""
    for record in _bound_chain():
        record.unsettled.add(stat_var)


def carry(record: DegradedReads, *, consulted: bool = True) -> None:
    """Note in the bound record what a detached `record` recorded: its lost, cut and words
    reads, and the scopes it consulted when `consulted`, as a reading the answer stands on
    does. A reading the answer passed over hands on its lost, cut and words reads alone.
    Outside a record it notes nothing."""
    for outer in _bound_chain():
        outer.reads.extend(record.reads)
        outer.cut.extend(record.cut)
        outer.words.extend(record.words)
        outer.unfinished.extend(record.unfinished)
        if consulted:
            outer.unsettled.update(record.unsettled)


def attach(record: DegradedReads) -> None:
    """Include a detached `record` into the bound record, its consulted scopes too
    (`carry`), and pass each note made in it from here on to the bound record, as a record
    bound inside it does. The reading represented by `record` becomes the one the answer stands on,
    and the reads it started may still note. Outside a record it includes nothing."""
    carry(record)
    record.outer = _RECORD.get()


LOST_READ_ERRORS: Final = (
    EngineInfraError,
    TimeoutError,
    GraphCapExceededError,
    *UPSTREAM_READ_ERRORS,
)
"""What a read that fails open loses to: an infrastructure failure of the graph or LLM client
(`EngineInfraError`, `GraphInfraError` among them), a deadline it crossed (a graph
`GraphDeadlineExceededError`, or a `TimeoutError` such as a single-flight `WaitTimeout`), a
response past its byte cap (`dfo_data_tools.datacommons.graph.errors.GraphCapExceededError`, which the engine's own cap error
extends), an SDMX failure, or an upstream answer the read could not use. A fault in the code,
such as a `ValueError`, `TypeError` or pydantic `ValidationError`, is none of these and
raises."""


@dataclass(frozen=True)
class ReadBudget:
    """A read's time limit: `deadline` must not exceed `request_deadline`, which is `None`
    when the request has no deadline. A `fail_open_reads` block sets a budget. A read such as
    `related_read` can also set a separate budget outside that block."""

    deadline: float
    request_deadline: float | None

    @classmethod
    def from_now(cls, budget_s: float, *, request_deadline: float | None) -> ReadBudget:
        """`budget_s` from now, or `request_deadline` when that comes first."""
        deadline = time.monotonic() + budget_s
        if request_deadline is not None:
            deadline = min(deadline, request_deadline)
        return cls(deadline=deadline, request_deadline=request_deadline)

    def ran_out(self, exc: BaseException) -> bool:
        """Whether `exc` is a deadline error (`TimeoutError`, `GraphDeadlineExceededError`)
        raised after this budget expired but before the request deadline. The clock identifies
        which deadline fired, while the exception message does not. Callers must check as the read
        ends, since checking later could classify an earlier failure as a cut. An error after
        the request deadline is not a budget timeout."""
        # A transport cap can fire inside a longer scope. Its marker survives
        # hand-off to a caller joining the read after its deadline.
        if graph_read_cut(exc):
            return True
        if not isinstance(exc, TimeoutError | GraphDeadlineExceededError):
            return False
        now = time.monotonic()
        return now >= self.deadline and (
            self.request_deadline is None or now < self.request_deadline
        )


_SCOPE: ContextVar[ReadBudget | None] = ContextVar("search_fail_open_scope", default=None)
"""The budget of the innermost `fail_open_reads` block, whose `request_deadline` is the one
bound outside every such block."""


def scope_budget_ran_out(exc: BaseException) -> bool:
    """Whether the graph cap or the innermost fail-open budget cut this read."""
    scope = _SCOPE.get()
    return graph_read_cut(exc) if scope is None else scope.ran_out(exc)


def note_lost_read(
    read: str, exc: BaseException, *, cut: bool | None = None, beside: bool = False
) -> None:
    """Note `read`, lost to `exc`, or cut when its budget expired. `cut` is that
    decision, made by the read's budget where the read ended (`ReadBudget.ran_out`),
    for a read joined later than it ended. With no `cut`, `exc` is weighed now against the
    innermost `fail_open_reads` block's budget, which applies when a site notes the read as
    it ends. A read that is healthy but slower than its budget leaves an answer served as
    if whole and stored by no cache, while a failed read, or one past the request's
    deadline, leaves a degraded one. `beside` says that the read was to fill only what is
    shown beside the figures, as labels, suggestions and previews are, so the answer is not
    `DegradedReads.unfinished` without it. Every site that notes a read lost to an exception
    notes it here, so the rule applies wherever the read ran."""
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
    """Bound every read made in the block, and swallow the one it loses.

    The block's reads run under `budget_s` from entry, or the bound request deadline when
    that comes first (`dfo_data_tools.platform.runtime.request_deadline`), so a stalled read on the request's
    critical path can delay the request by at most that budget. The bound is the ambient deadline the
    graph and SDMX clients narrow each read with (`bounded_deadline`), so it reaches reads
    whose method has no deadline parameter, the waits that narrow by it, and the reads of worker
    threads that copy the context (`asyncio.to_thread`, `submit_with_context`) once the
    block has started them. It only narrows: a scope inside another, or under a nearer
    request deadline, keeps the nearer bound. Yields the bound.

    A read lost to one of `LOST_READ_ERRORS` ends the block, and the code after the block
    runs, so a site sets its fallback before the block. The lost read is noted as `name`
    (`note_lost_read`) unless the block's budget ran out first (`scope_budget_ran_out`):
    a deadline error raised once the block's deadline passed, while that deadline is earlier
    than the request deadline, which has not passed. Such a result is dropped, logged
    and noted as cut, so the answer stands without it unwarned and no cache stores it. The
    warning logged for a lost read names what the read covered, `about` (the variables,
    places or groups it was to read), and includes the traceback unless the read ran past a
    deadline, whose exception says nothing more. With `log_error_text` unset, for a read of a
    caller's ids, which the error can quote, a lost read's log line gives the error's type
    alone, with no traceback. `beside` is `note_lost_read`'s, for every read made in the block. Every other exception
    propagates. A read
    whose failure fails the request keeps the request's deadline and stays outside such a
    block, as `convertibility._dated_plan` does."""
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
                "%s dropped for %s: graph read cut within %.1f s scope: %s"
                if graph_read_cut(exc)
                else "%s dropped for %s: its %.1f s budget ran out: %s",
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
    """Free the frames a swallowed `exc` passed. `contextlib` keeps the error in the frame
    that ends the block, and the traceback refers to that frame, so the two would keep every
    caller's frame until a garbage collection."""
    exc.__traceback__ = None
