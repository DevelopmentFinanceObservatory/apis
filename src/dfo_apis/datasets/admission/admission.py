"""Admission checks run before materialisation or network calls.

`bounded_materialise_slot` reserves the bytes a whole frame has on the process's
`ledger.ByteLedger` before a mint, a rebuild, a head render, an observations read or an analysis
run touches frame bytes, and caps waiting at both the configured wait and client deadline. Every
ask is a `pricing.Price`, computed from records before the holder reads a frame byte. A request
reads the code index and coverage of the graph release it bound at entry. `ByteLedger.exclusive`
has the whole ledger, and a release swap runs under it, so a swap never overlaps a frame holder.
A holder never grows: a slot entered while the context has a reservation on the same ledger
raises `RuntimeError`. A request confirms that the service still serves its bound release
(`dfo_data_tools.release.serving.service.Release.served`) before it waits for bytes, while it waits and once it
has them, and is refused with retryable `MintBackpressure` when a swap replaced it, so a request
that has bytes builds its frame beside the one release the service serves. A request waiting for
bytes or for its turn at a shared rebuild or render (`RebuildFlights.turn`) refuses within
`STALE_CHECK_SECONDS` of the swap. Before it waits, a request can have a replaced release for as
long as its head checks, its graph reads, member resolution, the estimate and the budget decision
take, beside the frames of the requests that have bytes. It cannot start again on the served
release, since its doors resolve members, read heads and capture the code index before they wait,
and a restart would mix those with the new release's coverage. A retry binds the served release at
entry. A mint has bytes only while it builds (`serve.build_version`), so a swap can also run once
its build has ended, while it describes and records the version and advances the head under the
release it bound. That head states the release, code index and dependencies its build ran under, as
a head written immediately before the swap does, and the head check judges both by their fingerprints. The
rendering the mint then makes reserves again, and its slot refuses a replaced release.

A background mint (`dfo_apis.datasets.admission.background_admission`) is the ledger's background class: it
reserves only without waiting, within the background cap and while no ask is queued, and never
waits for another caller's rebuild. Where a foreground caller would wait or be refused, it is
refused with `MintBackgroundDeclined`.

A reservation covers a frame for as long as its work runs. An error's traceback can keep the
frame until the door has answered the error, after the bytes are given back.

`RebuildFlights` lets concurrent callers share one rebuild of a subject. While a Studio caller
waits on a rebuild an outside caller leads, the leader's ask for bytes is charged to the Studio
class, so the Studio reserve builds it. `sync_estimate`
models dispatch from one coverage snapshot: it groups by request-batch key and window years,
then applies the same lane and `StatVar` chunk rules as materialisation.

Uncovered statistical variables contribute zero priced rows or requests. The estimate counts them separately
and refuses more than 700 with a 422 member-cardinality error. Sync budgets assess covered costs,
so an uncovered request always runs inline by design. A subject-only request that binds no entity
is uncovered and is priced as the same request naming each country would be: zero, with the
materialiser's row ceiling as its bound. Over-budget requests face separate async row and request
ceilings. `ContainedIn` bindings are unbound to avoid a graph read. A range window clips the row
estimate only: requests are priced across all years, as the fetch sends them. `latest` uses all
years for row estimates and preserves `c[TIME_PERIOD]=LATEST` for SDMX request-size estimates. It
also prices one more read at one year of each covered member that can make it, the read a
member makes when an observation group of it ends after the year it elects
(`dfo_data_tools.materialise.run.served_rows.elected_latest_year`). A member whose observation groups all end in one year, at or before
the index's build year, makes one read and is priced one (`_members_read_twice`). A
member that binds no role prices `CoverageIndex.exhaustive_single_axis_filter`, the entity list
its fetch sends.

Excel estimates count data rows against one sheet's room, or two sheets' when the render
can keep totals on a second sheet (`xlsx_splits_totals`). The writer enforces each sheet's
rows, columns and cell lengths after fetch.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection, Generator, Hashable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from dfo_apis.datasets.admission.background_admission import admission_headroom
from dfo_apis.datasets.admission.ledger import (
    ByteLedger,
    CallerClass,
    Reservation,
    caller_class,
    held_reservation,
    rss_bytes,
)
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.frames.output_options import movable_totals_roles
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.runtime.timings import count, label, phase
from dfo_apis.datasets.wire.refusals.mint import MintBackgroundDeclined, MintBackpressure
from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration, PartyRow
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Estimate, Role
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.formats import (
    EXCEL_MAX_ROWS,
    ExcelLimitError,
    check_excel_rows,
)
from dfo_data_tools.materialise.run.generation import (
    request_batch_key,
    stat_var_chunk_positions,
)
from dfo_data_tools.materialise.run.group_generation import (
    dispatch_lanes,
)
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.run.served_rows import (
    family_latest_year,
    time_period_for_window,
)
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

logger = logging.getLogger(__name__)

_STAT_VAR_PREFIX = "dcid:"

LEDGER_LIFT_KEPT = "datasets_ledger_lift_kept"
"""The event of the line a shared rebuild's leader logs when its lift lapsed after its grant
and its bytes did not fit its own class, so it keeps the Studio bytes it was granted
(`_Flight.leading`)."""

# Coverage cannot price uncovered members, so this separate cap bounds their count.
UNCOVERED_MEMBER_CAP = 700

# How long a request waits for ledger bytes or a rebuild turn between looks at whether the
# service still serves its bound release.
STALE_CHECK_SECONDS = 0.1


def sliced_wait(
    attempt: Callable[[float], bool], *, ends: float, keep_waiting: Callable[[], bool] | None
) -> bool:
    """Wait until `attempt` succeeds or the monotonic time `ends`, and return whether it did.

    `attempt` waits up to the seconds it is given and says whether it got what it waits for.
    With `keep_waiting` it is called in slices of `STALE_CHECK_SECONDS`, `keep_waiting` is
    asked before each, and a false answer ends the wait. The slices add up to the time left
    until `ends` and no more. A past `ends` makes one zero-wait attempt.
    """
    if keep_waiting is None:
        return attempt(max(0.0, ends - time.monotonic()))
    while keep_waiting():
        remaining = ends - time.monotonic()
        if attempt(max(0.0, min(remaining, STALE_CHECK_SECONDS))):
            return True
        if remaining <= STALE_CHECK_SECONDS:
            return False
    return False


def bound_release_served() -> Callable[[], bool]:
    """Whether the service still serves the graph release bound to the request now."""
    release = current_release()
    return lambda: release.served


_no_wait: ContextVar[bool] = ContextVar("datasets_materialise_no_wait", default=False)

_wait_limit: ContextVar[tuple[float, float] | None] = ContextVar(
    "datasets_materialise_wait_limit", default=None
)

_keying: ContextVar[bool] = ContextVar("datasets_materialise_keying", default=False)


class SlotWhileKeying(Exception):
    """A `bounded_materialise_slot` entered while keying (`keying_holds_no_bytes`), raised at
    once in place of any reservation or wait. A key thread waits on no ledger, so a key that
    reaches a slot is keyed again where the slot may wait, as a key that needs a render is."""


@contextmanager
def keying_holds_no_bytes() -> Generator[None]:
    """Make every `bounded_materialise_slot` entered in the block raise `SlotWhileKeying` at
    once, for keying on the analysis key executor (`doors.analysis._key_job`), whose few
    threads also answer stored answers, so a full ledger never has one."""
    token = _keying.set(True)
    try:
        yield
    finally:
        _keying.reset(token)


@contextmanager
def refusing_materialise_waits() -> Generator[None]:
    """Make every `bounded_materialise_slot` entered in the block reserve with no wait, so a
    job that must never queue for ledger bytes refuses at once whichever slot it reaches."""
    token = _no_wait.set(True)
    try:
        yield
    finally:
        _no_wait.reset(token)


@contextmanager
def limiting_materialise_waits(seconds: float, *, until: float) -> Generator[None]:
    """Make every `bounded_materialise_slot` entered in the block wait at most `seconds` each
    time it asks, and never past the monotonic time `until`, whatever its own wait."""
    token = _wait_limit.set((seconds, until))
    try:
        yield
    finally:
        _wait_limit.reset(token)


@contextmanager
def bounded_materialise_slot(
    ledger: ByteLedger | None,
    *,
    charge: Price,
    wait_seconds: float,
    deadline: float | None = None,
) -> Generator[Reservation | None]:
    """Reserve `charge`, a holder's price (`pricing`), on `ledger` for the request's caller
    class (`ledger.caller_class`), waiting up to the smaller of `wait_seconds` and the
    remaining deadline, and yield the reservation, so a holder that frees bytes before its work
    ends can shrink it (`ledger.Reservation.shrink_to`). It yields `None` with no ledger.

    `deadline` is an absolute monotonic timestamp. A past deadline makes one zero-wait attempt.
    Inside `refusing_materialise_waits` the wait is zero, and `limiting_materialise_waits` shortens
    it. Inside `keying_holds_no_bytes` the
    slot raises `SlotWhileKeying` before anything else, a missing ledger included. A missing
    ledger skips the limit. Failure to reserve raises retryable `MintBackpressure`
    (503), whose `for_swap` says whether a release swap was the cause: the wait's last look at the
    release says so, or, when that look found it served, a read of the ledger and the release as
    the wait ends. A swap that fails in the instant between the end of the wait and that read
    counts as no swap.
    The wait records as the `materialise_wait` phase and adds its whole milliseconds to the
    `permit_wait_ms` count. The grant labels the request's `datasets.timings` line with the
    price's kind (`ledger_kind`) and bytes (`ledger_ask_bytes`), the bytes reserved by each class after
    it (`ledger_held_studio_bytes`, `ledger_held_outside_bytes`,
    `ledger_held_background_bytes`) and the resident bytes then (`rss_bytes`), and the release
    labels the resident bytes when the work ends (`rss_release_bytes`). A resident read that
    fails leaves its label out and fails nothing.

    Whether the service still serves the request's bound release is asked before the wait and
    every `STALE_CHECK_SECONDS` of it, outside the ledger's lock, and a false answer raises
    `MintBackpressure` with nothing reserved, so a waiting caller drops a replaced release within
    one such slice. It is asked again once the bytes are stored, when no swap can run, and a false
    answer there gives them back and raises the same. Every check runs inside the
    `materialise_wait` phase.

    A background caller makes one attempt with no wait (`ByteLedger.try_reserve`), and raises
    `MintBackgroundDeclined` where a foreground caller would wait or raise `MintBackpressure`, a
    replaced release included. An ask above the background class's cap declines the same way
    without an attempt, since a foreground caller can reserve more bytes.

    An outside caller leading a shared rebuild (`RebuildFlights.turn`) reserves as Studio
    while a Studio caller waits on that rebuild (`ByteLedger.reserve`'s `lift`): it asks as
    Studio when one waits as it asks, moves to the Studio class in its place in the queue
    within one `STALE_CHECK_SECONDS` slice of one starting to wait, and returns to its
    class within one slice of the last one leaving. Once granted as Studio, its bytes move
    back to its class when the last Studio caller leaves, or at once when none waits by
    the grant, if they fit there then (`ledger.Reservation.unlift`). Bytes that do not fit
    stay Studio's until the slot ends, with one `datasets_ledger_lift_kept` line, since a
    running build keeps its reservation. So the Studio caller's wait on the rebuild is a wait
    on the Studio reserve, and a rebuild no Studio caller waits on any longer has no Studio
    bytes that its class has room for.

    A slot entered while the context has a reservation on `ledger` raises `RuntimeError`
    before it asks for anything, since a holder never grows (`pricing`, rule 3).

    The reservation covers a frame for as long as the work inside the slot runs. The function
    that enters the slot binds no frame in its locals, so a slot that ends without an error
    gives its bytes back with the frame freed. An error's traceback can keep the frame until the
    door has answered the error, after the bytes are given back.
    """
    if _keying.get():
        raise SlotWhileKeying()
    if ledger is None:
        yield None
        return
    kind = charge.kind.value
    held = held_reservation()
    if held is not None and held.ledger is ledger:
        raise RuntimeError(
            f"a {kind} slot was entered while the context holds a {held.kind} reservation"
        )
    served = bound_release_served()
    replaced = False

    def still_waiting() -> bool:
        nonlocal replaced
        replaced = not served()
        return not replaced

    caller = caller_class()
    flight = _leading.get()
    lift = flight.is_lifted if flight is not None and caller is CallerClass.outside else None
    ask = charge.bytes
    background = caller is CallerClass.background
    _wait_seconds = 0.0 if _no_wait.get() else float(wait_seconds)
    if (limit := _wait_limit.get()) is not None:
        seconds, until = limit
        _wait_seconds = max(0.0, min(_wait_seconds, seconds, until - time.monotonic()))
    if deadline is not None:
        _wait_seconds = max(0.0, min(_wait_seconds, deadline - time.monotonic()))
    refusal = MintBackgroundDeclined if background else MintBackpressure
    started = time.perf_counter()
    with phase("materialise_wait"):
        if background:
            fits = ask <= ledger.cap(caller)
            reservation = (
                ledger.try_reserve(ask, caller=caller) if fits and still_waiting() else None
            )
        else:
            reservation = ledger.reserve(
                ask,
                caller=caller,
                timeout=_wait_seconds,
                keep_waiting=still_waiting,
                lift=lift,
                poll_seconds=STALE_CHECK_SECONDS,
            )
    if reservation is None:
        # Read before anything else runs, so that a swap that ends next is still the cause.
        for_swap = replaced or ledger.swapping() or not served()
    count("permit_wait_ms", round((time.perf_counter() - started) * 1000))
    if reservation is None:
        raise refusal(ask_bytes=ask, for_swap=for_swap)
    reservation.kind = kind
    with reservation:
        with phase("materialise_wait"):
            still_served = served()
        if not still_served:
            raise refusal(ask_bytes=ask, for_swap=True)
        label_grant(ledger, reservation)
        leading = (
            flight.leading(reservation)
            if flight is not None and reservation.lifted_from is not None
            else nullcontext()
        )
        try:
            with leading:
                yield reservation
        finally:
            _label_rss("rss_release_bytes")


def label_grant(ledger: ByteLedger, reservation: Reservation) -> None:
    """Label the request's timings line with the kind and bytes of `reservation`, what each
    class has reserved and the resident bytes."""
    label("ledger_kind", reservation.kind)
    label("ledger_ask_bytes", str(reservation.ask))
    for caller, held in ledger.held_by_class().items():
        label(f"ledger_held_{caller.value}_bytes", str(held))
    _label_rss("rss_bytes")


def _label_rss(name: str) -> None:
    """Label the request's timings line `name` with the resident bytes now. A read that fails
    (no `/proc/self/statm`, an unsupported platform) leaves the label out, since the label is
    a measurement for the log and the request it describes must not fail for want of it."""
    try:
        resident = rss_bytes()
    except Exception:  # any platform read failure leaves the optional label out
        return
    label(name, str(resident))


@dataclass(eq=False)
class _Flight:
    """One running rebuild of a subject: `finished` is set when it ends, and it is lifted while
    a Studio caller waits on it, when its leader's ledger ask is charged to Studio."""

    finished: threading.Event = field(default_factory=threading.Event)
    _studio_waiters: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # The leader's reservation granted as Studio, until its lift lapses (`leading`).
    _granted: Reservation | None = None

    def is_lifted(self) -> bool:
        """Whether a Studio caller waits on the rebuild now."""
        return self._studio_waiters > 0

    @contextmanager
    def studio_waiting(self) -> Generator[None]:
        """Count a Studio caller waiting on the rebuild for the block. The last one to leave
        lapses the lift of a reservation the leader was granted as Studio (`leading`)."""
        with self._lock:
            self._studio_waiters += 1
        try:
            yield
        finally:
            with self._lock:
                self._studio_waiters -= 1
                if self._studio_waiters == 0:
                    self._lapse()

    @contextmanager
    def leading(self, reservation: Reservation) -> Generator[None]:
        """Bind `reservation`, the leader's grant as Studio for its lifted ask, for the block,
        so the lift lapses when the last Studio caller leaves, or at once when none waits now
        (`_lapse`)."""
        with self._lock:
            self._granted = reservation
            if self._studio_waiters == 0:
                self._lapse()
        try:
            yield
        finally:
            with self._lock:
                self._granted = None

    def _lapse(self) -> None:
        """Move the leader's Studio grant back to its class (`ledger.Reservation.unlift`),
        or log one `datasets_ledger_lift_kept` line when it does not fit there and keeps it.
        Called with `_lock`. It runs once for a grant: a Studio caller who arrives later
        does not lift the grant again."""
        granted, self._granted = self._granted, None
        if granted is None or granted.unlift():
            return
        logger.info(
            "ledger lift kept kind=%s bytes=%d",
            granted.kind,
            granted.ask,
            extra={
                JSON_FIELDS_ATTR: {
                    "event": LEDGER_LIFT_KEPT,
                    "kind": granted.kind,
                    "held_bytes": granted.ask,
                    "asked_as": None if granted.lifted_from is None else granted.lifted_from.value,
                }
            },
        )


# The rebuild the request in context leads, bound for the body of its `RebuildFlights.turn`.
_leading: ContextVar[_Flight | None] = ContextVar("datasets_leading_rebuild", default=None)


@dataclass(frozen=True)
class _Kept:
    """What a piece of work answered and when that answer lapses (`RebuildFlights.kept`)."""

    value: Any
    until: datetime


# The answers `RebuildFlights.kept` holds per process, lapsed ones included. Past it the one
# stored longest ago is dropped, and its work then runs again when asked.
KEPT_ANSWERS_MAX = 1_000


class RebuildRunning(Exception):
    """A rebuild of the subject runs, and the caller has an answer without it
    (`RebuildFlights.turn` with `joins` false)."""


class RebuildFlights:
    """Lets the callers that need one rebuild of a subject, or one render of a stored
    version's rendering, share it, within this process.

    A rebuild that advances a subject's head serves every caller that needs it, so the
    definition and frame refresh doors take a turn here, keyed by the subject's id, before
    re-materialising. A render that links a rendering under a stored version serves every
    caller asking that version for it, so `current.head_rendering` takes a turn here, keyed by
    the subject, the version and the rendering's keys, before it renders. The two kinds of key
    never meet, so a rebuild's turn ends when its head advances and the render its caller asks
    for then takes a separate turn. Two instances can still rebuild one subject together:
    version inserts are `ON CONFLICT DO NOTHING` and `HeadWriter.advance_head` is a
    compare-and-swap on the observed run, so the second records its run and moves no head.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[Hashable, _Flight] = {}
        self._kept: dict[Hashable, _Kept] = {}
        self._ended = 0

    @property
    def ended(self) -> int:
        """How many turns in this process have ended, of any key, including a waiter's that ran
        beside another after a failed rebuild. A caller takes the count before it reads the head
        and compares it inside its turn. A rebuild here whose turn ended in between moved it."""
        with self._lock:
            return self._ended

    def _claim(self, key: Hashable, flight: _Flight) -> _Flight | None:
        """Register `flight` as the running work of `key` and return `None`, or return the
        work already running."""
        with self._lock:
            running = self._running.get(key)
            if running is None:
                self._running[key] = flight
            return running

    def kept[T](
        self,
        key: Hashable,
        work: Callable[[], T],
        *,
        now: Callable[[], datetime],
        lasts: timedelta,
        deadline: float | None,
        wait_seconds: float,
    ) -> T:
        """What `work` answered for `key`, served in this process until `lasts` after it ended.

        Callers that find no answer kept share one run in a turn (`turn`, whose refusals of a
        waiter this raises). Work that raises keeps nothing, and each waiter then runs its own.
        A lapsed answer stays readable (`last_kept`) until the next one for `key` replaces it or
        `KEPT_ANSWERS_MAX` later ones push it out."""
        if (kept := self.answer_kept(key, now=now())) is not None:
            return kept.value
        with self.turn(key, deadline=deadline, wait_seconds=wait_seconds):
            if (kept := self.answer_kept(key, now=now())) is not None:
                return kept.value
            value = work()
            self.keep(key, value, until=now() + lasts)
            return value

    def keep(self, key: Hashable, value: object, *, until: datetime) -> None:
        """Keep `value` as the answer for `key` until `until`, in place of any kept before."""
        with self._lock:
            # Stored again at the end, so the first entry is the one stored longest ago.
            self._kept.pop(key, None)
            self._kept[key] = _Kept(value=value, until=until)
            if len(self._kept) > KEPT_ANSWERS_MAX:
                del self._kept[next(iter(self._kept))]

    def last_kept[T](self, key: Hashable, default: T) -> T:
        """The last answer kept for `key` (`kept`), lapsed or not, `default` when none is held."""
        with self._lock:
            kept = self._kept.get(key)
        return default if kept is None else kept.value

    def answer_kept(self, key: Hashable, *, now: datetime) -> _Kept | None:
        """The answer kept for `key` that has not lapsed at `now`."""
        with self._lock:
            kept = self._kept.get(key)
        return kept if kept is not None and now < kept.until else None

    @contextmanager
    def turn(
        self,
        key: Hashable,
        *,
        deadline: float | None,
        wait_seconds: float,
        joins: bool = True,
    ) -> Generator[bool]:
        """Enter once no rebuild or render of `key` the caller could share is running,
        yielding whether the caller waited for one. The text below says rebuild, and applies to
        a render alike.

        A caller arriving while a rebuild runs waits for it to end, whether it advanced the
        head, raised, or was abandoned by its request. A rebuild can also end between the
        caller's head read and its arrival here, which leaves nothing to wait on. A caller whose
        count of ended turns (`ended`) moved since its head read therefore reads the head again
        and rebuilds only if it is still the one it read. After a rebuild that failed, each
        waiter runs independently. The first of them is the rebuild later arrivals wait on, so
        no caller waits on more than one.

        The wait lasts until `deadline`, the caller's absolute monotonic deadline, since it
        stands in for work the caller would otherwise do itself. `wait_seconds` bounds it only
        for a caller with no deadline. A rebuild still running at the bound raises retryable
        `MintBackpressure` (503). The wait records as the `rebuild_wait` phase.

        Whether the service still serves the request's bound release is asked every
        `STALE_CHECK_SECONDS` of the wait (`sliced_wait`), and a wait that ended on a false
        answer raises the same `MintBackpressure`, so a waiting caller drops a replaced release
        within one such slice while the rebuild it waits on still runs.

        With `joins` false a caller arriving while a rebuild of the subject runs raises
        `RebuildRunning` at once, and one that finds none running leads it.

        A background mint (`admission_headroom` above zero) waits for no rebuild: one arriving
        while a rebuild of the subject runs raises `MintBackgroundDeclined` at once, since that
        rebuild already warms the subject.

        A Studio caller (`ledger.caller_class`) lifts the rebuild it waits on for as long as it
        waits, so an outside caller leading it asks its ledger bytes as Studio
        (`bounded_materialise_slot`) and the Studio caller never waits on the outside class's
        cap. A Studio caller whose deadline has passed refuses without lifting it, and the lift
        lapses when the last Studio caller stops waiting. The leader binds its rebuild to its
        context for the body of its turn.
        """
        served = bound_release_served()
        flight = _Flight()
        running = self._claim(key, flight)
        waited = running is not None
        if running is not None and not joins:
            raise RebuildRunning()
        if running is not None and admission_headroom():
            raise MintBackgroundDeclined()
        if running is not None:
            ends = time.monotonic() + (
                float(wait_seconds) if deadline is None else max(0.0, deadline - time.monotonic())
            )
            lifting = (
                running.studio_waiting()
                if caller_class() is CallerClass.studio and ends > time.monotonic()
                else nullcontext()
            )
            with lifting, phase("rebuild_wait"):
                ended = sliced_wait(running.finished.wait, ends=ends, keep_waiting=served)
            if not ended:
                raise MintBackpressure()
            running = self._claim(key, flight)
        token = _leading.set(flight) if running is None else None
        try:
            yield waited
        finally:
            try:
                with self._lock:
                    if running is None:
                        del self._running[key]
                    self._ended += 1
                if running is None:
                    flight.finished.set()
            finally:
                if token is not None:
                    _leading.reset(token)


def _bare_dcid(stat_var: str) -> str:
    return stat_var.removeprefix(_STAT_VAR_PREFIX)


def bound_roles(request: MaterialisationRequest, *, index: CoverageIndex) -> BoundRoles:
    """Map the request's declared roles to the coverage keys `donor` and `recipient`.

    Omit unbound roles and `ContainedIn` filters. An `Among` binds its members.
    """
    names = index.role_names.get(_bare_dcid(request.stat_var))
    if names is None:
        return {}
    bound: dict[Role, frozenset[str]] = {}
    for role, declared_role in (("donor", names.donor), ("recipient", names.recipient)):
        refs = request.role_bindings.get(declared_role)
        if refs is None or isinstance(refs, ContainedIn):
            continue
        bound[role] = frozenset(refs.members if isinstance(refs, Among) else refs)
    return bound


def _window_years(request: MaterialisationRequest) -> tuple[int | None, int | None]:
    window = request.window
    if window.kind == "range":
        return window.start_year, window.end_year
    return None, None


def _members_read_twice(
    variables: Sequence[str], *, bound: BoundRoles, index: CoverageIndex
) -> frozenset[str]:
    """The `variables` a `latest` read under `bound` can read a second time, at the year
    the member elected (`dfo_data_tools.materialise.run.served_rows.with_elected_year`): those the index has
    an observation group of under `bound` and the source scope in context, unless every such observation group
    ends in one year at or before `CoverageIndex.build_year`.

    A member whose observation groups all end in one year elects that year over any of its facets and
    less any entity a conversion leaves out, since every observation group it keeps has the year and
    none has a later one. Its `LATEST` rows then have no row after the year, so it reads
    once. A member that elects no year reads once as well, and is still counted here when
    its observation groups end in different years, as which facets it dispatches is known only to the
    mint.
    """
    ends: dict[str, tuple[int, int]] = {}
    for (variable, _facet_id), span in index.facet_spans(variables=variables, bound=bound).items():
        earliest, newest = ends.get(variable, (span.first_series_end, span.last_year))
        ends[variable] = (min(earliest, span.first_series_end), max(newest, span.last_year))
    build_year = index.build_year
    return frozenset(
        variable
        for variable, (earliest, newest) in ends.items()
        if earliest != newest or (build_year is not None and newest > build_year)
    )


def _elects_a_year(members: Sequence[MaterialisationRequest], *, index: CoverageIndex) -> bool:
    """Whether a `latest` read of `members` as one group elects a year before it reads
    (`family_latest_year`), counted over every facet the index has for each member."""
    facets: dict[str, set[str]] = {}
    by_batch: dict[tuple[object, ...], list[MaterialisationRequest]] = {}
    for member in members:
        by_batch.setdefault(request_batch_key(member), []).append(member)
    for batch in by_batch.values():
        variables = sorted(_bare_dcid(member.stat_var) for member in batch)
        for variable, facet_id in index.facet_spans(
            variables=variables, bound=bound_roles(batch[0], index=index)
        ):
            facets.setdefault(variable, set()).add(facet_id)
    return (
        family_latest_year(
            [
                (member, sorted(facets.get(_bare_dcid(member.stat_var), ())), ())
                for member in members
            ],
            coverage=index,
        )
        is not None
    )


def sync_estimate(
    requests: Sequence[MaterialisationRequest],
    *,
    index: CoverageIndex,
    member_concurrency: int,
    composite: CompositeDeclaration | None = None,
) -> Estimate:
    """Estimate covered rows and SDMX requests, plus uncovered members, before network access.

    `uncovered_requests` counts uncovered materialisation requests separately from SDMX calls.
    More than 700 raises `OverCeilingError` (`member_cardinality`, 422)
    before covered costs are computed. `index` must come from the caller's
    coverage snapshot so its estimate and any coverage stamp share one artefact.

    Group by component, dispatch key and window years, then use the same lanes and
    `StatVar` chunks as materialisation. A composite's components materialise apart
    (`serve.build_version`). Price each component under its window and lanes, then sum the
    estimates. Only members with
    a coverage row under their bound roles in any year (`CoverageIndex.variables_with_rows`)
    are chunked and counted towards the lanes, in dcid order, since materialisation fetches no
    member without a dispatch facet (`generation.plan_collection_chunks`). Estimate each
    chunk with `lanes=1`, using the first member's roles and window. The `latest` window keeps
    `LATEST` in request-size estimates while coverage prices all years, and
    adds the second reads. A component of one member reads it again at the year it elects
    when it has an observation group ending after that year (`_members_read_twice`). A
    component of several members elects one year for them all before it reads
    (`dfo_data_tools.materialise.run.group_generation.GroupRowStreamer`), so each chunk is one
    read at that year. When the index elects none, each chunk is read at `LATEST` and again at
    the newest period found. A year SDMX has no row of adds two more reads of each chunk,
    which are not priced.

    `composite` is the declaration `requests` compose under, or `None`. Its composed frame
    adds a zero row for each member of a zero-filling component (`ComponentRecipe.zero_absent`)
    in each covered cell that member has no row in (`dfo_data_tools.materialise.run.composite`), so the rows
    count each such member once per cell any of `requests` can contain
    (`CoverageIndex.cell_count`), a bound no composed frame exceeds.
    """
    groups: dict[
        tuple[str | None, tuple[object, ...], int | None, int | None],
        list[MaterialisationRequest],
    ] = {}
    uncovered_requests = 0
    for request in requests:
        if index.role_names.get(_bare_dcid(request.stat_var)) is None:
            uncovered_requests += 1
        first_year, last_year = _window_years(request)
        key = (request.component, request_batch_key(request), first_year, last_year)
        groups.setdefault(key, []).append(request)
    if uncovered_requests > UNCOVERED_MEMBER_CAP:
        raise OverCeilingError(
            f"{uncovered_requests} member(s) carry no coverage row at all, exceeding "
            f"member_cap={UNCOVERED_MEMBER_CAP}. Coverage has no price to put on an "
            "uncovered member, so this ceiling counts how many of them one request "
            "names, independent of the covered part's own rows/requests estimate. "
            "Narrow the identity (another slot binding) to "
            "bring the uncovered member count under the cap.",
            ceiling_kind="member_cardinality",
            count=uncovered_requests,
            cap=UNCOVERED_MEMBER_CAP,
        )
    fetched: dict[tuple[str | None, tuple[object, ...], int | None, int | None], list[str]] = {}
    fetching_members: dict[str | None, int] = {}
    for key, members in groups.items():
        variables = sorted(_bare_dcid(member.stat_var) for member in members)
        with_rows = index.variables_with_rows(
            variables=variables, bound=bound_roles(members[0], index=index)
        )
        fetched[key] = [variable for variable in variables if variable in with_rows]
        fetching_members[key[0]] = fetching_members.get(key[0], 0) + len(fetched[key])
    members_of: dict[str | None, list[MaterialisationRequest]] = {}
    for request in requests:
        members_of.setdefault(request.component, []).append(request)
    electing = {
        component: _elects_a_year(members, index=index)
        for component, members in members_of.items()
        if len(members) > 1 and members[0].window.kind == "latest"
    }
    total_rows = 0
    total_requests = 0
    for key, members in groups.items():
        component, _batch_key, first_year, last_year = key
        bound = bound_roles(members[0], index=index)
        variables = fetched[key]
        lanes = dispatch_lanes(member_concurrency, fetching_members[component])
        time_period = time_period_for_window(members[0].window)
        # Every year is asked for by four digits, so any year prices the read of one.
        elected_period = time_period_for_window(members[0].window, year=index.horizon.max_year)
        latest = members[0].window.kind == "latest"
        grouped = latest and len(members_of[component]) > 1
        if grouped and electing.get(component):
            time_period = elected_period
        read_twice = (
            _members_read_twice(variables, bound=bound, index=index)
            if latest and not grouped
            else frozenset()
        )
        for position_group in stat_var_chunk_positions(variables, lanes=lanes):
            chunk_variables = [variables[position] for position in position_group]
            chunk_estimate = index.estimate(
                variables=chunk_variables,
                bound=bound,
                first_year=first_year,
                last_year=last_year,
                lanes=1,
                time_period=time_period,
            )
            total_rows += chunk_estimate.rows
            total_requests += chunk_estimate.requests
            if grouped and time_period != elected_period:
                total_requests += index.estimate(
                    variables=chunk_variables, bound=bound, lanes=1, time_period=elected_period
                ).requests
            total_requests += sum(
                index.estimate(
                    variables=[variable], bound=bound, lanes=1, time_period=elected_period
                ).requests
                for variable in chunk_variables
                if variable in read_twice
            )
    if composite is not None and requests:
        total_rows += _zero_row_bound(requests, composite=composite, index=index)
    return Estimate(rows=total_rows, requests=total_requests, uncovered_requests=uncovered_requests)


def _zero_row_bound(
    requests: Sequence[MaterialisationRequest],
    *,
    composite: CompositeDeclaration,
    index: CoverageIndex,
) -> int:
    """The most zero rows `composite`'s composed frame of `requests` can contain: each member of a
    zero-filling component times the cells any request's observation group has in the window
    (`sync_estimate`)."""
    zero_filling = {recipe.role for recipe in composite.components if recipe.zero_absent}
    members = sum(1 for request in requests if request.component in zero_filling)
    if not members:
        return 0
    first_year, last_year = _window_years(requests[0])
    cells = index.cell_count(
        variables=list(dict.fromkeys(_bare_dcid(request.stat_var) for request in requests)),
        bound=bound_roles(requests[0], index=index),
        first_year=first_year,
        last_year=last_year,
    )
    return members * cells


def within_sync_budget(
    estimate: Estimate, *, sync_budget_rows: int, sync_budget_requests: int
) -> bool:
    """Return whether covered rows and requests both fit their limits.

    Only covered costs enter this test. `sync_estimate` caps uncovered
    members separately. Callers submit over-budget work asynchronously and
    run in-budget work inline.
    """
    return estimate.rows <= sync_budget_rows and estimate.requests <= sync_budget_requests


def xlsx_splits_totals(
    options: MintOptions,
    *,
    identity: Mapping[str, object],
    role_columns: Sequence[str],
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> bool:
    """Whether an `xlsx` render of `identity` can keep total rows on a second sheet.

    The renderer splits totals (`render._TotalRows.for_render`) for a `csv` or `xlsx` render
    without a pivot, on the roles of `movable_totals_roles`, and this reads that rule with the
    same arguments: the frame's `role_columns`, the code index's `parties` and the provenances
    the read selects, `datasets`. Before fetch a caller passes the identity's role keys
    (`identity_role_keys`), which name the same axes as the frame's role columns, and the
    elected provenances (`elected_provenances`), empty when the read can select any, which
    reads a total on an open axis in any dataset.
    """
    return (
        options.format == "xlsx"
        and options.pivot is None
        and bool(movable_totals_roles(identity, role_columns, parties=parties, datasets=datasets))
    )


def identity_role_keys(identity: Mapping[str, object]) -> tuple[str, ...]:
    """The role keys `identity` binds (`entities`) or leaves open (`open_roles`), in the
    caller's spelling, as `xlsx_splits_totals` takes them before a frame names its columns."""
    entities = identity.get("entities")
    open_roles = identity.get("open_roles")
    keys = [str(role) for role in entities] if isinstance(entities, Mapping) else []
    if isinstance(open_roles, Sequence) and not isinstance(open_roles, str):
        keys.extend(str(role) for role in open_roles)
    return tuple(dict.fromkeys(keys))


def elected_provenances(requests: Sequence[MaterialisationRequest]) -> tuple[str, ...]:
    """The provenances a read of `requests` can select before fetch: each request's elected
    dataset (`MaterialisationRequest.dataset`), whose provenance alone its facet selection
    reads. Empty when a request elects none, since its read can then select any provenance."""
    if not requests or any(request.dataset is None for request in requests):
        return ()
    return tuple(
        dict.fromkeys(request.dataset.provenance for request in requests if request.dataset)
    )


def _excel_data_row_limit(*, splits_totals: bool) -> int:
    """The data rows an `xlsx` file has beside its headers: one sheet's, or two when
    totals can take a second sheet. How the rows divide between the sheets is known only to
    the writer, so this is the maximum for any division."""
    return (2 if splits_totals else 1) * (EXCEL_MAX_ROWS - 1)


def _two_sheet_detail(rows: int, *, estimated: bool) -> str:
    return (
        f"{'estimated ' if estimated else ''}{rows} data row(s) exceeds the "
        f"{_excel_data_row_limit(splits_totals=True)} that Excel's {EXCEL_MAX_ROWS}-row limit "
        "allows on the data sheet and the totals sheet together; request csv or parquet instead"
    )


def refuse_excel_over_estimate(
    estimate: Estimate, *, format: str, splits_totals: bool = False
) -> None:
    """For `xlsx`, raise `ExcelLimitError` (`excel_limit`, 422) before fetch when the
    estimated rows plus a header exceed `EXCEL_MAX_ROWS`, or, with `splits_totals`
    (`xlsx_splits_totals`), when they exceed the capacity of two sheets.

    The estimate counts total rows with the rest, so a split render can fit where one sheet
    would not. The writer judges each sheet exactly after fetch, along with columns and cell
    lengths.
    """
    if format != "xlsx" or estimate.rows <= _excel_data_row_limit(splits_totals=splits_totals):
        return
    if splits_totals:
        raise ExcelLimitError(detail=_two_sheet_detail(estimate.rows, estimated=True))
    raise ExcelLimitError(
        detail=(
            f"estimated {estimate.rows + 1} row(s) (including the header) exceeds Excel's "
            f"{EXCEL_MAX_ROWS}-row limit; request csv or parquet instead"
        )
    )


def refuse_excel_over_stored_rows(rows: int, *, splits_totals: bool) -> None:
    """Raise `ExcelLimitError` when `rows`, a stored version's data rows total rows
    included, cannot fit an `xlsx` file: the writer's check for one sheet, or the
    two-sheet bound with `splits_totals` (`xlsx_splits_totals`)."""
    if not splits_totals:
        check_excel_rows(min(rows + 1, EXCEL_MAX_ROWS + 1))
    elif rows > _excel_data_row_limit(splits_totals=True):
        raise ExcelLimitError(detail=_two_sheet_detail(rows, estimated=False))


def refuse_inline_over_ceiling(estimate: Estimate, *, ceiling: int) -> None:
    """Raise `OverCeilingError` (`rows`, 422) before fetch when the estimate exceeds `ceiling`,
    the row ceiling the inline materialisation runs under.

    A door that runs inline and cannot submit an operation calls this, so a request the
    mid-fetch guard would stop refuses without an SDMX call.
    """
    if estimate.rows <= ceiling:
        return
    raise OverCeilingError(
        f"estimated {estimate.rows} row(s) exceeds the inline materialisation ceiling "
        f"cap={ceiling}. Narrow the identity (another slot binding, a shorter window) to "
        "bring the estimate under the cap.",
        ceiling_kind="rows",
        count=estimate.rows,
        cap=ceiling,
    )


def refuse_async_over_ceiling(
    estimate: Estimate, *, async_max_rows: int, async_max_requests: int
) -> None:
    """Raise `OverCeilingError` (422) when async row or request limits are exceeded.

    Rows are checked first, so a request over both reports `operation_rows`.
    """
    if estimate.rows > async_max_rows:
        raise OverCeilingError(
            f"estimated {estimate.rows} row(s) exceeds the async admission ceiling "
            f"cap={async_max_rows}. Narrow the identity (another slot "
            "binding, a shorter window) to bring the estimate under the cap.",
            ceiling_kind="operation_rows",
            count=estimate.rows,
            cap=async_max_rows,
        )
    if estimate.requests > async_max_requests:
        raise OverCeilingError(
            f"estimated {estimate.requests} SDMX request(s) exceeds the async admission "
            f"ceiling cap={async_max_requests}. Narrow the identity (another "
            "slot binding, a shorter window) to bring the estimate under the cap.",
            ceiling_kind="operation_requests",
            count=estimate.requests,
            cap=async_max_requests,
        )


__all__ = [
    "STALE_CHECK_SECONDS",
    "UNCOVERED_MEMBER_CAP",
    "RebuildFlights",
    "SlotWhileKeying",
    "bound_release_served",
    "bounded_materialise_slot",
    "keying_holds_no_bytes",
    "limiting_materialise_waits",
    "refuse_async_over_ceiling",
    "refuse_excel_over_estimate",
    "refuse_inline_over_ceiling",
    "refusing_materialise_waits",
    "sync_estimate",
    "within_sync_budget",
]
