"""Process-level cache of resolved StatVar member groups.

One `MemberEnumerator` serves every surface in a process (`shared_enumerator`), so the
Datasets doors and Search's member walk read one group for one query, and a mint warms
the resubmit that follows it. The instance holds no graph: each call passes its reader
and the key of the generation stamp its reads belong to (`GenerationStamp.key`, which
folds in the catalogue build). Entries key on that stamp key and the query, and expire
by `graph_generation.ttu_from_stamp_key`, so a new graph generation or catalogue build
walks afresh, and an unknown generation keeps its entries for the shorter unknown
lifetime.

A call reads the request's graph release (`graph_release.context.current_release`), and
raises when none is bound. A family the release holds
(`graph_release.origin.ReleaseOrigin.holds_family`) walks the release's graph reader in place
of the caller's, and every entry's key also holds the release id, so a swap walks afresh.
An enumerator following the process's release service (`MemberEnumerator.follow_swaps`, which
`graph_release.service` sets up for `shared_enumerator` and ends when the service's last
lease is given back) drops the entries of every other release once a swap serves a new one,
and stores none for a replaced release after it.

Each entry weighs one plus its family size, the dcids of every confirmed candidate
before antichain reduction, since a deep root's family runs to about 14,000 dcids.
Concurrent misses on one key run one enumeration. The others wait, each bounded by its
own deadline narrowed by the bound request deadline (`bounded_deadline`), then take the
group that walk returned, stored or not, or the refusal it stored, or, when it raised
anything else, walk themselves. Settled `MemberGroup` values are stored for later calls,
and so are the refusals that rest on arcs a read showed present (`_Refusal`), which later
calls raise afresh. Any other refusal, a read failure, a deadline crossing or a group with
undismissed candidates stays uncached.

Below the group cache sits a cache of walk pages (`_Page`): a walk's reverse read and its
batch read of that page's arcs, nearly all of a deep family's walk (one 4,000-subject read
and 80 arc chunks for `Count_Person`). Neither read depends on the query's recall seeds,
readings or role keys, so a page keys on the stamp key, release id, five-tuple, the
`value` slot filters, the properties read and the candidate cap (`_page_key`), and serves
every query of the family whatever it recalled. A miss on the group cache runs the
unchanged walk over a reader that serves a stored page in place of those two reads
(`_PageReads`), so seeds, probe budgets, elections and refusals act as they do on a live
read of the same page. A page is stored only after the walk that read it ended in an
outcome the group cache stores (`_settles`), and dropped when a later walk over it ends in
one it would not, so an arc a read dropped stays rereadable. Concurrent misses on one page
run one read (`_PageFlight`). The others wait, under the same bound as for a group, only until
that read records its page, then walk over it while the reading walk runs on; when that walk
ends without recording one, a waiter takes the next read in its place.
A family the release holds reads the release's in-memory reader, which needs no page.

Each walk logs one INFO line, `statvar_members.walk`, whose `cache` field names how the
call was served: `hit` (a stored group), `refusal-hit` (a stored refusal, with its StatVar
and property), `miss` (a live walk) or `page-hit` (a walk over a stored page).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import cachetools

from dfo_platform.request_deadline import bounded_deadline
from statvar_members.enumerate import (
    CANDIDATE_CAP,
    DEFAULT_MEMBER_CAP,
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberReadDeadline,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
    SlotBinding,
    _binding_allows,
    _candidate_properties,
    _enumerate_resolved,
    _node_subjects,
    _safe_slot_filters,
)
from statvar_members.types import (
    EMPTY_READINGS,
    UNRESOLVED_NODE,
    AbsentReading,
    CompleteArcReads,
    FiveTuple,
    MemberArcReader,
    SubjectPage,
)

if TYPE_CHECKING:
    from graph_release.service import Release, ReleaseService

logger = logging.getLogger(__name__)

MEMBER_GROUP_CACHE_MAX_WEIGHT = 200_000
"""Total weight the cache holds, one per entry plus one per family dcid. A family dcid
costs about 100 bytes (a 40-character string and its tuple slot), so a full cache holds
about 20 MB of families, 2% of the 1 GiB the service shares with Search's other caches.
That is fourteen deep-root families of 13,800 dcids, or thousands of the median walk's."""

MEMBER_PAGE_CACHE_MAX_WEIGHT = 500_000
"""Total weight the page cache holds, one per page plus one per property read of each
subject, since each subject's arc dict holds every property read. A property read costs about
51 bytes: the `Count_Person` page, 4,000 subjects of 51 properties, holds 10.4 MB. A full
cache holds about 25 MB, two such pages or hundreds of the median family's."""

type _CacheKey = tuple[
    str,
    str,
    FiveTuple,
    frozenset[tuple[str, SlotBinding]],
    frozenset[tuple[str, AbsentReading]],
    int | None,
    tuple[str, ...],
    frozenset[str],
    frozenset[str],
]

type _PageKey = tuple[str, str, FiveTuple, frozenset[tuple[str, str]], tuple[str, ...], int]

type _Arcs = dict[str, dict[str, tuple[str, ...]] | None]

type _SubjectsRequest = tuple[str, str, frozenset[tuple[str, str]], int]


@dataclass(frozen=True)
class _Refusal:
    """A walk's refusal that rests on arcs a read showed present, which no later read under
    the same generation can withdraw: a constraint arc holding two values the slot's binding
    each admits (`MultiValuedConstraint`) or an `observationProperties` arc naming
    `observationAbout` (`DegenerateObservationProperties`). A read can drop an arc but never
    add one, so a later walk of the same candidates refuses again or, after a dropped arc,
    settles on a read that hides the fault. `rebuild` raises it afresh, since an exception
    shared across calls would pin each raiser's frames in its traceback. `stat_var` and
    `property` name it in the walk's log line."""

    stat_var: str
    property: str
    rebuild: Callable[[], Exception]


def _settled_refusal(exc: Exception, *, slots: Mapping[str, SlotBinding]) -> _Refusal | None:
    """The `_Refusal` `exc` is, or `None` when a later read could settle the walk otherwise.

    A `MultiValuedConstraint` is settled only when the slot's binding admits every value:
    `_confirm_member` tests the binding against the first value before it counts them, so
    under a binding admitting one value the outcome turns on the read's value order. A value
    the graph could not resolve is no settled fact either."""
    match exc:
        case MultiValuedConstraint(stat_var=stat_var, property=prop, values=values):
            binding = slots.get(prop, ("unbound",))
            if UNRESOLVED_NODE in values or not all(_binding_allows(binding, v) for v in values):
                return None
            return _Refusal(
                stat_var,
                prop,
                lambda: MultiValuedConstraint(stat_var=stat_var, property=prop, values=values),
            )
        case DegenerateObservationProperties(
            stat_var=stat_var, observation_properties=observation_properties
        ):
            return _Refusal(
                stat_var,
                "observationProperties",
                lambda: DegenerateObservationProperties(
                    stat_var=stat_var, observation_properties=observation_properties
                ),
            )
    return None


def _settles(
    outcome: MemberGroup | BaseException, *, slots: Mapping[str, SlotBinding]
) -> bool | None:
    """Whether a walk's outcome lets its page stand: `True` for one the group cache stores (a
    group with no undismissed candidate, or a settled refusal), `False` for one resting on a
    read a later walk could read otherwise, and `None` for a read failure or deadline
    crossing, which says nothing about the page."""
    match outcome:
        case MemberGroup(undismissed_candidates=undismissed):
            return not undismissed
        case MultiValuedConstraint() | DegenerateObservationProperties():
            return _settled_refusal(outcome, slots=slots) is not None
        case MemberEnumerationTooLarge() | MemberRoleDisagreement() | NotAStatisticalVariable():
            return False
    return None


@dataclass(frozen=True)
class _Page:
    """A walk's page read: its first reverse read (`subjects`, asked as `subjects_request`) and
    its batch read of those subjects' `properties` with no probe budget (`arcs`)."""

    subjects_request: _SubjectsRequest
    subjects: SubjectPage
    properties: tuple[str, ...]
    arcs: Mapping[str, dict[str, tuple[str, ...]] | None]


class _PageReads:
    """Read through `graph`, recording the walk's page read, or serving `page` in its place.

    A walk's first reverse read is its page (`_enumerate_resolved` reads it before anything
    else), and the page read is the first batch read of exactly those subjects with no probe
    budget (`_confirm_group` reads them so on the first page, `_read_whole_set` before either
    confirmation). Served, each returns what `page` recorded when asked exactly as it was;
    any other read goes to `graph`. Recording, `on_record` takes the page once both reads
    returned. `arcs_complete` answers as `graph` does, and `False` when `graph` is not
    `CompleteArcReads`, as the walk reads such a graph."""

    def __init__(
        self,
        graph: MemberArcReader,
        page: _Page | None = None,
        *,
        on_record: Callable[[_Page], None] | None = None,
    ) -> None:
        self._graph = graph
        self._page = page
        self._on_record = on_record
        self._subjects: tuple[_SubjectsRequest, SubjectPage] | None = None
        self._subjects_read = False
        self._arcs_read = False

    def arcs_complete(self, dcid: str) -> bool:
        return isinstance(self._graph, CompleteArcReads) and self._graph.arcs_complete(dcid)

    def node_subjects(
        self,
        dcid: str,
        *,
        property: str,
        filters: Mapping[str, str] | None = None,
        max_results: int,
        deadline: float | None = None,
    ) -> SubjectPage:
        first, self._subjects_read = not self._subjects_read, True
        request = (dcid, property, frozenset((filters or {}).items()), max_results)
        if first and self._page is not None and self._page.subjects_request == request:
            self._subjects = (request, self._page.subjects)
            return self._page.subjects
        subjects = _node_subjects(
            self._graph,
            dcid,
            property=property,
            filters=filters,
            max_results=max_results,
            deadline=deadline,
        )
        if first:
            self._subjects = (request, subjects)
        return subjects

    def node_arcs_many(
        self,
        dcids: Sequence[str],
        *,
        properties: Sequence[str],
        individual_probe_budget: int | None = None,
        deadline: float | None = None,
    ) -> _Arcs:
        read = partial(
            self._graph.node_arcs_many,
            dcids,
            properties=properties,
            individual_probe_budget=individual_probe_budget,
            deadline=deadline,
        )
        if (
            self._subjects is None
            or self._arcs_read
            or individual_probe_budget is not None
            or tuple(dcids) != tuple(self._subjects[1].dcids)
        ):
            return read()
        self._arcs_read = True
        request, subjects = self._subjects
        page = self._page
        if page is not None and page.subjects is subjects and page.properties == tuple(properties):
            return dict(page.arcs)
        arcs = read()
        if self._on_record is not None:
            self._on_record(_Page(request, subjects, tuple(properties), dict(arcs)))
        return arcs


def _page_key(
    stamp_key: str,
    release: str,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
) -> _PageKey:
    """The page key of a walk: what its reverse read and page batch read depend on."""
    return (
        stamp_key,
        release,
        five_tuple,
        frozenset(_safe_slot_filters(slots).items()),
        _candidate_properties(slots),
        CANDIDATE_CAP,
    )


def _weight(group: MemberGroup | _Refusal) -> int:
    if isinstance(group, _Refusal):
        return 1
    return 1 + len(group.family)


def _page_weight(page: _Page) -> int:
    return 1 + len(page.subjects.dcids) * len(page.properties)


def _ttu[K](key: K, value: object, now: float) -> float:
    # Importing `graph_generation` loads httpx, which only the `sdmx` and `generation` extras
    # install. A walk reads a live graph client, which needs httpx too, so the import waits
    # for the first stored group and `statvar_members` imports without extras.
    from graph_generation.stamp import ttu_from_stamp_key

    return ttu_from_stamp_key(key, value, now)


@dataclass
class _Flight:
    """One group key's walk lock, the calls holding or waiting for it, and what the last walk
    under it left the calls still waiting: the group it returned, stored or not, or the refusal
    it stored."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0
    group: MemberGroup | None = None
    refusal: _Refusal | None = None


@dataclass
class _PageFlight:
    """One page key's read in flight. `released` is set once the reading walk records its
    page (`page`) or ends without one. `dropped` marks a recorded page that a waiter's walk
    over it ended in an outcome that drops a stored page (`_settles` is `False`), so the
    reading walk stores it not, as when the waiter's walk ran after the store."""

    released: threading.Event = field(default_factory=threading.Event)
    page: _Page | None = None
    dropped: bool = False

    def record(self, page: _Page) -> None:
        self.page = page
        self.released.set()


class MemberEnumerator:
    """Resolves member groups through a weighted, generation-keyed, single-flight cache.

    `member_cap` is the one reduced-member cap every caller walks under."""

    def __init__(
        self,
        *,
        member_cap: int = DEFAULT_MEMBER_CAP,
        max_weight: int = MEMBER_GROUP_CACHE_MAX_WEIGHT,
        max_page_weight: int = MEMBER_PAGE_CACHE_MAX_WEIGHT,
        timer: Callable[[], float] = time.monotonic,
    ) -> None:
        self.member_cap = member_cap
        self._lock = threading.Lock()
        self._groups: cachetools.TLRUCache[_CacheKey, MemberGroup | _Refusal] = (
            cachetools.TLRUCache(maxsize=max_weight, ttu=_ttu, timer=timer, getsizeof=_weight)
        )
        self._pages: cachetools.TLRUCache[_PageKey, _Page] = cachetools.TLRUCache(
            maxsize=max_page_weight, ttu=_ttu, timer=timer, getsizeof=_page_weight
        )
        self._flights: dict[_CacheKey, _Flight] = {}
        self._page_flights: dict[_PageKey, _PageFlight] = {}
        # The release the followed service serves, `None` while following none.
        self._served_release: str | None = None
        # The followed service and the function that unregisters its swap callback.
        self._following: tuple[ReleaseService, Callable[[], None]] | None = None

    def follow_swaps(self, service: ReleaseService) -> None:
        """Drop every group and page keyed on a release `service` no longer serves once it
        swaps, and store none for such a release after, in place of any service followed
        before. `unfollow` and `close` stop following, and drop the enumerator's reference to
        it."""
        self.close()
        with self._lock:
            self._served_release = service.snapshot().release_id
        self._following = (service, service.on_swap(self._swapped))

    def unfollow(self, service: ReleaseService) -> None:
        """Stop following `service` if `follow_swaps` named it last."""
        if self._following is not None and self._following[0] is service:
            self.close()

    def close(self) -> None:
        """Stop following the service `follow_swaps` named."""
        if self._following is not None:
            _, unregister = self._following
            self._following = None
            unregister()
        with self._lock:
            self._served_release = None

    def _swapped(self, release: Release) -> None:
        with self._lock:
            self._served_release = release.release_id
            for key in [key for key in self._groups if not self._storable(key)]:
                del self._groups[key]
            for page_key in [key for key in self._pages if not self._storable(key)]:
                del self._pages[page_key]

    def _storable(self, key: _CacheKey | _PageKey) -> bool:
        """Whether `key` names the release the followed service serves, or no service is
        followed. Called under `_lock`."""
        return self._served_release in (None, key[1])

    def enumerate(
        self,
        *,
        graph: MemberArcReader,
        stamp_key: str,
        five_tuple: FiveTuple,
        slots: Mapping[str, SlotBinding],
        readings: Mapping[str, AbsentReading] = EMPTY_READINGS,
        extra_candidates: Sequence[str] = (),
        role_keys: Collection[str] = (),
        open_role_keys: Collection[str] = (),
        subject_ceiling: int | None = None,
        deadline: float | None = None,
        full_read_deadline: float | None = None,
        spec_id: str | None = None,
    ) -> MemberGroup:
        """Return the group `statvar_members.enumerate_members` resolves for the query,
        reading `graph` on a miss.

        `stamp_key` is the `GenerationStamp.key` of `graph`'s reads. The cache key holds it, the
        bound release's id (`_served_walk`), the five-tuple, slots, readings,
        `subject_ceiling`, extra candidates, and bound and open role keys. `deadline`
        bounds the walk's first page and `full_read_deadline`, which defaults to `deadline` and
        stays out of the key, its full read. The later of the two, narrowed by the bound
        request deadline (`bounded_deadline`), bounds any wait for another call's walk of the
        same key or page. A read or wait past its bound raises `MemberReadDeadline`.
        `spec_id` names the walk in its log line. A settled refusal (`_Refusal`) is stored
        and raised afresh to later calls; other enumeration errors propagate uncached. A group
        with undismissed candidates is returned uncached, so a call after its walk's flight ends
        reads them again; calls waiting on that flight take the group it returned. A group whose
        inconsistent candidates a confirmed root dismisses is settled and stored: its members
        cannot change, and a fresh walk leaves the same candidates past the same re-probe
        budget. A miss walks over the family's stored page when there is one (`_Page`)."""
        graph, release, held = _served_walk(graph, five_tuple=five_tuple)
        key: _CacheKey = (
            stamp_key,
            release,
            five_tuple,
            frozenset(slots.items()),
            frozenset(readings.items()),
            subject_ceiling,
            tuple(extra_candidates),
            frozenset(role_keys),
            frozenset(open_role_keys),
        )
        label = _five_tuple_label(five_tuple)
        cached = self._cached(key)
        if cached is not None:
            return _take(cached, spec_id=spec_id, label=label)
        window = subject_ceiling if subject_ceiling is not None else CANDIDATE_CAP
        wait_until = _later(deadline, full_read_deadline)
        run = partial(
            _enumerate_resolved,
            five_tuple,
            slots=slots,
            readings=readings,
            member_cap=self.member_cap,
            extra_candidates=extra_candidates,
            role_keys=role_keys,
            open_role_keys=open_role_keys,
            subject_ceiling=subject_ceiling,
            deadline=deadline,
            full_read_deadline=full_read_deadline,
        )
        walk = _Walk(run=run, slots=slots, five_tuple=five_tuple, spec_id=spec_id, label=label)
        with self._flight(
            self._flights, key, five_tuple=five_tuple, window=window, deadline=wait_until
        ) as flight:
            cached = self._cached(key) or flight.group or flight.refusal
            if cached is not None:
                return _take(cached, spec_id=spec_id, label=label)
            try:
                if held:
                    group = walk.over(graph, cache="miss")
                else:
                    group = self._walk_page(
                        _page_key(stamp_key, release, five_tuple, slots),
                        graph,
                        walk,
                        window=window,
                        deadline=wait_until,
                    )
            except (MultiValuedConstraint, DegenerateObservationProperties) as exc:
                refusal = _settled_refusal(exc, slots=slots)
                if refusal is not None:
                    flight.refusal = refusal
                    self._store(key, refusal)
                raise
            flight.group = group
            # A group with stubs is stored like any settled group: each stub rests on a read
            # the graph client trusts (`MemberGroup.stub_candidates`), so a later walk under
            # the same generation reads the same.
            if not group.undismissed_candidates:
                self._store(key, group)
            return group

    def clear(self) -> None:
        """Drop every stored group, refusal and page. A walk in flight still stores its own."""
        with self._lock:
            self._groups.clear()
            self._pages.clear()

    def _cached(self, key: _CacheKey) -> MemberGroup | _Refusal | None:
        with self._lock:
            return self._groups.get(key)

    def _store(self, key: _CacheKey, entry: MemberGroup | _Refusal) -> None:
        with self._lock:
            if _weight(entry) <= self._groups.maxsize and self._storable(key):
                self._groups[key] = entry

    def _walk_page(
        self,
        page_key: _PageKey,
        graph: MemberArcReader,
        walk: _Walk,
        *,
        window: int,
        deadline: float | None,
    ) -> MemberGroup:
        """Walk over `page_key`'s stored page, or read it under the page's flight (`_PageFlight`),
        storing it when the walk's outcome settles it (`_settles`). A call finding the flight
        waits until `deadline`, narrowed by the bound request deadline (`bounded_deadline`), for
        its page, and walks over that page, stored or not, while the reading walk runs on. When
        that walk ends without recording a page, the call tries again: it walks over a page
        stored since, joins another call's read, or reads the page itself."""
        deadline = bounded_deadline(deadline)
        while True:
            match self._page_or_flight(page_key):
                case _Page() as page:
                    return self._replay(page_key, page, graph, walk)
                case (flight, True):
                    return self._read_page(page_key, flight, graph, walk)
                case (flight, False):
                    timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                    if not flight.released.wait(timeout):
                        raise MemberReadDeadline(
                            five_tuple=walk.five_tuple,
                            candidates_considered=0,
                            candidate_cap=window,
                        )
                    if flight.page is not None:
                        return self._replay(page_key, flight.page, graph, walk)

    def _page_or_flight(self, page_key: _PageKey) -> _Page | tuple[_PageFlight, bool]:
        """`page_key`'s stored page, else its flight and whether this call opened it."""
        with self._lock:
            page = self._pages.get(page_key)
            if page is not None:
                return page
            flight = self._page_flights.get(page_key)
            if flight is not None:
                return flight, False
            flight = self._page_flights[page_key] = _PageFlight()
            return flight, True

    def _read_page(
        self, page_key: _PageKey, flight: _PageFlight, graph: MemberArcReader, walk: _Walk
    ) -> MemberGroup:
        """Walk `graph`, recording the page read into `flight`, which releases its waiters, and
        storing it when the walk's outcome settles it. Ends the flight, releasing any waiter
        still waiting."""
        try:
            try:
                group = walk.over(_PageReads(graph, on_record=flight.record), cache="miss")
            except Exception as exc:
                if _settles(exc, slots=walk.slots):
                    self._store_page(page_key, flight)
                raise
            if _settles(group, slots=walk.slots):
                self._store_page(page_key, flight)
            return group
        finally:
            with self._lock:
                del self._page_flights[page_key]
            flight.released.set()

    def _replay(
        self, page_key: _PageKey, page: _Page, graph: MemberArcReader, walk: _Walk
    ) -> MemberGroup:
        """Walk over `page`, dropping it from the page cache when the walk ends in an outcome
        that rests on a read a later walk could read otherwise."""
        try:
            group = walk.over(_PageReads(graph, page), cache="page-hit")
        except Exception as exc:
            if _settles(exc, slots=walk.slots) is False:
                self._drop_page(page_key, page)
            raise
        if _settles(group, slots=walk.slots) is False:
            self._drop_page(page_key, page)
        return group

    def _store_page(self, page_key: _PageKey, flight: _PageFlight) -> None:
        page = flight.page
        if page is None:
            return
        with self._lock:
            if (
                not flight.dropped
                and _page_weight(page) <= self._pages.maxsize
                and self._storable(page_key)
            ):
                self._pages[page_key] = page

    def _drop_page(self, page_key: _PageKey, page: _Page) -> None:
        """Drop `page` if stored, or keep its reading walk from storing it."""
        with self._lock:
            if self._pages.get(page_key) is page:
                del self._pages[page_key]
            flight = self._page_flights.get(page_key)
            if flight is not None and flight.page is page:
                flight.dropped = True

    @contextmanager
    def _flight[K](
        self,
        flights: dict[K, _Flight],
        key: K,
        *,
        five_tuple: FiveTuple,
        window: int,
        deadline: float | None,
    ) -> Iterator[_Flight]:
        """Hold `key`'s walk lock, waiting at most until `deadline`, narrowed by the bound
        request deadline (`bounded_deadline`), for another call's walk, and yield its flight.
        The narrowing holds a caller to a nearer bound, such as a fail-open budget, whatever
        deadline it passes."""
        deadline = bounded_deadline(deadline)
        with self._lock:
            flight = flights.setdefault(key, _Flight())
            flight.users += 1
        try:
            timeout = -1.0 if deadline is None else max(0.0, deadline - time.monotonic())
            if not flight.lock.acquire(timeout=timeout):
                raise MemberReadDeadline(
                    five_tuple=five_tuple, candidates_considered=0, candidate_cap=window
                )
            try:
                yield flight
            finally:
                flight.lock.release()
        finally:
            with self._lock:
                flight.users -= 1
                if flight.users == 0:
                    del flights[key]


@dataclass(frozen=True)
class _Walk:
    """One call's walk, `run` taking the reader it reads, and what its log line names."""

    run: Callable[..., MemberGroup]
    slots: Mapping[str, SlotBinding]
    five_tuple: FiveTuple
    spec_id: str | None
    label: str

    def over(self, graph: MemberArcReader, *, cache: str) -> MemberGroup:
        """Walk `graph`, logging the outcome with `cache`, how the call was served."""
        started = time.monotonic()
        try:
            group = self.run(graph=graph)
        except Exception as exc:
            refusal = _settled_refusal(exc, slots=self.slots)
            logger.info(
                "statvar_members.walk spec_id=%s five_tuple=%s cache=%s outcome=%s "
                "stat_var=%s property=%s elapsed_s=%.2f",
                self.spec_id,
                self.label,
                cache,
                type(exc).__name__,
                refusal.stat_var if refusal else getattr(exc, "stat_var", "-"),
                refusal.property if refusal else getattr(exc, "property", "-"),
                time.monotonic() - started,
            )
            raise
        logger.info(
            "statvar_members.walk spec_id=%s five_tuple=%s cache=%s truncated=%s "
            "proven_complete=%s candidates_considered=%d full_read=%s inconsistent=%d "
            "undismissed=%d stubs=%s outcome=%s elapsed_s=%.2f",
            self.spec_id,
            self.label,
            cache,
            group.truncated,
            group.proven_complete,
            group.candidates_considered,
            group.full_read,
            len(group.inconsistent_candidates),
            len(group.undismissed_candidates),
            ",".join(group.stub_candidates) or "-",
            _outcome(group),
            time.monotonic() - started,
        )
        return group


def _take(entry: MemberGroup | _Refusal, *, spec_id: str | None, label: str) -> MemberGroup:
    """Return a stored group, or raise a stored refusal afresh, logging the hit."""
    if isinstance(entry, _Refusal):
        refusal = entry.rebuild()
        logger.info(
            "statvar_members.walk spec_id=%s five_tuple=%s cache=refusal-hit outcome=%s "
            "stat_var=%s property=%s",
            spec_id,
            label,
            type(refusal).__name__,
            entry.stat_var,
            entry.property,
        )
        raise refusal
    logger.info(
        "statvar_members.walk spec_id=%s five_tuple=%s cache=hit outcome=%s",
        spec_id,
        label,
        _outcome(entry),
    )
    return entry


def _served_walk(
    graph: MemberArcReader, *, five_tuple: FiveTuple
) -> tuple[MemberArcReader, str, bool]:
    """The reader `five_tuple`'s walk reads, the release its group keys on, and whether the
    release holds the family: the bound release's id, and the release's graph reader for a
    family the release holds, else `graph`. Raises `graph_release.context.ReleaseNotBound`
    when no release is bound."""
    # Imported here, as `_ttu` imports `graph_generation`, so `statvar_members` imports
    # without the release and catalogue packages.
    from graph_release.context import current_release
    from origin_catalogue.context import current_catalogue

    release = current_release()
    if release.origin.holds_family(five_tuple, catalogue=current_catalogue()):
        return release.origin.reader, release.release_id, True
    return graph, release.release_id, False


def _later(deadline: float | None, full_read_deadline: float | None) -> float | None:
    """The bound a walk with these deadlines can run to, `None` when either is unbounded."""
    if deadline is None:
        return None
    return deadline if full_read_deadline is None else max(deadline, full_read_deadline)


def _five_tuple_label(five_tuple: FiveTuple) -> str:
    """The five arcs joined by `/`, `-` for an absent arc and `?` for an unresolved
    denominator."""
    denominator = (
        "?" if five_tuple.denominator_unresolved else five_tuple.measurement_denominator or "-"
    )
    return "/".join(
        (
            five_tuple.population_type or "-",
            five_tuple.measured_property or "-",
            five_tuple.stat_type or "-",
            five_tuple.measurement_qualifier or "-",
            denominator,
        )
    )


def _outcome(group: MemberGroup) -> str:
    """How a caller reads `group`: `candidate_window` for a truncated page without proof,
    `undismissed` for candidates no read settled, `empty` for no member, else `settled`."""
    if group.truncated and not group.proven_complete:
        return "candidate_window"
    if group.undismissed_candidates:
        return "undismissed"
    if not group.members:
        return "empty"
    return "settled"


_SHARED = MemberEnumerator()


def shared_enumerator() -> MemberEnumerator:
    """The process's one enumerator, which every surface's member walk reads through."""
    return _SHARED
