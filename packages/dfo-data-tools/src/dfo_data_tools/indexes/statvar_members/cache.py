"""Process-level cache of resolved `StatVar` member groups, shared by every surface
(`shared_enumerator`).

Keys include the read identity (graph source, stamp, catalogue build, walk-table state) and the
release's content key, so any change of what a read would answer walks afresh. Only settled outcomes
are stored: a read can drop an arc but never add one, so a failure, deadline or rereadable candidate
stays uncached. A second cache keeps walk pages, the bulk of a deep walk, which do not depend on the
query's seeds, readings or role keys.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Literal

import cachetools

from dfo_data_tools.indexes.statvar_members.enumerate import enumerate_resolved
from dfo_data_tools.indexes.statvar_members.logged import logged_five_tuple
from dfo_data_tools.indexes.statvar_members.member_groups import (
    CANDIDATE_CAP,
    DEFAULT_MEMBER_CAP,
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberGroup,
    MemberReadDeadline,
    MemberRoleDisagreement,
    MultiValuedConstraint,
    NotAStatisticalVariable,
    candidate_properties,
    node_subjects,
)
from dfo_data_tools.indexes.statvar_members.reverse import SlotBinding
from dfo_data_tools.indexes.statvar_members.reverse import safe_slot_filters as _safe_slot_filters
from dfo_data_tools.indexes.statvar_members.types import (
    EMPTY_READINGS,
    AbsentReading,
    CompleteArcReads,
    FiveTuple,
    KeyedArcReader,
    MemberArcReader,
    SubjectPage,
)
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

if TYPE_CHECKING:
    from dfo_data_tools.indexes.binding.read_identity import ReadIdentity
    from dfo_data_tools.release.serving.service import Release, ReleaseService

logger = logging.getLogger(__name__)

MEMBER_GROUP_CACHE_MAX_WEIGHT = 200_000
"""One per entry plus one per family dcid; a full cache is about 20 MB of families."""

MEMBER_PAGE_CACHE_MAX_WEIGHT = 500_000
"""One per page plus one per property read of each subject; a full cache is about 25 MB."""

_LOGGED_EXAMPLES = 3
"""A deep family can set aside hundreds of candidates."""

type _CacheKey = tuple[
    ReadIdentity,
    str,
    FiveTuple,
    frozenset[tuple[str, SlotBinding]],
    frozenset[tuple[str, AbsentReading]],
    int | None,
    tuple[str, ...],
    frozenset[str],
    frozenset[str],
]

type _PageKey = tuple[
    ReadIdentity, str, FiveTuple, frozenset[tuple[str, str]], tuple[str, ...], int
]

type _Arcs = dict[str, dict[str, tuple[str, ...]] | None]

type _SubjectsRequest = tuple[str, str, frozenset[tuple[str, str]], int]


@dataclass(frozen=True)
class _Refusal:
    """A refusal resting on arcs a read showed present, which no later read under the same
    generation can withdraw.

    `rebuild` makes a fresh exception per raise, since a shared one would pin each raiser's frames
    in its traceback.
    """

    stat_var: str
    property: str
    rebuild: Callable[[], Exception]


def _settled_refusal(exc: Exception) -> _Refusal | None:
    """The `_Refusal` for `exc`, or `None` when a later read could settle the walk otherwise."""
    match exc:
        case MultiValuedConstraint(stat_var=stat_var, property=prop, values=values):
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


def _settles(outcome: MemberGroup | BaseException) -> bool | None:
    """Whether the walk may store its page; `None` for a read failure or deadline."""
    match outcome:
        case MemberGroup(undismissed_rereadable=rereadable):
            return not rereadable
        case MultiValuedConstraint() | DegenerateObservationProperties():
            return _settled_refusal(outcome) is not None
        case MemberEnumerationTooLarge() | MemberRoleDisagreement() | NotAStatisticalVariable():
            return False
    return None


def _impugns(
    outcome: MemberGroup | BaseException,
    *,
    reads: _PageReads,
) -> bool:
    """Whether an outcome of a walk the page served rests on its reads and a fresh read could change
    it.

    Refusals do not: they rest on arcs shown present or on reads that go live again. A read failure
    or deadline says nothing about the page.
    """
    if not reads.served:
        return False
    match outcome:
        case MemberGroup(undismissed_candidates=undismissed, undismissed_rereadable=True):
            page = frozenset(reads.page_subjects)
            return any(dcid in page and not reads.arcs_complete(dcid) for dcid in undismissed)
    return False


@dataclass(frozen=True)
class _Page:
    subjects_request: _SubjectsRequest
    subjects: SubjectPage
    properties: tuple[str, ...]
    arcs: Mapping[str, dict[str, tuple[str, ...]] | None]


class _PageReads:
    """Reads through `graph`, recording the walk's page read, or serving `page` in its place.

    The page is the first reverse read and the first batch read of exactly those subjects with no
    probe budget. Any other read goes to `graph`.
    """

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
        self.served = False

    @property
    def page_subjects(self) -> tuple[str, ...]:
        return () if self._subjects is None else tuple(self._subjects[1].dcids)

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
            self.served = True
            return self._page.subjects
        subjects = node_subjects(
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
    read: ReadIdentity,
    content_key: str,
    five_tuple: FiveTuple,
    slots: Mapping[str, SlotBinding],
) -> _PageKey:
    return (
        read,
        content_key,
        five_tuple,
        frozenset(_safe_slot_filters(slots).items()),
        candidate_properties(slots),
        CANDIDATE_CAP,
    )


def weight(group: MemberGroup | _Refusal) -> int:
    if isinstance(group, _Refusal):
        return 1
    return 1 + len(group.family) + len(group.multi_valued_candidates) + len(group.stub_candidates)


def _page_weight(page: _Page) -> int:
    return 1 + len(page.subjects.dcids) * len(page.properties)


def _ttu[K: (_CacheKey, _PageKey)](key: K, value: object, now: float) -> float:
    # Imported late: it loads httpx, and this package must import without extras.
    from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key

    return ttu_from_stamp_key((key[0].generation,), value, now)


@dataclass
class _Flight:
    """One key's walk lock, and the outcome it leaves for the calls still waiting."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0
    group: MemberGroup | None = None
    refusal: _Refusal | None = None


@dataclass
class _PageFlight:
    """One page key's read in flight. `dropped` is set when a waiter's walk impugns the recorded
    page, so the reading walk does not store it.
    """

    released: threading.Event = field(default_factory=threading.Event)
    page: _Page | None = None
    dropped: bool = False

    def record(self, page: _Page) -> None:
        self.page = page
        self.released.set()


class MemberEnumerator:
    """Resolves member groups through a weighted, generation-keyed, single-flight cache."""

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
            cachetools.TLRUCache(maxsize=max_weight, ttu=_ttu, timer=timer, getsizeof=weight)
        )
        self._pages: cachetools.TLRUCache[_PageKey, _Page] = cachetools.TLRUCache(
            maxsize=max_page_weight, ttu=_ttu, timer=timer, getsizeof=_page_weight
        )
        self._flights: dict[_CacheKey, _Flight] = {}
        self._page_flights: dict[_PageKey, _PageFlight] = {}
        self._served_content: str | None = None
        self._following: tuple[ReleaseService, Callable[[], None]] | None = None

    def follow_swaps(self, service: ReleaseService) -> None:
        """On a swap of `service`, drop entries under other content keys and store none under them
        after.
        """
        self.close()
        with self._lock:
            self._served_content = service.snapshot().content_key
        self._following = (service, service.on_swap(self._swapped))

    def unfollow(self, service: ReleaseService) -> None:
        if self._following is not None and self._following[0] is service:
            self.close()

    def close(self) -> None:
        if self._following is not None:
            _, unregister = self._following
            self._following = None
            unregister()
        with self._lock:
            self._served_content = None

    def _swapped(self, release: Release) -> None:
        with self._lock:
            self._served_content = release.content_key
            for key in [key for key in self._groups if not self._storable(key)]:
                del self._groups[key]
            for page_key in [key for key in self._pages if not self._storable(key)]:
                del self._pages[page_key]

    def _storable(self, key: _CacheKey | _PageKey) -> bool:
        """Called under `_lock`."""
        return self._served_content in (None, key[1])

    def enumerate(
        self,
        *,
        graph: KeyedArcReader,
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
        """`enumerate_members` for the query, reading `graph` on a miss.

        `stamp_key` is the `GenerationStamp.key` of `graph`'s reads. `full_read_deadline` defaults
        to `deadline` and stays out of the cache key. A wait for another call's walk is bounded by
        the later of the two, a wait for its page by `deadline`.

        Raises:
            MemberReadDeadline: a read or wait passes its bound.
            ReleaseNotBound: no release is bound.
        """
        walked, read, content_key, held = _served_walk(
            graph, five_tuple=five_tuple, stamp_key=stamp_key
        )
        key: _CacheKey = (
            read,
            content_key,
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
            return _take(cached, spec_id=spec_id, label=label, source="hit")
        window = subject_ceiling if subject_ceiling is not None else CANDIDATE_CAP
        wait_until = _later(deadline, full_read_deadline)
        run = partial(
            enumerate_resolved,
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
        walk = _Walk(run=run, five_tuple=five_tuple, spec_id=spec_id, label=label)
        with self._flight(
            self._flights, key, five_tuple=five_tuple, window=window, deadline=wait_until
        ) as flight:
            cached = self._cached(key)
            if cached is not None:
                return _take(cached, spec_id=spec_id, label=label, source="hit")
            shared = flight.group or flight.refusal
            if shared is not None:
                return _take(shared, spec_id=spec_id, label=label, source="flight")
            try:
                if held:
                    group = walk.over(walked, cache="miss")
                else:
                    group = self._walk_page(
                        _page_key(read, content_key, five_tuple, slots),
                        walked,
                        walk,
                        window=window,
                        deadline=deadline,
                    )
            except (MultiValuedConstraint, DegenerateObservationProperties) as exc:
                refusal = _settled_refusal(exc)
                if refusal is not None:
                    flight.refusal = refusal
                    self._store(key, refusal)
                raise
            flight.group = group
            # Stubs rest on trusted reads, so a group with stubs is stored like any settled one.
            if not group.undismissed_rereadable:
                self._store(key, group)
            return group

    def clear(self) -> None:
        """A walk in flight still stores its result."""
        with self._lock:
            self._groups.clear()
            self._pages.clear()

    def _cached(self, key: _CacheKey) -> MemberGroup | _Refusal | None:
        with self._lock:
            return self._groups.get(key)

    def _store(self, key: _CacheKey, entry: MemberGroup | _Refusal) -> None:
        with self._lock:
            if weight(entry) <= self._groups.maxsize and self._storable(key):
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
        """A waiter waits only until `deadline`, since a page recorded later would serve none of its
        reads.
        """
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
        try:
            try:
                group = walk.over(_PageReads(graph, on_record=flight.record), cache="miss")
            except Exception as exc:
                self._store_page(page_key, flight, walk, settles=_settles(exc))
                raise
            self._store_page(page_key, flight, walk, settles=_settles(group))
            return group
        finally:
            with self._lock:
                del self._page_flights[page_key]
            flight.released.set()

    def _replay(
        self, page_key: _PageKey, page: _Page, graph: MemberArcReader, walk: _Walk
    ) -> MemberGroup:
        reads = _PageReads(graph, page)

        def cache() -> str:
            return "page-hit" if reads.served else "page-unserved"

        try:
            group = walk.over(reads, cache=cache)
        except Exception as exc:
            if _impugns(exc, reads=reads):
                self._drop_page(page_key, page, walk, reason=type(exc).__name__)
            raise
        if _impugns(group, reads=reads):
            self._drop_page(page_key, page, walk, reason="undismissed")
        return group

    def _store_page(
        self, page_key: _PageKey, flight: _PageFlight, walk: _Walk, *, settles: bool | None
    ) -> None:
        page = flight.page
        if page is None:
            return
        with self._lock:
            if not settles:
                reason = "unsettled" if settles is False else "failed"
            elif flight.dropped:
                reason = "dropped"
            elif _page_weight(page) > self._pages.maxsize:
                reason = "over-cap"
            elif not self._storable(page_key):
                reason = "swapped"
            else:
                self._pages[page_key] = page
                return
        _log_page(walk, action="skipped", reason=reason, page=page)

    def _drop_page(self, page_key: _PageKey, page: _Page, walk: _Walk, *, reason: str) -> None:
        with self._lock:
            dropped = self._pages.get(page_key) is page
            if dropped:
                del self._pages[page_key]
            flight = self._page_flights.get(page_key)
            if flight is not None and flight.page is page:
                flight.dropped = dropped = True
        if dropped:
            _log_page(walk, action="dropped", reason=reason, page=page)

    @contextmanager
    def _flight[K](
        self,
        flights: dict[K, _Flight],
        key: K,
        *,
        five_tuple: FiveTuple,
        window: int,
        deadline: float | None,
    ) -> Generator[_Flight]:
        """Waits for another call's walk until `deadline` narrowed by the request deadline."""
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
    run: Callable[..., MemberGroup]
    five_tuple: FiveTuple
    spec_id: str | None
    label: str

    def over(self, graph: MemberArcReader, *, cache: str | Callable[[], str]) -> MemberGroup:
        started = time.monotonic()
        try:
            group = self.run(graph=graph)
        except Exception as exc:
            served_as = cache if isinstance(cache, str) else cache()
            refusal = _settled_refusal(exc)
            logger.info(
                "statvar_members.walk spec_id=%s five_tuple=%s cache=%s outcome=%s "
                "stat_var=%s property=%s conflict_role_reads=%s elapsed_s=%.2f",
                self.spec_id,
                self.label,
                served_as,
                type(exc).__name__,
                refusal.stat_var if refusal else getattr(exc, "stat_var", "-"),
                refusal.property if refusal else getattr(exc, "property", "-"),
                getattr(exc, "conflict_role_reads", "-"),
                time.monotonic() - started,
            )
            raise
        served_as = cache if isinstance(cache, str) else cache()
        logger.info(
            "statvar_members.walk spec_id=%s five_tuple=%s cache=%s truncated=%s "
            "proven_complete=%s candidates_considered=%d full_read=%s inconsistent=%d "
            "undismissed=%d stubs=%s multi_valued%s=%d multi_valued_examples=%s "
            "conflict_role_reads=%d outcome=%s elapsed_s=%.2f",
            self.spec_id,
            self.label,
            served_as,
            group.truncated,
            group.proven_complete,
            group.candidates_considered,
            group.full_read,
            len(group.inconsistent_candidates),
            len(group.undismissed_candidates),
            ",".join(group.stub_candidates) or "-",
            # A truncated walk's set-aside candidates are only its page's.
            "_page" if group.truncated else "",
            len(group.multi_valued_candidates),
            ",".join(group.multi_valued_candidates[:_LOGGED_EXAMPLES]) or "-",
            group.conflict_role_reads,
            _outcome(group),
            time.monotonic() - started,
        )
        return group


def _take(
    entry: MemberGroup | _Refusal,
    *,
    spec_id: str | None,
    label: str,
    source: Literal["hit", "flight"],
) -> MemberGroup:
    if isinstance(entry, _Refusal):
        refusal = entry.rebuild()
        logger.info(
            "statvar_members.walk spec_id=%s five_tuple=%s cache=refusal-%s outcome=%s "
            "stat_var=%s property=%s",
            spec_id,
            label,
            source,
            type(refusal).__name__,
            entry.stat_var,
            entry.property,
        )
        raise refusal
    logger.info(
        "statvar_members.walk spec_id=%s five_tuple=%s cache=%s outcome=%s",
        spec_id,
        label,
        source,
        _outcome(entry),
    )
    return entry


def _log_page(walk: _Walk, *, action: str, reason: str, page: _Page) -> None:
    logger.info(
        "statvar_members.page spec_id=%s five_tuple=%s action=%s reason=%s subjects=%d weight=%d",
        walk.spec_id,
        walk.label,
        action,
        reason,
        len(page.subjects.dcids),
        _page_weight(page),
    )


def _served_walk(
    graph: KeyedArcReader, *, five_tuple: FiveTuple, stamp_key: str
) -> tuple[MemberArcReader, ReadIdentity, str, bool]:
    """The reader, read identity and content key for a walk. A family available in the release reads
    the release.

    Raises `ReleaseNotBound`.
    """
    # Imported late, so the package imports without the release and catalogue packages.
    from dfo_data_tools.indexes.binding.catalogue import current_catalogue
    from dfo_data_tools.indexes.binding.read_identity import read_identity
    from dfo_data_tools.indexes.binding.release import current_release

    release = current_release()
    read = read_identity(source_key=graph.source_key(), stamp_key=stamp_key)
    if release.origin.holds_family(five_tuple, catalogue=current_catalogue()):
        return release.origin.reader, read, release.content_key, True
    return graph, read, release.content_key, False


def _later(deadline: float | None, full_read_deadline: float | None) -> float | None:
    """`None` when either is unbounded."""
    if deadline is None:
        return None
    return deadline if full_read_deadline is None else max(deadline, full_read_deadline)


def _five_tuple_label(five_tuple: FiveTuple) -> str:
    five_tuple = logged_five_tuple(five_tuple)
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
    if group.truncated and not group.proven_complete:
        return "candidate_window"
    if group.undismissed_candidates:
        return "undismissed"
    if not group.members:
        return "empty"
    return "settled"


_SHARED = MemberEnumerator()


def shared_enumerator() -> MemberEnumerator:
    return _SHARED
