"""Process-level cache of resolved `StatVar` member groups.

One `MemberEnumerator` serves every surface in a process (`shared_enumerator`), so the
Datasets doors and Search's member walk read one group for one query, and a mint warms
the resubmit that follows it. The instance has no graph: each call passes its reader
and the key of the generation stamp its reads belong to (`GenerationStamp.key`). Entries key
on the read identity of the call (`dfo_data_tools.indexes.binding.read_identity.ReadIdentity`: the reader's
`source_key`, that stamp key, the bound catalogue's build id, and whether the build's walk
table answers for the bound release) and on the query, and expire by
`dfo_data_tools.platform.generation.stamp.ttu_from_stamp_key` applied to the stamp key, so a new graph generation, a
new catalogue build, another backend or a release that turns the walk table on or off walks
afresh, and an unknown generation keeps its entries for the shorter unknown lifetime. The
origin catalogue's walk table can answer a walk's reads in place of the graph
(`dfo_data_tools.indexes.origin_catalogue.serving.graph`) only while the bound release comes from the ingestion the build
read (`Catalogue.walk_current`), which a release serving the same views from another import
changes, so the identity has it beside the content key. The identity is built once per call.

A call reads the request's graph release (`dfo_data_tools.indexes.binding.release.current_release`), and
raises when none is bound. A family available in the release
(`dfo_data_tools.release.serving.origin.ReleaseOrigin.holds_family`) walks the release's graph reader in place
of the caller's, and every entry's key also has the release's content key
(`dfo_data_tools.release.serving.service.Release.content_key`), so a swap that changes a view walks afresh and a
swap whose every view the new release takes over keeps every group. An enumerator following the
process's release service (`MemberEnumerator.follow_swaps`, which `dfo_data_tools.release.serving.service` sets
up for `shared_enumerator` and ends when the service's last lease is given back) drops the
entries of every other content key once a swap serves a new one, and stores none for a replaced
content key after it.

Each entry weighs one plus its family size, the dcids of every confirmed candidate
before antichain reduction, since a deep root's family runs to about 14,000 dcids.
Concurrent misses on one key run one enumeration. The others wait, each bounded by its
deadline narrowed by the bound request deadline (`bounded_deadline`), then take the
group that walk returned, stored or not, or the refusal it stored, or, when it raised
anything else, walk themselves. Settled `MemberGroup` values are stored for later calls,
and so are the refusals that rest on arcs a read showed present (`_Refusal`), which later
calls raise afresh. A group is settled unless a later walk can dismiss one of its undismissed
candidates (`MemberGroup.undismissed_rereadable`), so a group whose undismissed candidates
a trusted read settled, such as a read that found them absent, is stored too, and one with a
candidate a probe budget left on a batch read is not. Any other refusal, a read
failure, a deadline crossing or a group a later walk can settle otherwise stays uncached. A
group whose family rests on a value the graph cannot resolve
(`MemberGroup.unresolved_multi_valued_candidates`) is stored with its family unstated, since a
read under the same generation returns the same unresolved value.

Below the group cache sits a cache of walk pages (`_Page`): a walk's reverse read and its
batch read of that page's arcs, nearly all of a deep family's walk (one 4,000-subject read
and 80 arc chunks for `Count_Person`). Neither read depends on the query's recall seeds,
readings or role keys, so a page keys on the read identity, the release's content key, the
five-tuple, the `value` slot filters, the properties read and the candidate cap (`_page_key`),
and serves every query of the family whatever it recalled. Readers of one stamp that read
different backends do not share any page. A miss on the group cache runs `enumerate_resolved` over a reader that serves a stored page in place of
those two reads (`_PageReads`), so seeds, probe budgets, elections and refusals act as they
do on a live read of the same page. A page is stored only after the walk that read it ended
in an outcome the group cache stores (`_settles`), and dropped when a later walk over it
ends in an outcome that rests on the page's reads and that a fresh read of the page
could change (`_impugns`), so an arc a read dropped stays rereadable. An outcome that rests
on the call's inputs, such as its seeds, readings or role keys, leaves the page as it
is. Concurrent misses on one page run one read (`_PageFlight`). The others wait, bounded by
their `deadline` narrowed by the bound request deadline, only until that read records
its page, then walk over it while the reading walk runs on; when that walk ends without
recording one, a waiter takes the next read in its place. A family available in the release uses
the release's in-memory reader, which does not need any page.

Each walk logs one INFO line, `statvar_members.walk`, whose `cache` field names how the
call was served: `hit` (a stored group), `refusal-hit` (a stored refusal, with its `StatVar`
and property), `flight` or `refusal-flight` (the group or refusal another call's walk of
the same key returned while this call waited), `miss` (a live walk), `page-hit` (a walk
over a stored page that served its page read) or `page-unserved` (a walk that found a
stored page whose reads it did not ask, and read live). Its `conflict_role_reads` field
counts the root-keyed conflicted candidates the walk needed to read alone for their roles
(`MemberGroup.conflict_role_reads`). A page the reading walk does not
store, and a stored page a later walk drops, log one INFO line each,
`statvar_members.page`, whose `action` is `skipped` or `dropped` and whose `reason` names
why.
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
"""Total weight the cache holds, one per entry plus one per family dcid. A family dcid
costs about 100 bytes (a 40-character string and its tuple slot), so a full cache holds
about 20 MB of families, 2% of the 1 GiB the service shares with Search's other caches.
That is fourteen deep-root families of 13,800 dcids, or thousands of the median walk's."""

MEMBER_PAGE_CACHE_MAX_WEIGHT = 500_000
"""Total weight the page cache holds, one per page plus one per property read of each
subject, since each subject's arc dict holds every property read. A property read costs about
51 bytes, so the `Count_Person` page, 4,000 subjects of 51 properties, holds 10.4 MB. A full
cache holds about 25 MB, two such pages or hundreds of the median family's."""

_LOGGED_EXAMPLES = 3
"""How many of a walk's set-aside candidates (`MemberGroup.multi_valued_candidates`) its log
line names beside their count. A deep family can set aside hundreds."""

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
    """A walk's refusal that rests on arcs a read showed present, which no later read under
    the same generation can withdraw: a constraint arc with two or more values, at least
    one of which the slot's binding admits (`MultiValuedConstraint`), or an
    `observationProperties` arc naming `observationAbout` (`DegenerateObservationProperties`).
    A read can drop an arc but never add one, so a later walk of the same candidates refuses
    again or, after a dropped arc, settles on a read that hides the fault. `rebuild` builds it afresh for each raise, since an
    exception shared across calls would pin each raiser's frames in its traceback. `stat_var` and
    `property` name it in the walk's log line."""

    stat_var: str
    property: str
    rebuild: Callable[[], Exception]


def _settled_refusal(exc: Exception) -> _Refusal | None:
    """The `_Refusal` `exc` is, or `None` when a later read could settle the walk otherwise.

    `_confirm_member` marks a candidate conflicted when a constraint arc has two or more
    values and the binding admits any of them, whatever their order, and the walk decides
    the raise once, after its final election, from those conflicts and the elected group. The
    same reads under the same stamp so raise the same refusal, and the walk raises one only
    when no later read can change the block, returning its group with the conflict among
    the undismissed candidates otherwise. A value the graph cannot resolve
    (`UNRESOLVED_NODE`) is graph content, which a read under the same generation returns
    again, so a refusal resting on one is settled too."""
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
    """Whether a walk's outcome lets the reading walk store its page: `True` for one the group
    cache stores (a group no later walk can settle otherwise, or a settled refusal), `False`
    for any other group or refusal, and `None` for a read failure or deadline crossing."""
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
    """Whether a walk over a stored page ended in an outcome that rests on reads recorded
    for that page and that a fresh read could change, so the page is dropped.

    Only a walk the page served (`_PageReads.served`) can impugn it. Of the outcomes the group
    cache does not store:

    - A group a later walk can settle otherwise (`MemberGroup.undismissed_rereadable`)
      impugns the page when one of its undismissed candidates is a page subject `reads` does
      does not fully cover: its state rests on the page's batch read, which may have dropped an
      arc. An undismissed seed is read live under its probe budget.
    - `MemberEnumerationTooLarge`, `MemberRoleDisagreement` and `NotAStatisticalVariable` do
      not. The first counts members confirmed on arcs a read showed present, and a read
      cannot add an arc. The second rests on the roles of members whose roles the walk reads
      again live (`_reverify_antichain`, `_settle_role_absence`); the third on a trusted
      single-dcid re-read, which goes live. Which members reach these checks turns on the
      call's seeds, readings and role keys, which the page key leaves out.

    A read failure or deadline crossing says nothing about the page."""
    if not reads.served:
        return False
    match outcome:
        case MemberGroup(undismissed_candidates=undismissed, undismissed_rereadable=True):
            page = frozenset(reads.page_subjects)
            return any(dcid in page and not reads.arcs_complete(dcid) for dcid in undismissed)
    return False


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

    A walk's first reverse read is its page (`enumerate_resolved` reads it before anything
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
        self.served = False
        """Whether `page` served the walk's page read."""

    @property
    def page_subjects(self) -> tuple[str, ...]:
        """The subjects of the walk's first reverse read, empty before it."""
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
    """The page key of a walk, built from what its reverse read and page batch read depend on."""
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
    """The expiry of the generation stamp the key's read identity has."""
    # Importing `dfo_data_tools.platform.generation` loads httpx, which only the `sdmx` and `generation` extras
    # install. A walk reads a live graph client, which needs httpx too, so the import waits
    # for the first stored group and `dfo_data_tools.indexes.statvar_members` imports without extras.
    from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key

    return ttu_from_stamp_key((key[0].generation,), value, now)


@dataclass
class _Flight:
    """One group key's walk lock, the calls using or waiting for it, and what the last walk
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
    over it ended in an outcome that drops a stored page (`_impugns`). The reading walk then
    does not store it, as if the waiter's walk had run after the store."""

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
            cachetools.TLRUCache(maxsize=max_weight, ttu=_ttu, timer=timer, getsizeof=weight)
        )
        self._pages: cachetools.TLRUCache[_PageKey, _Page] = cachetools.TLRUCache(
            maxsize=max_page_weight, ttu=_ttu, timer=timer, getsizeof=_page_weight
        )
        self._flights: dict[_CacheKey, _Flight] = {}
        self._page_flights: dict[_PageKey, _PageFlight] = {}
        # The content key of the release the followed service serves, `None` while following
        # none.
        self._served_content: str | None = None
        # The followed service and the function that unregisters its swap callback.
        self._following: tuple[ReleaseService, Callable[[], None]] | None = None

    def follow_swaps(self, service: ReleaseService) -> None:
        """Drop every group and page keyed on a content key other than the one of the release
        `service` serves once it swaps, and store none under such a key after, in place of any
        service followed before. `unfollow` and `close` stop following, and drop the
        enumerator's reference to it."""
        self.close()
        with self._lock:
            self._served_content = service.snapshot().content_key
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
            self._served_content = None

    def _swapped(self, release: Release) -> None:
        with self._lock:
            self._served_content = release.content_key
            for key in [key for key in self._groups if not self._storable(key)]:
                del self._groups[key]
            for page_key in [key for key in self._pages if not self._storable(key)]:
                del self._pages[page_key]

    def _storable(self, key: _CacheKey | _PageKey) -> bool:
        """Whether `key` names the content key of the release the followed service serves, or
        no service is followed. Called under `_lock`."""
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
        """Return the group `dfo_data_tools.indexes.statvar_members.enumerate.enumerate_members` resolves for the query,
        reading `graph` on a miss.

        `stamp_key` is the `GenerationStamp.key` of `graph`'s reads. The cache key has the read
        identity built from it and `graph`'s `source_key` (`_served_walk`), so readers of one
        stamp that read different backends do not share any group, the bound release's content key, the
        five-tuple, slots, readings, `subject_ceiling`, extra candidates, and bound and open
        role keys. `deadline`
        bounds the walk's first page and `full_read_deadline`, which defaults to `deadline` and
        stays out of the key, its full read. The later of the two, narrowed by the bound
        request deadline (`bounded_deadline`), bounds any wait for another call's walk of the
        same key. `deadline` alone, so narrowed, bounds a wait for another call's read of the
        same page, since the walk over that page reads it under `deadline`. A read or wait past
        its bound raises `MemberReadDeadline`.
        `spec_id` names the walk in its log line. A settled refusal (`_Refusal`) is stored
        and raised afresh to later calls. Other enumeration errors propagate uncached. A group
        a later walk can settle otherwise (`MemberGroup.undismissed_rereadable`) is returned
        uncached, so a call after its walk's flight ends reads its undismissed candidates
        again. Calls waiting on that flight take the group it returned. Any other group is
        settled and stored, including one whose undismissed candidates a trusted read
        settled, since a fresh walk leaves them as they are. A miss walks over
        the family's stored page when there is one (`_Page`)."""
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
            # A group with stubs is stored like any settled group: each stub rests on a read
            # the graph client trusts (`MemberGroup.stub_candidates`), so a later walk under
            # the same generation reads the same.
            if not group.undismissed_rereadable:
                self._store(key, group)
            return group

    def clear(self) -> None:
        """Drop every stored group, refusal and page. A walk in flight still stores its result."""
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
        """Walk over `page_key`'s stored page, or read it under the page's flight (`_PageFlight`),
        storing it when the walk's outcome settles it (`_settles`). A call finding the flight
        waits until `deadline`, the call's first-page deadline narrowed by the bound request
        deadline (`bounded_deadline`), for its page, since a walk over the page checks that
        bound before its first read and a page recorded past it would serve no read. The call
        then walks over that page, stored or not, while the reading walk runs on. When that
        walk ends without recording a page, the call tries again. It walks over a page stored
        since, joins another call's read, or reads the page itself."""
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
        """Walk over `page`, dropping it from the page cache when the walk ends in an outcome
        that impugns the page's reads (`_impugns`)."""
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
        """Store the page `flight` recorded when `settles`, logging why it is not stored when
        the walk recorded one."""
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
        """Drop `page` if stored, or keep its reading walk from storing it, logging either."""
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
        """Have `key`'s walk lock, waiting at most until `deadline`, narrowed by the bound
        request deadline (`bounded_deadline`), for another call's walk, and yield its flight.
        The narrowed deadline limits a caller to a nearer bound, such as a fail-open budget, whatever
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
    five_tuple: FiveTuple
    spec_id: str | None
    label: str

    def over(self, graph: MemberArcReader, *, cache: str | Callable[[], str]) -> MemberGroup:
        """Walk `graph`, logging the outcome with `cache`, how the call was served, or with
        what `cache` returns once the walk ends."""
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
            # A truncated walk's set-aside candidates are its page's, a sample of the family.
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
    """Return a group, or raise a refusal afresh, logging how the call took it: `hit` for a
    stored entry, `flight` for one another call's walk of the same key returned while this
    call waited, stored or not."""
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
    """Log a page the reading walk did not store, or a stored page a later walk dropped."""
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
    """The reader `five_tuple`'s walk reads, the read identity and content key its group and
    page key on, and whether the release has the family: the release's graph reader for a
    family available in the release, else `graph`, the identity of `graph`'s reads under `stamp_key`
    (`dfo_data_tools.indexes.binding.read_identity`), and the bound release's content key
    (`dfo_data_tools.release.serving.service.Release.content_key`). Raises
    `dfo_data_tools.indexes.binding.release.ReleaseNotBound` when no release is bound."""
    # Imported here, as `_ttu` imports `dfo_data_tools.platform.generation`, so `dfo_data_tools.indexes.statvar_members` imports
    # without the release and catalogue packages.
    from dfo_data_tools.indexes.binding.catalogue import current_catalogue
    from dfo_data_tools.indexes.binding.read_identity import read_identity
    from dfo_data_tools.indexes.binding.release import current_release

    release = current_release()
    read = read_identity(source_key=graph.source_key(), stamp_key=stamp_key)
    if release.origin.holds_family(five_tuple, catalogue=current_catalogue()):
        return release.origin.reader, read, release.content_key, True
    return graph, read, release.content_key, False


def _later(deadline: float | None, full_read_deadline: float | None) -> float | None:
    """The bound a walk with these deadlines can run to, `None` when either is unbounded."""
    if deadline is None:
        return None
    return deadline if full_read_deadline is None else max(deadline, full_read_deadline)


def _five_tuple_label(five_tuple: FiveTuple) -> str:
    """The five arcs a log line may name (`logged_five_tuple`), joined by `/`, `-` for an absent
    arc and `?` for an unresolved denominator."""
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
