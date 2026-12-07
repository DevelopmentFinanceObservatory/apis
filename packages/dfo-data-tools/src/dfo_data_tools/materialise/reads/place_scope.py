"""The default place scope: the places a subject-only `StatVar` covers in a request that names no
place.

A `StatVar`'s scope is every place with observations, at every level: countries, regions
and aggregates, Earth, administrative areas, cities, organisations and any other place SDMX
`/availability` lists for its `observationAbout`. Search's default scope and the datasets mint
both read it here (`read_default_presence`), so the two agree by construction. The scope is a
function of the `StatVar`, the graph generation and the backends read: a `StatVar` gets the same
scope minted alone, in a group, and in Search, which probes, counts and
fetches each member it answers with at that member's scope. Places are in `scope_places`
order, by dcid with Earth last.

The rule, per `StatVar`:

1. A `StatVar` whose scope is settled under the graph client's generation stamp
   (`GenerationStamp.key`), the backends its reads take (each reader's `source_key`) and the
   request's source scope (`Catalogue.scope`) takes it from the process-wide memo with no read.
2. Otherwise its unfiltered availability read runs on the module's settle pool
   (`AVAILABILITY_WORKERS` threads, up to `SETTLE_THREADS` while callers have left reads),
   single-flight per stamp key, backends and `StatVar`. Each `read_default_presence` call queues
   its reads in its lane, the statistical variables it consults first and
   then those it probes, each in the order given, and each free settle thread takes the next read of
   the next lane in turn, a new lane first. A lone call uses every thread, and a call arriving
   beside one that queued hundreds of reads, as a known family's presence read does, has its first
   read taken at the next free thread. A call that wants a `StatVar` whose read waits in another
   call's lane puts that flight in its lane too, and the first lane to reach it runs it, so the
   call never waits behind another call's backlog. A read is waited for while some call waits on it,
   from when the call queues or joins it until that call's wait ends, so a running read whose last
   caller leaves becomes one no call waits for. A queued read no call waits for, one queued past
   the per-request cap or one whose calls' windows have all ended, starts only while fewer than
   `AVAILABILITY_WORKERS - AWAITED_RESERVE` running reads have no waiter and fewer than
   `AVAILABILITY_WORKERS` run. A queued read a call waits for starts while fewer than
   `AVAILABILITY_WORKERS` reads run, or fewer than `AWAITED_RESERVE` beyond the running reads with
   no waiter, up to `SETTLE_THREADS`. So `AWAITED_RESERVE` threads are free
   or run reads a call waits for, however many earlier callers left their reads, until
   `SETTLE_THREADS - AWAITED_RESERVE` running reads have no waiter. Each read's GETs run under a
   claim (`dc_sdmx.GetClaim`) whose flag indicates whether a call waits on the read, set as calls
   join and leave and read when the GET asks for its slot, so Search's GET slots
   (`dc_sdmx.ClaimedSlots`) apply the same rule. A GET without a waiter can take an ordinary
   slot only within `AWAITED_RESERVE`, or fewer if `total_slots` reduces the reserve. A GET
   with a waiter can use the slots above those allocated to GETs without waiters. An
   unattended read stops after its first GET and stays unsettled. A read runs for at most
   `SETTLE_SECONDS` from when it has its GET slot, capped at `MAX_EVERY_PLACE` values and
   `MAX_EVERY_PLACE_BYTES`, and for at most `SETTLE_DEADLINE_SECONDS` from its submission, slot
   waits included. The request waits for it for `EVERY_PLACE_SECONDS`. The read settles whether or
   not the request still waits, in the context of the call that queued it, detached from that call's
   bound deadline (`detached_context`), so its logs and request timings land on that call's request.
   Its outcome is memoised when it is definite: a list within the caps, a value or byte cap, or an
   HTTP 5xx other than 502, 503 and 504. A gateway status or a read past either time bound is not
   memoised.
3. A list is checked against the graph: one batched `typeOf` read (`node_arcs_many`) over the places
   of every list a call's consulted statistical variables have that no earlier check answered, and beside it one
   over the places only its probes list, both within one `PLACE_CHECK_SECONDS` window, so a probe
   batch that fails or runs past its window leaves the consulted statistical variables settled. A place with no
   node leaves the scope, and the checked scope is memoised. Each place's answer is memoised too,
   under the generation stamp key and the graph client's backends, and a place another check is
   reading waits for that read, so concurrent requests and a batch of variables read each place
   once. Availability lists data keys the graph has no node for: on dev
   `LifeExpectancy_Person_Female` lists `country/SouthAfrica` beside `country/ZAF`.
4. Every other `StatVar` takes its countries with data, from one `entities_with_data_by_variable`
   read over Earth's countries and Earth for all of them, else Earth when only Earth has data,
   else nothing. That scope is memoised when availability's answer was definite. A `StatVar` whose
   read is still running after `EVERY_PLACE_SECONDS`, whose read ended in a gateway status or at
   either time bound, whose node check ran past its window or failed on the server, or that is
   probed past `MAX_COLD_READS_PER_REQUEST`, takes its countries for that request only and is
   listed in `DefaultPresence.unsettled`. A call waits `EVERY_PLACE_SECONDS` however busy the
   settle pool is, for every `StatVar` it consults and for the statistical variables it probes up to the request's
   cap, in the order given. Every call names the statistical variables it consults, and probes the rest. A probe
   read past the cap is queued in the call's lane to settle while fewer than `MAX_QUEUED_SETTLES`
   reads no call waits for are queued, and is dropped past that. When a call's wait ends, its
   queued reads that no other call waits for are dropped past that bound too, last queued first,
   ending unsettled and unmemoised. A later reader of the presence asks whether the memo has since
   settled an unsettled `StatVar` at the scope the request took (`DefaultPresence.current_scope`).
5. The request's deadline bounds every wait and graph read. A wait or read it ends raises
   `PlaceScopeDeadlineError`, which both doors answer 504 `timeout`.
6. Any other failed availability read of a `StatVar` a call consults, or of any `StatVar` a settling
   call reads, raises `PlaceScopeReadError`, a `GraphReadError` with the response's
   `upstream_status`, whichever door's reader made the read. Reads are single-flight across
   doors whose readers name the same backends, so a request can wait on a read another door's
   reader started, and both doors refuse the error as a retryable upstream failure. A
   non-settling call's probe whose read fails takes its countries for that request only and is
   listed in `DefaultPresence.unsettled`, so one probe cannot fail the request.

Each countries fallback an availability read or node check takes, and each read that ends in
an error, logs one warning naming its statistical variables and the cause.

Search answers fast and marks unsettled scopes. The mint settles. A settling read
(`read_default_presence(settle=True)`) does not take any fallback for time or the per-request cap: it
starts or joins every `StatVar`'s read and waits for its outcome, up to the request's
deadline and `SETTLE_DEADLINE_SECONDS`, so a cold mint and a warm re-mint state the same scopes.
It takes countries on a definite fallback, and on a transient one, which it lists in
`DefaultPresence.unsettled`.

On dev, GDP per capita lists 215 places in 0.6 to 1.0 s and life expectancy 1,846 in 0.7 to
0.8 s, so both answer at every level, while `Count_Person` fails HTTP 500 after about 9 s and
`Count_Person_Female` lists 701,813 places, so both take their countries.

DFO and base Data Commons variables read our mixer's `/availability`. UN System Data Commons
variables are absent from our mixer's SDMX service and read the UN deployment's, which the
origin graph client returns (`PresenceReader.un_availability`).

The two sources count provenance differently. Availability counts observations under every
provenance, and origin admission applies later, at the facet probe, so an every-place scope can
have a place with data only from an excluded provenance, which serves no row there. The
countries fallback counts admitted facets only.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import sys
import threading
import time
import weakref
from collections import deque
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from concurrent.futures import Future, InvalidStateError, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final, NamedTuple, Protocol

from cachetools import TLRUCache

from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.datacommons.sdmx.client import (
    EntityFilter,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxClientError,
)
from dfo_data_tools.datacommons.sdmx.slots import (
    ClaimRefusedError,
    GetClaim,
    claiming,
)
from dfo_data_tools.indexes.binding.catalogue import current_source_scope, unit_lifted_reads
from dfo_data_tools.indexes.origin_catalogue.serving.graph import is_un_dcid
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.generation.stamp import GenerationStamp, ttu_from_stamp_key
from dfo_data_tools.platform.runtime.request_deadline import detached_context

logger = logging.getLogger(__name__)

DEFAULT_SCOPE_PARENT: Final = "Earth"
"""The worldwide place. A scope holding it alone is a worldwide total."""

DEFAULT_SCOPE_CHILD_TYPE: Final = "Country"
"""The place type of the countries fallback's members under `DEFAULT_SCOPE_PARENT`."""

MAX_EVERY_PLACE: Final = 5_000
"""The most places a StatVar's unfiltered read returns before its scope falls back to countries.
It admits GDP (1,996 places on dev) and life expectancy (1,846). A group's facet probe
counts each member's own places against `facets._MAX_COLLECTION_PROBE_PAIRS` (200,000), so 40
members at a full 5,000-place scope fit."""

MAX_EVERY_PLACE_BYTES: Final = MAX_EVERY_PLACE * 64
"""The most body bytes the unfiltered read downloads before its scope falls back to countries,
as it does past `MAX_EVERY_PLACE`. It allows 64 bytes a place, and a listed place costs its dcid
plus 3 bytes of quoting and separator: on dev GDP's 1,996 places arrive in 46,215 bytes (23 a
place) and `Count_Person_Female`'s 701,813 in 23.8 MB (34 a place). The cap, 320,000 bytes,
stops that read after its first 1.3 percent."""

EVERY_PLACE_SECONDS: Final = 2.0
"""How long a request waits for a StatVar's unfiltered read before it takes the StatVar's
countries for that request. The read runs on to `SETTLE_SECONDS`. On dev a light read takes 0.5
to 1.0 s cold, and 1.0 s at the median beside dense reads 16 at once. Every read past 2 s
listed hundreds of thousands of places or failed."""

SETTLE_SECONDS: Final = 15.0
"""How long an unfiltered read runs, from when it holds its GET slot, before it ends unsettled.
On dev the slowest full answer, `Count_Person_Female`'s 701,813 places, took 4.5 to 13.8 s, and
`Count_Person`'s HTTP 500 came after 8.9 to 10.9 s."""

SETTLE_DEADLINE_SECONDS: Final = 30.0
"""How long an unfiltered read may take from when it is submitted to the settle pool: its wait
for a settle thread and a GET slot, plus its own `SETTLE_SECONDS`. A read past it ends unsettled
and is not memoised, and a queued read whose bound has passed ends without a request, so no read
holds a settle thread, or delays process exit, longer than this after its submission."""

PLACE_CHECK_SECONDS: Final = 4.0
"""The window a call's node check runs in: its consulted batch and its probe batch (`_check_lists`)
each confirm their lists' places within it, and a batch past it gives the StatVars whose lists it
checks their countries for the request. On dev it reads GDP's 1,996 places in 0.52 to 0.66 s and
2,648 places in 0.99 to 1.2 s; about one read in 20 runs past 1.9 s."""

AVAILABILITY_WORKERS: Final = 16
"""The settle pool's threads, so the most availability reads running at once in the process.
It equals the ordinary slots of Search's SDMX GET cap at the default total of 20
(`SDMX_TOTAL_SEMAPHORE`, 20 less a reserve of 4). On dev 100 light reads take 1.7 s
16 at once and 2.9 to 3.4 s 8 at once."""

MAX_QUEUED_SETTLES: Final = 1_000
"""The most queued reads no call waits for: probe reads past `MAX_COLD_READS_PER_REQUEST`,
and reads whose calls' waits have all ended. At the dev rate of 100 light reads in 1.7 s a full
queue drains in about 17 s. A probe read past the cap that arrives at a full queue is not
queued, and a call whose wait ends past the bound drops its queued reads no other call waits
for; either starts when a later request needs it. A read a call waits for is always queued."""

MAX_COLD_READS_PER_REQUEST: Final = 100
"""The most probe reads one request waits for off the settle pool, counted across the calls
that share its presence (`known`) in the order they probe: reads it starts, and reads it joins
that wait in another call's lane. A call waits `EVERY_PLACE_SECONDS` for each of them however
many reads the pool runs. A request probing more StatVars takes their countries for the rest
and queues their reads to settle. The StatVars a call consults are waited for outside the cap.
On dev 100 light reads take 1.7 s 16 at once."""

AWAITED_RESERVE: Final = 4
"""The settle threads kept free or running reads a call waits for. Running reads are counted by
whether a call waits on them now, so a read whose last caller left counts against the reads no
call waits for, which start only while fewer than `AVAILABILITY_WORKERS - AWAITED_RESERVE` of
them run. A read a call waits for may start past `AVAILABILITY_WORKERS` while fewer than
`AWAITED_RESERVE` threads beyond the running reads with no waiter are taken. On dev
`Count_Person` holds its thread about 9 s before it fails, so 16 reads whose callers' windows
ended would otherwise hold every thread past a later call's `EVERY_PLACE_SECONDS`."""

SETTLE_THREADS: Final = 2 * AVAILABILITY_WORKERS
"""The settle pool's threads, the most reads running at once however many callers left theirs.
Reads past `AVAILABILITY_WORKERS` start only for a call waiting on them. Search's GET slots
(`SDMX_TOTAL_SEMAPHORE`, a `dc_sdmx.ClaimedSlots`) hold a reserve of their total back for such
reads in the same way. `AWAITED_RESERVE` is the reserve's upper bound; `total_slots` in
`search.engine.clients.sdmx` sizes it from the configured total and chunk width."""

MEMO_MAX_PLACES: Final = 2_000_000
"""The memo's bound in memoised places, a fallback marker counting one. Listed places are
interned, so an entry costs a pointer a place: about 16 MB at the bound."""

CHECKED_MAX_PLACES: Final = 200_000
"""The most places whose node check one generation stamp key and graph backend keep. Past it
their answers are dropped and later checks read again. A place's answer costs about 40 bytes
over its interned dcid, so about 8 MB at the bound; a cold batch of 50 variables on dev
checks about 6,000 places."""

CHECKED_MAX_SOURCES: Final = 4
"""The most generation stamp keys and graph backends whose place answers the process keeps,
least recently used first out."""

_SUBJECT_ROLE: Final = "observationAbout"
_NODE_PROBE: Final = ("typeOf",)
"""The arc the place check reads. Every place node carries one."""
_SERVER_ERROR: Final = 500
_GATEWAY_STATUSES: Final = frozenset({502, 503, 504})
"""Server statuses a later read can answer differently, so their fallback is not memoised."""
_READ_FAILURES: Final = (SdmxClientError, GraphReadError, ValueError)
"""Errors a failed availability read raises besides any carrying `upstream_status`: the SDMX
client's, a graph client's, and a malformed body's `ValueError`."""


class DefaultScopeUnknownError(GraphReadError):
    """Earth's containment read named no country. The graph places every country under
    Earth, so the read failed; taken as "no country", it would serve Earth's worldwide total
    in place of every country. The doors refuse it as a retryable upstream failure."""


class PlaceScopeReadError(GraphReadError):
    """A `StatVar`'s availability read failed in a way the countries fallback does not cover: a
    transport failure, a 4xx status or a malformed response. `upstream_status` is the
    response's status, or `None` when no response arrived, and the reader's error is the
    `__cause__`. The doors refuse it as a retryable upstream failure."""


class PlaceScopeDeadlineError(TimeoutError):
    """The request's deadline ran out before the default place scope of `stat_vars` was read.
    Those statistical variables do not get any scope and the request refuses as a timeout, which both doors answer
    504 `timeout`."""

    def __init__(self, stat_vars: Sequence[str]) -> None:
        super().__init__(
            f"the request's deadline ran out before the default place scope of "
            f"{list(stat_vars)!r} was read"
        )
        self.stat_vars = tuple(stat_vars)


class AvailabilityReader(Protocol):
    """The SDMX `/availability` read: the values of `component` across the observations of
    `variables` that pass `filters`, raising `SdmxCapExceededError` past `max_values`.
    `max_bytes` bounds the body it downloads, raising the same error past it. `deadline` bounds
    the read and `read_seconds` bounds it from when it has its GET slot. Either expiry raises
    `TimeoutError`. A failed read raises an error with the response's `upstream_status`,
    which `read_default_presence` raises as `PlaceScopeReadError`. `dc_sdmx.SdmxClient` and
    Search's SDMX clients satisfy it."""

    def source_key(self) -> str:
        """The backend the reader reads, equal for two readers exactly when they read the same
        backend. The memo keys on it."""
        ...

    def availability_values(
        self,
        *,
        variables: Sequence[str],
        component: str,
        filters: Mapping[str, EntityFilter] | None = None,
        max_values: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
        read_seconds: float | None = None,
    ) -> list[str]: ...


class PresenceReader(Protocol):
    """The graph reads the default scope takes. `dc_graph.GraphClient`,
    `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient` and Search's graph clients satisfy it."""

    def generation_stamp(self) -> GenerationStamp:
        """The stamp the client's caches key on, without I/O."""
        ...

    def source_key(self) -> str:
        """The backends the client reads, equal for two clients exactly when they read the
        same backends. The memo keys on it."""
        ...

    def un_availability(self) -> AvailabilityReader | None:
        """The UN deployment's `/availability`, or `None` when the client reaches no UN
        deployment."""
        ...

    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str], deadline: float | None = None
    ) -> Mapping[str, Mapping[str, tuple[str, ...]] | None]:
        """Each of `dcids` mapped to its arcs, or to `None` when the graph has no node for it.
        A failed read raises `dc_graph.GraphReadError`, and a read `deadline` ends raises
        `dc_graph.GraphDeadlineExceededError`."""
        ...

    def child_places_batch(
        self, parent_dcids: list[str], child_type: str, *, deadline: float | None = None
    ) -> dict[str, list[str]]: ...

    def entities_with_data_by_variable(
        self,
        variable_dcids: list[str],
        entity_dcids: list[str],
        *,
        deadline: float | None = None,
    ) -> dict[str, list[str]]: ...


@dataclass(frozen=True)
class DefaultPlaceScope:
    """A default scope, of one `StatVar` or the union of several, in `scope_places` order.

    `every_place` is true when the places are every place with data, and false when they are
    countries with data, or Earth, because a full list was too large or unavailable. A union
    is every place only when each of its scopes is. `settled` is false for a countries
    fallback this request alone took (`DefaultPresence.unsettled`), which a later request can
    answer differently. It plays no part in equality.
    """

    places: tuple[str, ...]
    every_place: bool
    settled: bool = field(default=True, compare=False)


NO_DEFAULT_SCOPE: Final = DefaultPlaceScope(places=(), every_place=True)
"""The scope of StatVars with data nowhere, and of a request that binds a place."""


@dataclass(frozen=True)
class DefaultPresence:
    """The default scopes of a set of statistical variables.

    `countries` lists Earth's countries as the graph names them, or nothing when no read needed
    them. `scopes` has each `StatVar`'s scope. `unsettled` names the statistical variables whose scope is a
    countries fallback for this request only (rule 4 of the module docstring), which a later request
    can answer differently. `cold_read` names the probed statistical variables whose availability read this
    presence's request waited for off the settle pool, started or joined, which `cold_reads` counts
    against `MAX_COLD_READS_PER_REQUEST`. `unsettled_keys` has the memo key each of `unsettled`
    was read under, which `current_scope` looks up, and plays no part in equality. `probed`
    names the statistical variables a call read as probes, outside its `consulted`, and plays no part in
    equality either.
    """

    countries: tuple[str, ...]
    scopes: Mapping[str, DefaultPlaceScope]
    unsettled: frozenset[str] = field(default_factory=frozenset)
    cold_read: frozenset[str] = field(default_factory=frozenset)
    unsettled_keys: Mapping[str, _MemoKey] = field(default_factory=dict, compare=False, repr=False)
    probed: frozenset[str] = field(default_factory=frozenset, compare=False, repr=False)

    @property
    def cold_reads(self) -> int:
        """The probe reads this presence's request waited for off the settle pool."""
        return len(self.cold_read)

    def scope(self, stat_var: str) -> DefaultPlaceScope:
        """The default scope of `stat_var`, not `settled` when it is in `unsettled`. A `StatVar`
        the read did not cover raises `AssertionError`."""
        scope = self.scopes.get(stat_var)
        if scope is None:
            raise AssertionError(f"no default-scope presence was read for {stat_var!r}")
        return replace(scope, settled=False) if stat_var in self.unsettled else scope

    def current_scope(self, stat_var: str) -> DefaultPlaceScope:
        """`scope(stat_var)`, settled when the memo has the settled scope of `stat_var`
        under the key this presence read it with and that scope equals the one here. An
        unsettled scope is a countries fallback. A read that has since settled to a definite
        fallback (`_Fallback.DEFINITE`) settles it with no comparison: under the same memo
        key, so the same generation stamp, backends and source scope, its countries scope is
        the same `entities_with_data_by_variable` read over the same countries that gave the
        scope here. A settled list of places differs from it."""
        scope = self.scope(stat_var)
        if scope.settled or (key := self.unsettled_keys.get(stat_var)) is None:
            return scope
        with _lock:
            memoised = _memo.get(key)
        if memoised is _Fallback.DEFINITE or memoised == scope:
            return replace(scope, settled=True)
        return scope

    def facet_entities(self, stat_vars: Iterable[str]) -> list[str]:
        """The union of the scopes of `stat_vars`, in `scope_places` order. One facet read at
        these places covers every member's scope."""
        return list(self.union_scope(stat_vars).places)

    def union_scope(self, stat_vars: Iterable[str]) -> DefaultPlaceScope:
        """The places a set of statistical variables covers when each is served at its scope, every
        place only when each scope is, and settled only when each scope is."""
        return union_of_scopes(self.scope(stat_var) for stat_var in dict.fromkeys(stat_vars))

    def merged(self, other: DefaultPresence) -> DefaultPresence:
        """This presence with the statistical variables `other` covers and this one does not, and with
        `other`'s settled scope for a `StatVar` that remains unsettled here. Both lists name
        Earth's countries, so this one's stands unless it is empty. `cold_read` is the union of
        both sets of statistical variables, so a cold read that `other` inherited from this presence through
        `known` counts once."""
        theirs = frozenset(
            sv
            for sv in other.scopes
            if sv not in self.scopes or (sv in self.unsettled and sv not in other.unsettled)
        )
        source = {**dict.fromkeys(self.scopes, self), **dict.fromkeys(theirs, other)}
        return DefaultPresence(
            countries=self.countries or other.countries,
            scopes={sv: side.scopes[sv] for sv, side in source.items()},
            unsettled=frozenset(sv for sv, side in source.items() if sv in side.unsettled),
            cold_read=self.cold_read | other.cold_read,
            unsettled_keys={
                sv: side.unsettled_keys[sv]
                for sv, side in source.items()
                if sv in side.unsettled_keys
            },
            probed=frozenset(sv for sv, side in source.items() if sv in side.probed),
        )


@dataclass(frozen=True, slots=True)
class _Listed:
    """Availability's every-place list, in `scope_places` order, not yet checked against the
    graph's nodes."""

    places: tuple[str, ...]


class _Fallback(Enum):
    """An availability read that answers with countries. `DEFINITE` is memoised. `TRANSIENT`
    applies only to the current request."""

    DEFINITE = "definite"
    TRANSIENT = "transient"


type _Outcome = _Listed | _Fallback


class _MemoKey(NamedTuple):
    """A memo and flight key. `stamp` leads, as `ttu_from_stamp_key` reads it first.
    `availability` is the `source_key` of the `StatVar`'s availability reader and `graph` the
    graph client's, so readers of different backends never share an entry. `scope` is the
    digest of the bound catalogue's source scope (`Catalogue.scope`, `_scope_digest`), since
    the countries fallback counts only the facets it admits. The default presence
    read (`read_default_presence`) applies no unit filter."""

    stamp: str
    availability: str
    graph: str
    stat_var: str
    scope: str | None


def _scope_digest(scope: frozenset[str] | None) -> str | None:
    """A fixed-size key for `scope`, so a memo entry's key stays small however many
    provenances the scope allows while the memo's budget counts places alone."""
    if scope is None:
        return None
    return hashlib.sha256("\n".join(sorted(scope)).encode()).hexdigest()


type _Memoised = DefaultPlaceScope | _Listed | _Fallback


def _memo_size(value: _Memoised) -> int:
    return 1 if isinstance(value, _Fallback) else max(1, len(value.places))


_lock = threading.Lock()
_memo: TLRUCache[_MemoKey, _Memoised] = TLRUCache(
    maxsize=MEMO_MAX_PLACES, ttu=ttu_from_stamp_key, getsizeof=_memo_size
)
"""Settled scopes, and definite availability outcomes a request has not yet turned into one: a
list awaiting its node check, or `_Fallback.DEFINITE` awaiting its countries. Guarded by
`_lock`."""
_flights: dict[_MemoKey, Future[_Outcome]] = {}
"""Availability reads registered and not finished, one per key. Guarded by `_lock`."""
_on_pool: set[Future[_Outcome]] = set()
"""The flights of `_flights` submitted to `_pool`, at most `SETTLE_THREADS`, so each holds a
settle thread. The rest wait in a lane of `_lanes`. Guarded by `_lock`."""
_waiters: dict[Future[_Outcome], int] = {}
"""The calls waiting on each flight, from when a call queues or joins it until its wait
ends. A flight no call waits on has no entry. Guarded by `_lock`."""
_claims: weakref.WeakKeyDictionary[Future[_Outcome], GetClaim] = weakref.WeakKeyDictionary()
"""The claim of each flight a call has waited on or whose read has started (`_claim_of`),
dropped with the flight."""
_request_waits: contextvars.ContextVar[weakref.WeakSet[Future[_Outcome]] | None] = (
    contextvars.ContextVar("place_scope_request_waits", default=None)
)
"""The reads the current request has waited its window for (`waiting_once`). Guarded by
`_lock`."""
_lanes: deque[deque[_Read]] = deque()
"""The calls' lanes holding reads not yet submitted, in the order free threads take them.
Guarded by `_lock`."""
_pool = ThreadPoolExecutor(max_workers=SETTLE_THREADS, thread_name_prefix="place-scope")
_check_pool = ThreadPoolExecutor(max_workers=AVAILABILITY_WORKERS, thread_name_prefix="place-check")
"""Runs a call's probe node check beside its consulted one (`_check_lists`), at most
`AVAILABILITY_WORKERS` at once. A probe check that starts after its call's window has ended
fails before it reads, and the call stops waiting for one at the window's end."""


class _ChecksKey(NamedTuple):
    """The key of one source's place answers. `stamp` leads, as `ttu_from_stamp_key` reads it
    first, and `graph` is the graph client's `source_key`."""

    stamp: str
    graph: str


@dataclass(slots=True)
class _PlaceChecks:
    """One source's place answers: `held` maps each checked place to whether the graph has a
    node for it, and `reading` each place a check is reading to the future of that read, which
    resolves to the places found among those read. `consulted` has the reads a
    consulted batch owns."""

    held: dict[str, bool] = field(default_factory=dict)
    reading: dict[str, Future[frozenset[str]]] = field(default_factory=dict)
    consulted: set[Future[frozenset[str]]] = field(default_factory=set)


_checks: TLRUCache[_ChecksKey, _PlaceChecks] = TLRUCache(
    maxsize=CHECKED_MAX_SOURCES, ttu=ttu_from_stamp_key
)
"""Place answers by source. Guarded by `_lock`."""


def clear_memo() -> None:
    """Drop every memoised scope and place answer. A generation provider calls it on a token or
    catalogue change (`GenerationProvider.register`). Reads still running memoise under their
    previous key."""
    with _lock:
        _memo.clear()
        _checks.clear()


def memo_stats() -> Mapping[str, int]:
    """The memo's entries and places, and the availability reads in flight."""
    with _lock:
        return {"entries": len(_memo), "places": int(_memo.currsize), "in_flight": len(_flights)}


def read_default_presence(
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: DefaultPresence | None = None,
    deadline: float | None = None,
    settle: bool = False,
) -> DefaultPresence:
    """The default scopes of `consulted` and `stat_vars` by the module's rule, added to
    `known`.

    `consulted` names the statistical variables whose scopes decide the caller's answer, and the rest of
    `stat_vars` are the statistical variables it probes. The presence covers both, and a `StatVar` in both is
    consulted. Every caller names its consulted statistical variables, empty when its answer rests on none,
    so a call that passes many statistical variables probes them under the per-request cap unless it says
    its answer reads each. The call waits `EVERY_PLACE_SECONDS` for every
    consulted `StatVar`'s read, outside `MAX_COLD_READS_PER_REQUEST`, and for probe reads up to
    the cap, in the order given. Consulted reads lead the call's lane.

    `availability` reads our mixer's `/availability`. A UN variable reads the one
    `graph.un_availability()` returns, and a graph that reaches none raises
    `MaterialisationUsageError` before any read. statistical variables `known` covers are not read again,
    and `known.cold_reads` counts towards `MAX_COLD_READS_PER_REQUEST`. With nothing to read it
    does not make any request, and an empty `stat_vars` without `known` returns an empty presence.
    Earth's countries come from `known.countries`, else from one `earth_countries` read when a
    `StatVar` falls back. A listing naming none raises `DefaultScopeUnknownError`. `deadline`,
    the request's, bounds every wait and graph read, and one it ends raises
    `PlaceScopeDeadlineError`. A failed availability read the countries fallback does not cover
    raises `PlaceScopeReadError` for a consulted `StatVar`, or any `StatVar` with `settle`, and
    leaves a probe unsettled. Any other error propagates. With `settle`, it waits for every
    `StatVar`'s read to end, past `EVERY_PLACE_SECONDS` and the per-request cap.

    Every read bypasses the bound catalogue's unit restriction (`dfo_data_tools.indexes.binding.catalogue.unit_lifted_reads`),
    so the countries fallback counts every unit, as a Datasets mint's scope does, and a
    Search answer limited to a unit covers the places its mint covers.
    """
    with unit_lifted_reads():
        return _read_default_presence(
            graph=graph,
            availability=availability,
            stat_vars=stat_vars,
            consulted=consulted,
            known=known,
            deadline=deadline,
            settle=settle,
        )


def _read_default_presence(
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    stat_vars: Iterable[str],
    consulted: Iterable[str],
    known: DefaultPresence | None,
    deadline: float | None,
    settle: bool,
) -> DefaultPresence:
    """`read_default_presence`'s read, under the catalogue it binds."""
    stat_vars = list(stat_vars)
    deciding = dict.fromkeys(consulted)
    waited_before = _request_waits.get()
    # A consulted `StatVar` the request has as a countries fallback is read again, unless the
    # request already waited its window for the read, which still runs.
    with _lock:
        missing = [
            sv
            for sv in dict.fromkeys([*deciding, *stat_vars])
            if known is None
            or sv not in known.scopes
            or (
                sv in deciding
                and sv in known.unsettled
                and not _waited_out(known.unsettled_keys.get(sv), waited_before)
            )
        ]
    if not missing:
        return known if known is not None else DefaultPresence(countries=(), scopes={})
    readers = {sv: _un_reader(sv, graph) if is_un_dcid(sv) else availability for sv in missing}
    if _past(deadline):
        raise PlaceScopeDeadlineError(missing)
    stamp_key = graph.generation_stamp().key
    graph_source = graph.source_key()
    source_scope = _scope_digest(current_source_scope())
    keys = {
        sv: _MemoKey(stamp_key, reader.source_key(), graph_source, sv, source_scope)
        for sv, reader in readers.items()
    }
    cold_read = set(known.cold_read) if known is not None else set()
    context = detached_context()

    settled: dict[str, DefaultPlaceScope] = {}
    outcomes: dict[str, _Outcome] = {}
    waiting: dict[str, Future[_Outcome]] = {}
    lane: deque[_Read] = deque()
    unawaited: deque[_Read] = deque()
    capped = 0
    with _lock:
        backlog = _backlog()
        for sv in missing:
            key = keys[sv]
            memoised = _memo.get(key)
            flight = _flights.get(key)
            # A read off the pool takes a settle thread for this call, so a probe counts it.
            costs = flight is None or flight not in _on_pool
            waits = settle or sv in deciding or len(cold_read) < MAX_COLD_READS_PER_REQUEST
            if isinstance(memoised, DefaultPlaceScope):
                settled[sv] = memoised
            elif memoised is not None:
                outcomes[sv] = memoised
            elif not settle and waited_before is not None and flight in waited_before:
                outcomes[sv] = _Fallback.TRANSIENT
            elif not costs or waits:
                if flight is None:
                    flight = _register(key)
                waiting[sv] = flight
                if costs:
                    lane.append(_Read(key, readers[sv], flight, context))
                    if sv not in deciding:
                        cold_read.add(sv)
            else:
                capped += 1
                if flight is None and backlog < MAX_QUEUED_SETTLES:
                    unawaited.append(_Read(key, readers[sv], _register(key), context))
                    backlog += 1
                outcomes[sv] = _Fallback.TRANSIENT
        for flight in waiting.values():
            _join_wait(flight)
        # The reads the call waits for lead its lane, so `_dispatch` meets a read no call
        # waits for only once the lane has no other.
        lane.extend(unawaited)
        if lane:
            _lanes.appendleft(lane)
    if capped:
        logger.debug(
            "The per-request cap of %d probe reads is spent: %d StatVars take their countries "
            "for this request, which has waited for %d probe reads",
            MAX_COLD_READS_PER_REQUEST,
            capped,
            len(cold_read),
        )
    window = SETTLE_DEADLINE_SECONDS if settle else EVERY_PLACE_SECONDS
    try:
        _dispatch()
        outcomes |= _await(
            waiting,
            window=window,
            deadline=deadline,
            probes=() if settle else frozenset(waiting).difference(deciding),
        )
    finally:
        _leave({keys[sv]: flight for sv, flight in waiting.items()})
    if waited_before is not None:
        with _lock:
            waited_before.update(flight for flight in waiting.values() if not flight.done())
    listed = {sv: out.places for sv, out in outcomes.items() if isinstance(out, _Listed)}
    checked = _check_lists(
        listed,
        consulted=deciding,
        tolerant=not settle,
        graph=graph,
        key=_ChecksKey(stamp_key, graph_source),
        deadline=deadline,
    )
    for sv, places in listed.items():
        if (known_places := checked[sv]) is None:
            outcomes[sv] = _Fallback.TRANSIENT
            continue
        settled[sv] = DefaultPlaceScope(
            places=tuple(place for place in places if place in known_places),
            every_place=True,
        )
        _memoise(keys[sv], settled[sv])

    fallback = [sv for sv in missing if isinstance(outcomes.get(sv), _Fallback)]
    countries = known.countries if known is not None else ()
    if fallback:
        countries = countries or _countries(graph, stat_vars=fallback, deadline=deadline)
        for sv, scope in _countries_scopes(fallback, countries, graph, deadline=deadline).items():
            settled[sv] = scope
            if outcomes[sv] is _Fallback.DEFINITE:
                _memoise(keys[sv], scope)

    unsettled = frozenset(sv for sv in fallback if outcomes[sv] is _Fallback.TRANSIENT)
    read = frozenset(missing)
    earlier = known if known is not None else DefaultPresence(countries=(), scopes={})
    return DefaultPresence(
        countries=countries,
        scopes={**earlier.scopes, **settled},
        unsettled=(earlier.unsettled - read) | unsettled,
        cold_read=frozenset(cold_read),
        unsettled_keys={
            **{sv: key for sv, key in earlier.unsettled_keys.items() if sv not in read},
            **{sv: keys[sv] for sv in unsettled},
        },
        probed=(earlier.probed - read) | frozenset(sv for sv in missing if sv not in deciding),
    )


def earth_countries(graph: PresenceReader, *, deadline: float | None = None) -> tuple[str, ...]:
    """Earth's countries as the graph names them, from one read. None raises
    `DefaultScopeUnknownError`."""
    countries = tuple(
        graph.child_places_batch(
            [DEFAULT_SCOPE_PARENT], DEFAULT_SCOPE_CHILD_TYPE, deadline=deadline
        ).get(DEFAULT_SCOPE_PARENT, [])
    )
    if not countries:
        raise DefaultScopeUnknownError(
            f"the containment read of {DEFAULT_SCOPE_PARENT!r} named no "
            f"{DEFAULT_SCOPE_CHILD_TYPE!r}, so the default place scope is unknown"
        )
    return countries


def default_place_scope(
    stat_var: str,
    *,
    graph: PresenceReader,
    availability: AvailabilityReader,
    deadline: float | None = None,
    settle: bool = False,
) -> DefaultPlaceScope:
    """The default scope of `stat_var` (`read_default_presence`)."""
    return read_default_presence(
        graph=graph,
        availability=availability,
        stat_vars=[stat_var],
        consulted=[stat_var],
        deadline=deadline,
        settle=settle,
    ).scope(stat_var)


def scope_places(places: Iterable[str]) -> tuple[str, ...]:
    """`places` in the one order a default scope states them in, on every door: every place
    but Earth by dcid, then Earth. Search's scope, its facet reads and the mint's group scope
    all order their places here."""
    distinct = set(places)
    earth = (DEFAULT_SCOPE_PARENT,) if DEFAULT_SCOPE_PARENT in distinct else ()
    return (*sorted(distinct - {DEFAULT_SCOPE_PARENT}), *earth)


def scope_of_places(places: Iterable[str], *, every_place: bool) -> DefaultPlaceScope:
    """The default scope whose places are `places`, in `scope_places` order. An empty scope keeps
    `every_place`, so an empty countries fallback reads as a fallback."""
    return DefaultPlaceScope(places=scope_places(places), every_place=every_place)


def union_of_scopes(scopes: Iterable[DefaultPlaceScope]) -> DefaultPlaceScope:
    """The places `scopes` cover together, in `scope_places` order, every place only when each
    scope is, and settled only when each scope is."""
    scopes = list(scopes)
    union = scope_of_places(
        (place for scope in scopes for place in scope.places),
        every_place=all(scope.every_place for scope in scopes),
    )
    return replace(union, settled=all(scope.settled for scope in scopes))


def is_worldwide(places: Sequence[str]) -> bool:
    """Whether a scope is Earth's worldwide total alone."""
    return tuple(places) == (DEFAULT_SCOPE_PARENT,)


class _Read(NamedTuple):
    """A registered flight, the read that resolves it, and the queuing call's context, which
    the read runs in whichever thread submits it."""

    key: _MemoKey
    reader: AvailabilityReader
    flight: Future[_Outcome]
    context: contextvars.Context


def _dispatch() -> None:
    """Submit lane reads while a settle thread is free, one read from each lane in turn: a lane that
    gave a read goes to the back of `_lanes`, and a new lane enters at the front, so it takes
    the next free thread. Runs when a call queues its lane and when a submitted read ends. A
    lane entry is taken only while its flight is still the key's registered flight, unfinished
    and off the pool. `_end_flight` removes it from `_flights` under `_lock` before it resolves,
    so a read cancelled while it waited, or one another lane with the same flight already ran
    or is running, is skipped. `_next_read` decides which reads may take a thread. A lane whose
    next read may not waits at the back of `_lanes`. Runs too when a call's wait ends, as a
    running read that loses its last waiter frees capacity for reads a call waits for. A read
    that ends at its submission, failed or run inline, frees its thread at once, so the loop
    goes on rather than nest."""
    while True:
        with _lock:
            read = _next_read()
            if read is None:
                return
            _on_pool.add(read.flight)
        _submit(read)
        if not read.flight.done():
            read.flight.add_done_callback(lambda _: _dispatch())


def _next_read() -> _Read | None:
    """The next lane read `_dispatch` submits, taken off its lane, or `None` when no settle
    thread is free or no lane has a read it may take. Visits each lane once. The caller
    has `_lock`.

    Running reads count by whether a call waits on them now. A read no call waits on starts
    only while fewer than `AVAILABILITY_WORKERS - AWAITED_RESERVE` running reads have no
    waiter and fewer than `AVAILABILITY_WORKERS` run. A read a call waits on starts while
    fewer than `AVAILABILITY_WORKERS`, or fewer than `AWAITED_RESERVE` beyond the running reads
    with no waiter, run, up to `SETTLE_THREADS`."""
    running = len(_on_pool)
    unawaited = sum(1 for flight in _on_pool if flight not in _waiters)
    awaited_open = running < min(
        SETTLE_THREADS, max(AVAILABILITY_WORKERS, unawaited + AWAITED_RESERVE)
    )
    if not awaited_open:
        return None
    unawaited_open = (
        running < AVAILABILITY_WORKERS and unawaited < AVAILABILITY_WORKERS - AWAITED_RESERVE
    )
    for _ in range(len(_lanes)):
        lane = _lanes.popleft()
        read = None
        while lane and read is None:
            candidate = lane[0]
            flight = candidate.flight
            if _flights.get(candidate.key) is not flight or flight.done() or flight in _on_pool:
                lane.popleft()
            elif flight in _waiters or unawaited_open:
                read = lane.popleft()
            else:
                break
        if lane:
            _lanes.append(lane)
        if read is not None:
            return read
    return None


def _backlog() -> int:
    """The queued reads no call waits on, which `MAX_QUEUED_SETTLES` bounds. The caller has
    `_lock`."""
    return sum(
        1 for flight in _flights.values() if flight not in _on_pool and flight not in _waiters
    )


def _leave(waited: Mapping[_MemoKey, Future[_Outcome]]) -> None:
    """End a call's wait on the flights of `waited`, in the order it queued them. A flight it
    was the last call waiting on is not waited for when a thread frees, and counts, while it
    runs, against the reads no call waits for (`_next_read`), so the call dispatches again.
    While more queued reads than `MAX_QUEUED_SETTLES` have no waiter, the call's such reads are
    dropped, last queued first. Each leaves `_flights` and resolves `TRANSIENT`, unmemoised,
    and its lane entries are skipped."""
    dropped: list[Future[_Outcome]] = []
    with _lock:
        for flight in waited.values():
            _end_wait(flight)
        excess = _backlog() - MAX_QUEUED_SETTLES
        for key, flight in reversed(list(waited.items())):
            if excess <= 0:
                break
            if _flights.get(key) is flight and flight not in _on_pool and flight not in _waiters:
                del _flights[key]
                dropped.append(flight)
                excess -= 1
    if dropped:
        logger.debug("Dropped %d queued availability reads no call waits for", len(dropped))
    for flight in dropped:
        with contextlib.suppress(InvalidStateError):
            flight.set_result(_Fallback.TRANSIENT)
    _dispatch()


def _register(key: _MemoKey) -> Future[_Outcome]:
    """A new single flight for `key`, which `_submit` starts. The caller has `_lock`. A
    flight leaves `_flights` on every end: resolved by `_settle`, failed to submit, its pool
    task cancelled, or itself cancelled."""
    flight: Future[_Outcome] = Future()
    flight.add_done_callback(lambda done: _on_cancel(key, done) if done.cancelled() else None)
    _flights[key] = flight
    return flight


def _on_cancel(key: _MemoKey, flight: Future[_Outcome]) -> None:
    """End a cancelled flight. `Future.cancel` alone leaves `concurrent.futures.wait` blind to
    the cancellation until its timeout, so notify its waiters first."""
    flight.set_running_or_notify_cancel()
    _end_flight(key, flight)


def _submit(read: _Read) -> None:
    """Submit `read` to `_pool` in a copy of its context, as reads of one lane run at once,
    under a deadline `SETTLE_DEADLINE_SECONDS` from now. The caller does not have `_lock`, so
    an executor that runs the read inline cannot deadlock on it. A failed submission ends the
    flight with its error, and a pool task cancelled before it runs, as a pool shutdown cancels
    queued tasks, cancels the flight."""
    key, reader, flight, context = read
    deadline = time.monotonic() + SETTLE_DEADLINE_SECONDS
    try:
        task = _pool.submit(context.copy().run, _settle, key, reader, flight, deadline=deadline)
    except BaseException as exc:
        _end_flight(key, flight)
        with contextlib.suppress(InvalidStateError):
            flight.set_exception(exc)
        return
    task.add_done_callback(lambda done: flight.cancel() if done.cancelled() else None)


def _settle(
    key: _MemoKey, reader: AvailabilityReader, flight: Future[_Outcome], *, deadline: float
) -> None:
    """One `StatVar`'s unfiltered availability read under `deadline`, memoised under `key` when
    definite, resolving `flight`. The flight ends before it resolves, so a later request finds
    the memo or no flight. `flight` resolves outside `_lock`, so its waiters' callbacks never
    run under it. A read that ends in an error logs it once, whether or not a request still
    waits for it."""
    try:
        with _lock:
            claim = _claim_of(flight)
        with claiming(claim):
            outcome = _every_place(key.stat_var, reader, deadline=deadline)
    except BaseException as exc:
        if isinstance(exc, Exception):
            logger.warning(
                "The availability read of %r under stamp %r ended in an error: %s",
                key.stat_var,
                key.stamp,
                exc,
            )
        _end_flight(key, flight)
        with contextlib.suppress(InvalidStateError):
            flight.set_exception(exc)
        return
    _end_flight(key, flight, outcome=outcome)
    # A flight cancelled while its read ran stays cancelled. The outcome is memoised above.
    with contextlib.suppress(InvalidStateError):
        flight.set_result(outcome)


@contextlib.contextmanager
def waiting_once() -> Generator[None]:
    """Bind a record of the reads one request has waited its window for, or keep the one bound,
    so a request waits `EVERY_PLACE_SECONDS` for each read at most once. While a read the
    record has still runs, a later call of the request takes that `StatVar`'s countries for the
    request without waiting or rereading a consulted scope in `known` while the read is unsettled.
    The request uses the memo for a completed read and waits for a new one. Search
    binds one for each request (`core.resolve_events`) and keeps it for each part it resolves.
    A call outside any record waits for each read it joins."""
    if _request_waits.get() is not None:
        yield
        return
    token = _request_waits.set(weakref.WeakSet())
    try:
        yield
    finally:
        _request_waits.reset(token)


def _waited_out(key: _MemoKey | None, waited: weakref.WeakSet[Future[_Outcome]] | None) -> bool:
    """Whether the read of `key` still runs and the request has waited its window for it. The
    caller has `_lock`."""
    return (
        key is not None
        and waited is not None
        and (flight := _flights.get(key)) is not None
        and flight in waited
    )


def _join_wait(flight: Future[_Outcome]) -> None:
    """Count one more call waiting on `flight`. The caller has `_lock`."""
    _waiters[flight] = _waiters.get(flight, 0) + 1
    _claim_of(flight).waited = True


def _end_wait(flight: Future[_Outcome]) -> None:
    """Count one call fewer waiting on `flight`. The caller has `_lock`."""
    if (count := _waiters.get(flight, 0) - 1) > 0:
        _waiters[flight] = count
        return
    _waiters.pop(flight, None)
    _claim_of(flight).waited = False


def _claim_of(flight: Future[_Outcome]) -> GetClaim:
    """The claim `flight`'s GETs run under (`dc_sdmx.GetClaim`), its `waited` flag set by
    `_join_wait` and `_end_wait` under `_lock`, so a GET slot's admission reads it under no
    lock of this module's."""
    claim = _claims.get(flight)
    if claim is None:
        claim = _claims[flight] = GetClaim()
    return claim


def _end_flight(
    key: _MemoKey, flight: Future[_Outcome], *, outcome: _Outcome | None = None
) -> None:
    """Remove `flight` from `_flights` and `_on_pool` and memoise its definite `outcome`, under
    `_lock`."""
    with _lock:
        _on_pool.discard(flight)
        if _flights.get(key) is flight:
            del _flights[key]
        if outcome is not None and outcome is not _Fallback.TRANSIENT and key not in _memo:
            _memo[key] = outcome


def _every_place(stat_var: str, reader: AvailabilityReader, *, deadline: float) -> _Outcome:
    """The unfiltered read under the caps, `SETTLE_SECONDS` and `deadline`. A cap or a server
    error answers `DEFINITE`. A gateway status, either time bound, or a `deadline` already past
    before the read answers `TRANSIENT`, as does a GET refused because no call waits on the read
    (`ClaimRefusedError`). Each fallback logs a warning. Any other read failure,
    an error with `upstream_status` or one of `_READ_FAILURES`, raises
    `PlaceScopeReadError`. Any other error is a defect and propagates as itself."""
    if _past(deadline):
        return _fallback(
            stat_var, _Fallback.TRANSIENT, "its settle deadline passed before the read"
        )
    try:
        places = reader.availability_values(
            variables=[stat_var],
            component=_SUBJECT_ROLE,
            max_values=MAX_EVERY_PLACE,
            max_bytes=MAX_EVERY_PLACE_BYTES,
            deadline=deadline,
            read_seconds=SETTLE_SECONDS,
        )
    except SdmxCapExceededError as exc:
        return _fallback(stat_var, _Fallback.DEFINITE, f"the read passed a cap: {exc}")
    except ClaimRefusedError as exc:
        return _fallback(stat_var, _Fallback.TRANSIENT, f"its callers left mid-read: {exc}")
    except TimeoutError as exc:
        return _fallback(stat_var, _Fallback.TRANSIENT, f"the read ran past a time bound: {exc}")
    except Exception as exc:
        if not hasattr(exc, "upstream_status") and not isinstance(exc, _READ_FAILURES):
            raise
        status = getattr(exc, "upstream_status", None)
        if not isinstance(status, int) or status < _SERVER_ERROR:
            raise PlaceScopeReadError(
                f"the availability read of {stat_var!r} failed: {exc}",
                upstream_status=status if isinstance(status, int) else None,
            ) from exc
        outcome = _Fallback.TRANSIENT if status in _GATEWAY_STATUSES else _Fallback.DEFINITE
        return _fallback(stat_var, outcome, f"the read failed with HTTP {status}: {exc}")
    return _Listed(tuple(sys.intern(place) for place in scope_places(places)))


def _fallback(stat_var: str, outcome: _Fallback, cause: str) -> _Fallback:
    """`outcome`, logged with `stat_var` and its `cause`."""
    logger.warning(
        "The default place scope of %r falls back to its countries (%s): %s",
        stat_var,
        outcome.value,
        cause,
    )
    return outcome


def _await(
    waiting: Mapping[str, Future[_Outcome]],
    *,
    window: float,
    deadline: float | None,
    probes: Collection[str],
) -> dict[str, _Outcome]:
    """The outcome of each read in `waiting` that ends within `window` seconds, else
    `TRANSIENT`. A wait the request's `deadline` ends first raises `PlaceScopeDeadlineError`
    for the reads still running of statistical variables outside `probes`. A probe still running answers
    `TRANSIENT`. A read's error propagates, except a failed read (`PlaceScopeReadError`) of
    a `StatVar` in `probes`, which answers `TRANSIENT`; `_settle` has logged it."""
    if not waiting:
        return {}
    cut_by_deadline = False
    if deadline is not None:
        remaining = max(0.0, deadline - time.monotonic())
        cut_by_deadline = remaining <= window
        window = min(window, remaining)
    done, running = wait(waiting.values(), timeout=window)
    if cut_by_deadline and (
        cut := [sv for sv, flight in waiting.items() if flight in running and sv not in probes]
    ):
        raise PlaceScopeDeadlineError(cut)
    return {
        sv: _Fallback.TRANSIENT
        if flight not in done
        or flight.cancelled()
        or (sv in probes and isinstance(flight.exception(), PlaceScopeReadError))
        else flight.result()
        for sv, flight in waiting.items()
    }


def _check_lists(
    listed: Mapping[str, Sequence[str]],
    *,
    consulted: Collection[str],
    tolerant: bool,
    graph: PresenceReader,
    key: _ChecksKey,
    deadline: float | None,
) -> dict[str, frozenset[str] | None]:
    """The places each list of `listed` has that the graph has a node for, `None` for a
    list whose node check failed or ran past its window (`_graph_places`). The lists of the
    statistical variables in `consulted` are checked in one batch, and the places only the rest list in
    another, on `_check_pool`, at once and under one `PLACE_CHECK_SECONDS` window. A probe
    takes a place both batches list from the consulted batch, so the consulted batch never
    waits on the probe batch. The call waits for the probe batch until the window ends, then
    cancels it. A probe batch that runs past the window leaves its lists unchecked, logs one
    warning, and leaves the consulted lists as their batch checked them. A probe list with a
    place of a failed consulted batch fails too. A request deadline the consulted batch meets
    raises `PlaceScopeDeadlineError`. With `tolerant`, a call that does not settle, a probe
    batch that fails on a graph read (`GraphReadError`) or meets
    the request's deadline beside a consulted batch is taken as one past the window, and a
    check of probe lists alone takes a graph read failure the same way. Without `tolerant`,
    either batch's failure propagates, and any other error propagates in every case."""
    deciding = {sv: places for sv, places in listed.items() if sv in consulted}
    probes = {sv: places for sv, places in listed.items() if sv not in consulted}
    window = time.monotonic() + PLACE_CHECK_SECONDS
    if not deciding or not probes:
        try:
            known = _graph_places(
                listed,
                graph=graph,
                key=key,
                deadline=deadline,
                window=window,
                consulted=bool(deciding),
            )
        except GraphReadError as exc:
            if deciding or not tolerant:
                raise
            places = len({place for places in listed.values() for place in places})
            _check_fallback(listed, places=places, cause=exc)
            known = None
        return dict.fromkeys(listed, known)
    consulted_places = frozenset(place for places in deciding.values() for place in places)
    probe_only = {
        sv: [place for place in places if place not in consulted_places]
        for sv, places in probes.items()
    }

    def check_probes() -> frozenset[str] | None:
        return _graph_places(
            probe_only, graph=graph, key=key, deadline=deadline, window=window, consulted=False
        )

    context = contextvars.copy_context()
    probe_check = _check_pool.submit(lambda: context.run(check_probes))
    try:
        consulted_known = _graph_places(
            deciding, graph=graph, key=key, deadline=deadline, window=window, consulted=True
        )
        probe_known = _probe_outcome(probe_check, probe_only, window=window, tolerant=tolerant)
    finally:
        probe_check.cancel()
    checked: dict[str, frozenset[str] | None] = dict.fromkeys(deciding, consulted_known)
    for sv, places in probes.items():
        if probe_known is None or (
            consulted_known is None and consulted_places.intersection(places)
        ):
            checked[sv] = None
        else:
            checked[sv] = probe_known | (consulted_known or frozenset())
    return checked


def _probe_outcome(
    probe_check: Future[frozenset[str] | None],
    probe_only: Mapping[str, Sequence[str]],
    *,
    window: float,
    tolerant: bool,
) -> frozenset[str] | None:
    """The places `probe_check` found, waited on until `window` ends. A check still running then
    gives `None` and logs one warning naming the statistical variables of `probe_only`. A check that gave
    `None` has already logged its warning. With `tolerant`, a check that failed on a graph read
    (`GraphReadError`) or met the request's deadline gives `None` the same way. Any other
    error, and any error without `tolerant`, propagates."""
    try:
        return probe_check.result(timeout=max(0.0, window - time.monotonic()))
    except Exception as exc:
        # The check's error is the one its future contains. Any other is the wait's timeout.
        own = probe_check.done() and not probe_check.cancelled() and probe_check.exception() is exc
        if not own:
            cause: Exception = GraphDeadlineExceededError(
                "the probe node check ran past its window"
            )
        elif tolerant and isinstance(exc, GraphReadError | PlaceScopeDeadlineError):
            cause = exc
        else:
            raise
    places = len({place for places in probe_only.values() for place in places})
    _check_fallback(probe_only, places=places, cause=cause)
    return None


def _graph_places(
    listed: Mapping[str, Sequence[str]],
    *,
    graph: PresenceReader,
    key: _ChecksKey,
    deadline: float | None,
    window: float,
    consulted: bool,
) -> frozenset[str] | None:
    """The places of `listed` the graph has a node for: the answers memoised under `key`, the
    reads of the places another check is reading, and one batched `typeOf` read of the rest, waited
    on until `window`, a `PLACE_CHECK_SECONDS` window, under the request's `deadline`. A read this
    check waited on that its check's deadline ended leaves its places to this check, which
    claims and reads them once under its bound (`_check_places`). `None` when a read this check
    reads or waits on runs past that window or fails with an HTTP status of 500 or more, which logs
    a warning naming the statistical variables of `listed`. A wait or read the request's deadline ends raises
    `PlaceScopeDeadlineError`. Any other error propagates. A check that starts after `window`
    has ended reads nothing and gives `None`. `consulted` marks the check as a consulted
    batch's, which reads itself a place a probe batch is reading (`_claim_places`)."""
    distinct = list(dict.fromkeys(place for places in listed.values() for place in places))
    if not distinct:
        return frozenset()
    if _past(deadline):
        raise PlaceScopeDeadlineError(list(listed))
    if _past(window):
        cause = GraphDeadlineExceededError("the node check's window ended before it started")
        _check_fallback(listed, places=len(distinct), cause=cause)
        return None
    bound = window if deadline is None else min(window, deadline)
    try:
        held, expired = _check_places(key, distinct, graph=graph, bound=bound, consulted=consulted)
        if expired:
            # Another check's deadline ended the read of `expired`. This check's bound may not.
            if _past(bound):
                raise expired[0]
            again, expired_again = _check_places(
                key, expired[1], graph=graph, bound=bound, consulted=consulted
            )
            if expired_again:
                raise expired_again[0]
            held |= again
    except GraphDeadlineExceededError as exc:
        if _past(deadline):
            raise PlaceScopeDeadlineError(list(listed)) from exc
        _check_fallback(listed, places=len(distinct), cause=exc)
        return None
    except GraphReadError as exc:
        if not isinstance(exc.upstream_status, int) or exc.upstream_status < _SERVER_ERROR:
            raise
        _check_fallback(listed, places=len(distinct), cause=exc)
        return None
    return frozenset(place for place in distinct if place in held)


type _Expired = tuple[GraphDeadlineExceededError, list[str]]


def _check_places(
    key: _ChecksKey,
    places: Sequence[str],
    *,
    graph: PresenceReader,
    bound: float,
    consulted: bool,
) -> tuple[set[str], _Expired | None]:
    """The places found among `places`, from the answers memoised under `key`, the reads
    another check has in flight, waited on until `bound`, and one read of the rest bounded by
    `bound`, and the places whose waited read its owner's deadline ended with that error. A
    wait `bound` ends raises `GraphDeadlineExceededError`, and any other failed read its
    error."""
    held, waiting, unread = _claim_places(key, places, consulted=consulted)
    if unread is not None:
        held |= _read_places(key, unread, graph=graph, deadline=bound)
    if not waiting:
        return held, None
    _done, running = wait(waiting, timeout=max(0.0, bound - time.monotonic()))
    if running:
        raise GraphDeadlineExceededError(
            "the node check of places another check is reading ran past its window"
        )
    expired: list[str] = []
    error: GraphDeadlineExceededError | None = None
    for read, its_places in waiting.items():
        try:
            held |= read.result()
        except GraphDeadlineExceededError as exc:
            error = exc
            expired.extend(its_places)
    return held, None if error is None else (error, expired)


type _Unread = tuple[list[str], Future[frozenset[str]]]


def _claim_places(
    key: _ChecksKey, places: Sequence[str], *, consulted: bool
) -> tuple[set[str], dict[Future[frozenset[str]], list[str]], _Unread | None]:
    """The places found among `places` an earlier check answered, each read another check has
    in flight with the places of `places` it reads, and the places no check answers with the
    future this caller's read resolves, registered as their read. A `consulted` caller waits
    only on reads a consulted batch owns: it claims a place a probe batch is reading and reads
    it itself, so a slow or failing probe read cannot unsettle it."""
    held: set[str] = set()
    waiting: dict[Future[frozenset[str]], list[str]] = {}
    unread: list[str] = []
    with _lock:
        checks = _checks.get(key)
        if checks is None:
            checks = _checks[key] = _PlaceChecks()
        for place in places:
            answer = checks.held.get(place)
            if answer is not None:
                if answer:
                    held.add(place)
            elif (read := checks.reading.get(place)) is not None and (
                not consulted or read in checks.consulted
            ):
                waiting.setdefault(read, []).append(place)
            else:
                unread.append(place)
        if not unread:
            return held, waiting, None
        own: Future[frozenset[str]] = Future()
        own.set_running_or_notify_cancel()
        checks.reading.update(dict.fromkeys(unread, own))
        if consulted:
            checks.consulted.add(own)
    return held, waiting, (unread, own)


def _read_places(
    key: _ChecksKey, unread: _Unread, *, graph: PresenceReader, deadline: float
) -> frozenset[str]:
    """The places found in `unread`, from one `typeOf` read bounded by `deadline`.
    The answers are memoised under `key` and resolve `unread`'s future, and a failed read
    fails it, so a check waiting on it falls back as this one does."""
    places, own = unread
    try:
        arcs = graph.node_arcs_many(places, properties=_NODE_PROBE, deadline=deadline)
    except BaseException as exc:
        _settle_places(key, places, own, answers={})
        own.set_exception(exc)
        raise
    answers = {place: arcs.get(place) is not None for place in places}
    _settle_places(key, places, own, answers=answers)
    held = frozenset(place for place, is_held in answers.items() if is_held)
    own.set_result(held)
    return held


def _settle_places(
    key: _ChecksKey,
    places: Sequence[str],
    own: Future[frozenset[str]],
    *,
    answers: Mapping[str, bool],
) -> None:
    """Unregister `own` as the read of `places` and memoise `answers` under `key`, dropping the
    source's answers first when they would pass `CHECKED_MAX_PLACES`. A source the cache has
    dropped meanwhile keeps nothing."""
    with _lock:
        checks = _checks.get(key)
        if checks is None:
            return
        for place in places:
            if checks.reading.get(place) is own:
                del checks.reading[place]
        checks.consulted.discard(own)
        if len(checks.held) + len(answers) > CHECKED_MAX_PLACES:
            checks.held.clear()
        checks.held.update(answers)


def _check_fallback(listed: Mapping[str, Sequence[str]], *, places: int, cause: Exception) -> None:
    """Log that the node check of `places` places ended in `cause`, so every `StatVar` of
    `listed` takes its countries for this request."""
    logger.warning(
        "The node check of %d places failed, so %r fall back to their countries (transient): %s",
        places,
        list(listed),
        cause,
    )


def _countries(
    graph: PresenceReader, *, stat_vars: Sequence[str], deadline: float | None
) -> tuple[str, ...]:
    """`earth_countries`, with a read the request's deadline ends raising
    `PlaceScopeDeadlineError` for `stat_vars`."""
    try:
        return earth_countries(graph, deadline=deadline)
    except GraphDeadlineExceededError as exc:
        if _past(deadline):
            raise PlaceScopeDeadlineError(stat_vars) from exc
        raise


def _countries_scopes(
    stat_vars: Sequence[str],
    countries: Sequence[str],
    graph: PresenceReader,
    *,
    deadline: float | None,
) -> dict[str, DefaultPlaceScope]:
    """Each of `stat_vars`' countries with admitted data, else Earth when only it has
    data, else nothing, from one presence read over `countries` and Earth."""
    try:
        read = graph.entities_with_data_by_variable(
            list(stat_vars), [*countries, DEFAULT_SCOPE_PARENT], deadline=deadline
        )
    except GraphDeadlineExceededError as exc:
        if _past(deadline):
            raise PlaceScopeDeadlineError(stat_vars) from exc
        raise
    scopes: dict[str, DefaultPlaceScope] = {}
    for sv in stat_vars:
        present = frozenset(read.get(sv, ()))
        places = scope_places(country for country in countries if country in present)
        if not places and DEFAULT_SCOPE_PARENT in present:
            places = (DEFAULT_SCOPE_PARENT,)
        scopes[sv] = DefaultPlaceScope(places=places, every_place=False)
    return scopes


def _memoise(key: _MemoKey, scope: DefaultPlaceScope) -> None:
    with _lock:
        _memo[key] = scope


def _past(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _un_reader(stat_var: str, graph: PresenceReader) -> AvailabilityReader:
    reader = graph.un_availability()
    if reader is None:
        raise MaterialisationUsageError(
            f"the UN System Data Commons variable {stat_var!r} needs a graph client that "
            f"reaches the UN deployment for its default place scope; {type(graph).__name__} "
            "reaches none"
        )
    return reader
