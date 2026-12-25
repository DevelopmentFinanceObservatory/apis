"""Coordinate the two-layer response cache and its part memo.

`CacheScope` sequences lookups, writes, and release for eligible raw-text and parsed
requests. Callers do not re-check its `active` conditions. It looks up layer 1 before
layer 2, preventing a lease-order cycle. `PartMemoScope` serves a `dataset_resubmit`
request's identity entries from the part memo.
"""

from __future__ import annotations

import asyncio
import logging
import zlib
from collections.abc import AsyncGenerator, Callable, Iterable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import Fallbacks
from dfo_apis.search.models.doors.request import (
    ParsedInput,
    ResolveRequest,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.doors.response import (
    ResolveResponse,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.spec.spec_id import collects_offers, note_offers
from dfo_apis.search.models.terms.dataset_ref import offered_refs
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, without_scope_phrases
from dfo_apis.search.reading.words.role_text import (
    parsed_role_query,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.durable_memo import MemoRequest
from dfo_apis.search.runtime.response_cache import Lease, ResponseCache
from dfo_apis.search.scope.state import ScopeIntake
from dfo_apis.stores.specs.issued import issued_version
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION, GraphGeneration
from search.engine.definition_rows import definition_rows_enabled
from search.engine.enrichment import stream_place_options
from search.engine.entry.parsed_fields import parsed_bind_query
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import DoneEvent, Event, PlaceOptionsEvent, ResponseEvent, RouteEvent
from search.engine.memo_keys import memo_scope
from search.engine.region.base_year_default import settles_base_years
from search.engine.region.bound_options import counts_bound_options
from search.engine.region.observations.party_totals import leaves_party_totals_out
from search.engine.region.result import RegionResult, without_relaunches
from search.engine.region.state import EngineOptions
from search.engine.region.unread_base import warns_unread_bases
from search.engine.region.unshown_reads import leaves_slot_menus_out, leaves_unshown_out
from search.engine.response_cache_keys import (
    StoredBundle,
    from_bundle,
    from_entry,
    interpreted_key,
    is_bundle_storable,
    is_region_storable,
    is_storable,
    layer1_key,
    parsed_key,
    part_memo_key,
    refresh_response,
    scope_document,
    to_bundle,
    to_entry,
)
from search.engine.response_cache_memo import PartMemo

if TYPE_CHECKING:
    from search.engine.entry.interpreted import InterpretedRequest

logger = logging.getLogger(__name__)

type ReplayedPlaceOptions = Callable[
    [ResolveResponse], Sequence[asyncio.Task[list[PlaceOptionsEvent]]]
]
"""Launches the place-options tasks a fresh run of a response launches
(`place_options.replayed_place_options`, with the request's clients bound)."""


MAX_PLAIN_ENTRY_BYTES = 8 * 1024 * 1024
"""The largest answer the response cache stores, in bytes before compression: what one hit
loads into memory at once. The cache's own caps count the compressed bytes it keeps."""

# zlib's fastest level. An answer repeats its keys and names, so it packs well at any level.
_COMPRESSION_LEVEL = 1

type NotStored = Literal["timed_out", "degraded_leg", "read_cut", "size", "not_cacheable"]
"""Why the response cache did not store an answer (`CacheScope.not_stored`)."""


# What a hit spends: no model call runs.
_NO_USAGE = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


@dataclass(frozen=True)
class _Final:
    """A request's cache entry once its bytes are final, and the verdict both layers publish
    it under (`CacheScope._finalise`): why it may not be stored, None when it may, and the
    timeout and degraded-leg status of this run or the leader it followed."""

    # The response, or a bundle's recorded events from `response` to `done`.
    entry: ResolveResponse | tuple[Event, ...]
    refused: NotStored | None
    timed_out: bool
    degraded_leg: bool
    # Whether the bytes keep the source rows' identities (`ResponseCache.row_identities`).
    row_identities: bool = False

    @cached_property
    def encoded(self) -> tuple[bytes, int]:
        """The entry's bytes and size, encoded once for both layers. The durable memo stores
        these bytes."""
        if isinstance(self.entry, tuple):
            return to_bundle(self.entry, row_identities=self.row_identities)
        return to_entry(self.entry, row_identities=self.row_identities)

    @cached_property
    def compressed(self) -> bytes:
        """The bytes the response cache keeps and hands to followers, compressed once, so both
        layers publish one object and the cache charges it once. It runs on the event loop,
        as the encoding does, and takes a fraction of its time."""
        return zlib.compress(self.encoded[0], _COMPRESSION_LEVEL)

    @property
    def fits(self) -> bool:
        """Whether the entry's plain size is within `MAX_PLAIN_ENTRY_BYTES`."""
        return self.encoded[1] <= MAX_PLAIN_ENTRY_BYTES


# How long a durable memo check waits for a mixer poll when the last read is over one poll
# interval old: the 1 s wait `GenerationProvider.refresh_if_stale` gives a stale stamp.
MIXER_VERIFY_TIMEOUT_S = 1.0


async def mixer_verified(generation: GenerationProvider) -> bool:
    """Whether the live mixer serves the revision `generation`'s stamp names. A stamp that
    follows the release names the bound release's revision, which the mixer a materialise
    read reaches need not serve, so this awaits a fresh enough mixer read
    (`GraphGeneration.verify_mixer_serves_release`). A polled stamp names the mixer read
    itself."""
    return not isinstance(
        generation, GraphGeneration
    ) or await generation.verify_mixer_serves_release(timeout_s=MIXER_VERIFY_TIMEOUT_S)


def _folded(text: str) -> str:
    """Fold whitespace to single spaces for the cache key."""
    return " ".join(text.split())


def _held_texts(texts: Iterable[str], stated_scopes: Sequence[ScopeIntake]) -> frozenset[str]:
    """`texts`, each as given and less the provider phrases a part's stated scope reads
    (`stated_scope.without_scope_phrases`), as the part's pass reads it (`fanout`),
    whitespace folded. A key that has the texts and the scopes has every such text."""
    given = set(texts)
    stripped = {without_scope_phrases(text, intake) for text in given for intake in stated_scopes}
    return frozenset(_folded(text) for text in given | stripped if text)


def _parsed_texts(parsed: ParsedInput, stated_scopes: Sequence[ScopeIntake]) -> frozenset[str]:
    """The texts in a parsed request's layer-2 key (`parsed_key`): each part's role
    query (`role_text.parsed_role_query`) and bind query (`parsed_fields.parsed_bind_query`) as
    `_held_texts` reads them. The key leaves out
    the user's message and the included entries, so a text read from them is none of
    these."""
    return _held_texts(
        (
            text
            for part in parsed.parts
            for text in (parsed_role_query(part), parsed_bind_query(part))
        ),
        stated_scopes,
    )


class CacheScope:
    """One request's access to the two-layer response cache.

    `active` is fixed at construction. Inactive methods return `None`. A raw-text or
    parsed request is active when the cache is enabled. A request that streams trailing
    events (`trailing`) stores its event bundle: the `response` event, the slot-options and
    observations events and the `done` event, published when `done` arrives (`observe`).
    Place options stay out of it. They run on a best-effort budget and the options cache
    keeps them, so a hit runs them again (`hit_events`). Any other request stores its
    response at the `response` event, or at `done` when it stores definition rows. A hit
    sends either entry through `hit_events`. A follower of an in-flight streamed leader
    therefore waits for the leader's `done` before it sends anything.
    `resolve_events` observes `done` only after its consumer has taken the `response`, and
    a consumer that stores the answer's definition rows (`definition_rows.definitions_first`)
    stores them before it takes the next event, so publishing at `done` means no follower
    replays an answer whose rows the leader has not stored. The generation stamp is read once and sets both the key
    and entry lifetime. New stamps produce new keys, leaving old entries unreachable.
    `binder` is the binder the request was routed to. Its name and model join the key,
    so answers two binders give never share one. Each layer-2 key tracks the text versions
    it covers, before and after removing stated provider phrases (`_held_texts`): a
    parsed request tracks each part's role and bind queries (`_parsed_texts`). Its key excludes
    the user's message and included entries apart from their stated scope.
    An answer that reads text absent from its key abandons its layer-2 lease.
    `degraded_reads.note_words_read` records this when a house move reads a part's
    `query_text` or `bind_query`, or when a catalogue answer for several parts uses their
    places and sources from the full text. Neither the key nor a follower of another wording
    then takes an answer that wording would not give
    (`_publish`). A follower of the same wording joined the leader on layer 1, which a
    raw-text request looks up first.
    `fallbacks` is the request's record of calls its binder served from a fallback
    (`binders.fallback.recording_fallbacks`). A request that has any stores nothing, since its
    answer is not the one its key names. `request_reads` is the request's record of the
    reads it lost or cut (`degraded_reads`). If the request's fail-open budget cuts a read,
    the answer remains uncached because the loss of evidence is unmarked. The caller's coverage
    snapshot contributes its stamp to the same scope, and this class does not read the
    coverage service again. The revision of the conversion catalogue and the
    build and UN System setting of the origin catalogue the request bound join the scope
    too, so an answer computed under one catalogue is never served once another is live,
    and so does whether the request stores definition rows (`DFO_V2_DEFINITION_ROWS`), so an
    answer stored without them is never served once they are on.
    A request without trailing events publishes layer 2 at `response`, or at `done` when it
    stores definition rows, and layer 1 at `done`. Cache clearing belongs to app wiring.
    Layer 1 keys a raw_text query on the reader expected to read it (`lookup_raw`) and
    stores its answer only when that reader read it (`note_reader`), and so does the durable
    memo. Layer 2 keys a reading on the reader that made it (`lookup_interpreted`). A
    fallback reading therefore never serves a request the parser reads, nor a parser reading
    one the fallback reads.
    `mixer_verified` is whether the live mixer serves the revision `generation`'s stamp names,
    as the caller awaited it (`mixer_verified`) when it took the stamp. Without it a durable
    memo admits nothing.
    `studio_routing` is whether the request routes to Studio (`studio_routing.routes`), and
    joins the scope, so routed and unrouted answers never serve each other.
    `skills_index_incomplete` is whether the request named skills and read them from an
    index snapshot that may omit published skills, which keeps its answer out of the cache
    (`is_storable`).
    """

    def __init__(
        self,
        cache: ResponseCache | None,
        *,
        request: ResolveRequest,
        start_ms: int,
        deadline: float,
        build_commit: str,
        binder: Binder,
        fallbacks: Fallbacks,
        request_reads: DegradedReads,
        seed: int | None,
        today: str,
        max_candidates: int,
        seam_default: bool,
        coverage: CoverageSnapshot,
        trailing: bool,
        skills_index_incomplete: bool,
        mixer_verified: bool,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        studio_routing: bool = False,
        llm: SupportsLLM | None = None,
        injected_binder: bool = True,
    ) -> None:
        self._cache = cache
        self._skills_index_incomplete = skills_index_incomplete
        self._fallbacks = fallbacks
        self._request_reads = request_reads
        self._start_ms = start_ms
        self._deadline = deadline
        # The local cache captures the key and maximum age at entry.
        # Durable resolves also check for a mixer change before sharing.
        self._generation = generation
        self._stamp = generation.stamp()
        # The catalogues this request's scope bound, which every answer it computes reads.
        conversion = current_conversion_catalogue()
        origin = current_catalogue()
        self._local = (
            cache is not None
            and not (cache.durable is not None and cache.durable.offline)
            and config.settings().response_cache_enabled
            and request.input.kind in ("raw_text", "parsed")
        )
        self.active = self._local
        self.durable: MemoRequest | None = None
        durable = cache.durable if cache is not None and request.input.kind == "raw_text" else None
        engine_model = config.settings().engine_model
        if durable is not None and llm is not None:
            # Injected clients may serve a different pin from the process default.
            pin = getattr(llm, "model_name", None)
            if isinstance(pin, str) and pin.strip():
                engine_model = pin
            else:
                self.active = self._local = False
                durable = None
        self._build_commit = build_commit
        self._bundle = trailing
        # Whether the request stores the definition rows its answer names before it takes the
        # next event (`definition_rows.definitions_first`), read once for the key and `observe`.
        self._rows_first = definition_rows_enabled()
        # Read once, so the key and the stored bytes agree.
        self._row_identities = cache is not None and cache.row_identities
        # The bound build's refused places, which the key's `dfo_data_tools.indexes.origin_catalogue` names.
        self._refused_at_build = origin.un_blocked_places
        self._scope = (
            scope_document(
                schema_version=request.schema_version,
                options=request.response_options,
                max_candidates=max_candidates,
                seam_default=seam_default,
                qualifier_coverage=config.settings().qualifier_coverage,
                stated_word_bar=config.settings().stated_word_bar,
                build_commit=build_commit,
                binder=binder.name,
                model=binder.model,
                engine_model=engine_model,
                move_decision_model=config.settings().move_decision_model,
                seed=seed,
                today=today,
                graph_generation=self._stamp.key,
                coverage_stamp=coverage.stamp,
                conversion_catalogue=conversion.revision if conversion is not None else None,
                origin_catalogue=origin.build_id,
                un_system_enabled=origin.un_system_enabled,
                definition_rows=self._rows_first,
                bundle=trailing,
                studio_routing=studio_routing,
                party_totals_left_out=leaves_party_totals_out(),
                unshown_left_out=leaves_unshown_out(),
                slot_menus_left_out=leaves_slot_menus_out(),
                counts_bound_options=counts_bound_options(),
                row_identities=self._row_identities,
                unread_base_warned=warns_unread_bases(),
                identity_version=issued_version(),
                base_years_settled=settles_base_years(),
            )
            if self.active or durable is not None
            else None
        )
        if durable is not None and self._scope is not None and request.input.kind == "raw_text":
            # Gemini binds with this same client. Its process default may be unused.
            if not injected_binder and binder.name == "gemini":
                self._scope["model"] = engine_model
            if isinstance(llm, LLM):
                self._scope["thinking_level"] = llm.sampling_identity()["thinking_level"]
            self.durable = durable.start(
                memo_scope(self._scope, route=request.input.studio_routing),
                query=request.input.query,
                today=today,
                mixer_verified=mixer_verified,
            )
            if self.durable is not None:
                self.active = True
                self._scope["durable"] = self.durable.scope
            else:
                # A local answer without a shared generation could survive a purge.
                self.active = self._local = False
        self._recovery_key: tuple[int, str] | None = None
        self._layer1_lease: Lease | None = None
        # The reader layer 1 was looked up under (`lookup_raw`).
        self._layer1_reader: str | None = None
        # The reader that read the query (`note_reader`), None for a blank query.
        self._read_by: str | None = None
        self._layer2_lease: Lease | None = None
        # Normalised texts covered by the layer-2 key, set during key construction.
        self._keyed_texts: frozenset[str] = frozenset()
        self._timed_out = False
        self._degraded_leg = False
        self._trailing_incomplete = False
        self._served_timed_out = False
        self._served_degraded_leg = False
        self._served_storable = True
        self._catalogue_drift = False
        # Events from `response` on, while this request records its bundle.
        self._recorded: list[Event] = []
        # The stored bundle a hit replays.
        self._replay: StoredBundle | None = None
        # The entry both layers publish and its verdict, taken once its bytes are final
        # (`_finalise`).
        self._final: _Final | None = None
        # Whether the cache refused the answer for its size.
        self._oversized = False
        self._outcome: str = "inactive" if not self.active else "miss"

    @property
    def outcome(self) -> str:
        """Return this request's `inactive`, `miss`, `hit layer1`, or `hit layer2` result.

        Per-request state avoids inferring outcomes from concurrent global counters.
        """
        return self._outcome

    @property
    def not_stored(self) -> NotStored | None:
        """Why this process's response cache keeps no entry of a `miss`'s answer: the answer's
        own verdict (`_finalise`), else `size` when the cache refused its size, plain or
        compressed. The verdict is `timed_out`, `degraded_leg`, `read_cut` (a read lost to the
        fail-open budget) or `not_cacheable`, any other failed check, such as an unstorable
        warning.

        None when the cache keeps the answer, a cache served it, this cache is off or the run
        ended before its answer was final. None too for an answer that passed its checks and
        that this request could not store, such as one without a lease or one that ended
        before `done`."""
        if not self._local or self._outcome != "miss" or self._final is None:
            return None
        return self._final.refused or ("size" if self._oversized else None)

    async def _acquire(self, key: str) -> tuple[bytes | None, Lease | None]:
        """Return `key`'s value, compressed (`_Final.compressed`), or `None` with the leader
        lease it acquired.

        A follower waits for its leader within this request's deadline and takes the
        leader's verdict with its value. If the deadline expires, the caller proceeds
        unleased (`(None, None)`) and cannot publish this key. If the leader abandons,
        the caller re-bids and waits again under the same deadline, so one concurrent
        caller still leads rather than every one of them redoing the pipeline.
        """
        assert self._cache is not None
        value, lease = await self._cache.acquire(key)
        if value is not None:
            return value, None
        assert lease is not None  # acquire() always returns a lease alongside a miss
        while not lease.is_leader:
            try:
                awaited = await await_bounded(
                    self._cache.await_leader(lease), deadline=self._deadline
                )
            except TimeoutError:
                return None, None  # this request's deadline is spent. Proceed unleased
            # Another lookup may have observed a purge while we were parked.
            if not self._can_share():
                return None, None
            if awaited is not None:
                self._served_timed_out = awaited.timed_out
                self._served_degraded_leg = awaited.degraded_leg
                self._served_storable = awaited.storable
                return awaited.value, None
            value, lease = await self._cache.acquire(key)
            if value is not None:
                return value, None
            assert lease is not None
        return None, lease

    async def lookup_raw(self, query: str, *, reader: str) -> ResolveResponse | None:
        """Look up layer 1 by normalised query and the reader expected to read it
        (`parser_read.expected_reader`).

        A hit restores the response. The first miss gets the leader lease
        (`_acquire`), which publishes only when that reader reads the query
        (`note_reader`). The durable memo is looked up and stored under the same reader.
        """
        self._layer1_reader = reader
        if self.durable is not None:
            self.durable.scope["reader"] = reader
            value = await self.durable.load()
            if self._generation.stamp().key != self._stamp.key or not await mixer_verified(
                self._generation
            ):
                self.durable.failed = True
                return None
            assert self._scope is not None
            if value is not None:
                try:
                    hit = self._hit(value, query=query)
                except (ValueError, TypeError, IndexError, AssertionError):
                    self._replay = None
                    self._outcome = "miss"
                    self.durable.invalid_answer()
                    logger.warning("Invalid memo entry, resolving afresh")
                else:
                    self._outcome = "hit memo"
                    hit.diagnostics.engine_build = self._build_commit
                    return hit
            if not self.durable.can_share:
                return None
            # While PostgreSQL is unreachable, identical requests may join the
            # same flight. Its key is disjoint from every known purge generation.
            self._scope["purge_generation"] = self.durable.local_generation
            # Freeze the last observed generation before computing an outage answer.
            # Only a later successful database read can select this integer key.
            previous = self.durable.outage_generation
            if self.durable.unavailable and previous is not None and self._local:
                key = layer1_key(
                    query=query,
                    reader=reader,
                    scope={**self._scope, "purge_generation": previous},
                )
                self._recovery_key = (previous, key)
        if not self._local:
            return None
        assert self._scope is not None
        value, self._layer1_lease = await self._acquire(
            layer1_key(query=query, reader=reader, scope=self._scope)
        )
        return self._hit(zlib.decompress(value), query=query) if value is not None else None

    async def note_reader(self, reader: str) -> None:
        """Record the reader that read the query. One other than the reader layer 1 was
        looked up under, such as the fallback after a parser call failed, abandons the
        layer-1 lease and leaves the durable memo unwritten (`_publish`), so its answer is
        never stored under another reader's key."""
        self._read_by = reader
        if self._layer1_lease is None or reader == self._layer1_reader:
            return
        assert self._cache is not None
        lease, self._layer1_lease = self._layer1_lease, None
        try:
            await self._cache.abandon(lease)
        except Exception:
            logger.exception("response cache abandon failed")

    def _hit(self, value: bytes, *, query: str) -> ResolveResponse:
        """Restore a plain entry, as the durable memo stores it and as layer 1's decompresses.

        A lookup expands and loads its entry in one step on the event loop, so the process
        holds one expanded entry at a time, however many hits arrive together."""
        self._outcome = "hit layer1"
        return self._restore(
            value,
            query=query,
            extract_skipped=True,
            # A hit spends zero tokens. `None` means the model reported no usage metadata.
            llm_usage=dict(_NO_USAGE),
            step="response_cache_layer1",
        )

    async def lookup_parsed_input(
        self,
        parsed: ParsedInput,
        *,
        stated_scopes: Sequence[ScopeIntake] = (),
    ) -> ResolveResponse | None:
        """Look up layer 2 by a client's parsed request's input (`parsed_key`) and the
        scope each part is posted with, `stated_scopes`, in part order
        (`stated_scope.part_scope_intakes`).

        A hit skips binding, keeps the stored echo and reports no tokens. The first miss
        owns the layer-2 lease (`_acquire`).
        """
        if not self.active:
            return None
        assert self._scope is not None
        self._keyed_texts = _parsed_texts(parsed, stated_scopes)
        value, self._layer2_lease = await self._acquire(
            parsed_key(
                parsed=parsed,
                scope=self._scope,
                stated_scopes=[intake_key_document(intake) for intake in stated_scopes],
            )
        )
        if value is None:
            return None
        return self._hit_layer2(value, query=None, llm_usage=dict(_NO_USAGE))

    async def lookup_interpreted(
        self,
        request: InterpretedRequest,
        *,
        reader: str,
        sources_alone: bool,
        read_warnings: Sequence[Warning],
        query: str,
        llm_usage: dict | None = None,
    ) -> ResolveResponse | None:
        """Look up layer 2 for a request the `reader` read from the raw_text `query`, by
        what its fan-out reads and the `read_warnings` its answer states
        (`interpreted_key`). A hit keeps the stored answer and
        echoes this request's `query`, the one place the answer quotes it whole; it
        reports `llm_usage`, the tokens the read spent. The texts the key contains are each
        part's measure, role query and bind query and the request's query text and unclaimed
        stretches, so an answer whose model call read any other words of the query is not
        stored. The first miss owns the layer-2 lease (`_acquire`). A request under
        reduced cache layers looks up nothing here (`ResponseCache.reduced_layers`)."""
        if not self._local:
            return None
        assert self._cache is not None and self._scope is not None
        if self._cache.reduced_layers or not self._can_share():
            return None
        self._keyed_texts = _held_texts(
            (
                *(
                    text
                    for part in request.parts
                    for text in (part.variable_text, part.role_query, part.bind_query)
                ),
                *((request.query_text,) if request.query_text else ()),
                *request.unclaimed,
            ),
            [part.scope_intake for part in request.parts],
        )
        value, self._layer2_lease = await self._acquire(
            interpreted_key(
                request=request,
                scope=self._scope,
                reader=reader,
                sources_alone=sources_alone,
                read_warnings=read_warnings,
            )
        )
        if value is None:
            return None
        usage = llm_usage if llm_usage is not None else dict(_NO_USAGE)
        return self._hit_layer2(value, query=query, llm_usage=usage)

    def _hit_layer2(
        self, value: bytes, *, query: str | None, llm_usage: dict[str, int] | None
    ) -> ResolveResponse:
        self._outcome = "hit layer2"
        return self._restore(
            zlib.decompress(value),
            query=query,
            extract_skipped=False,
            llm_usage=llm_usage,
            step="response_cache_layer2",
        )

    def note_health(
        self,
        *,
        timed_out: bool = False,
        degraded_leg: bool = False,
        trailing_incomplete: bool = False,
    ) -> None:
        """Accumulate timeout, degraded-leg and trailing-loss flags; each stays true once set.

        `trailing_incomplete` marks a stream that dropped a slot-options or observations
        event (`enrichment._stream_slot_options`). Its bundle is not stored. No flag reaches
        the wire."""
        self._timed_out = self._timed_out or timed_out
        self._degraded_leg = self._degraded_leg or degraded_leg
        self._trailing_incomplete = self._trailing_incomplete or trailing_incomplete

    @property
    def served_unstored(self) -> bool:
        """Whether a lookup served a leader's answer that the leader did not store."""
        return not self._served_storable

    async def observe(self, event: Event) -> None:
        """Take one event of the live stream. Publish the answer once it is complete.

        A request without trailing events publishes its response to layer 2 at `response` and
        to layer 1 at `done`. One that stores definition rows publishes layer 2 at `done`
        instead, which `resolve_events` observes after its consumer took the `response` and
        stored the rows. A bundle request records events from `response` on, leaving out place
        options, which a hit runs again. Its bundle is complete only at `done`, where it
        publishes layer 2, then layer 1. The entry and its storability verdict are taken
        once, where the entry's bytes are final, `response` or a bundle's `done`, whether or
        not the request has a lease there (`_finalise`), and both layers publish that one
        value.

        Followers always receive the answer, even when `is_storable` rejects it; that
        verdict controls storage, not delivery. Fresh runs use `note_health`. Hits include
        the leader's verdict because degraded-leg status is absent from response bytes. A
        hit is storable only when both its served verdict and this response's checks allow
        it. Published timeout and degraded-leg status combine this run's and the leader's
        flags.
        """
        if self.durable is not None and isinstance(event, ResponseEvent):
            # The warning names the particular build, unlike the content key.
            self._catalogue_drift = any(
                w.code == "catalogue_index_drift" for w in event.response.diagnostics.warnings
            )
        if self.durable is not None and isinstance(event, DoneEvent):
            self.note_health(timed_out=event.timed_out, degraded_leg=event.degraded_leg)
        if not self._bundle:
            if isinstance(event, ResponseEvent):
                self._final = self._finalise(event.response)
                if not self._rows_first:
                    await self._publish(layer=2, final=self._final)
            elif isinstance(event, DoneEvent) and self._final is not None:
                if self._rows_first:
                    await self._publish(layer=2, final=self._final)
                await self._publish(layer=1, final=self._final)
            return
        if (
            self.active
            and not isinstance(event, PlaceOptionsEvent)
            and (isinstance(event, ResponseEvent) or self._recorded)
        ):
            self._recorded.append(event)
        if isinstance(event, DoneEvent):
            self._final = self._finalise(tuple(self._recorded))
            await self._publish(layer=2, final=self._final)
            await self._publish(layer=1, final=self._final)

    def _finalise(self, entry: ResolveResponse | tuple[Event, ...]) -> _Final:
        """`entry` with the verdict both layers publish it under, taken where its bytes are
        final (`observe`): storable when it has no fallback, no read cut, a stored verdict
        that allows it where it served a hit, and passes the entry's checks
        (`is_storable`, `is_bundle_storable`). A check that raises is logged and stores nothing. An
        inactive scope judges nothing."""
        timed_out = self._timed_out or self._served_timed_out
        degraded_leg = self._degraded_leg or self._served_degraded_leg
        final = _Final(
            entry,
            refused="not_cacheable",
            timed_out=timed_out,
            degraded_leg=degraded_leg,
            row_identities=self._row_identities,
        )
        if not self.active:
            return final
        try:
            storable = (
                not self._fallbacks.reasons
                and not self._request_reads.cut
                and self._served_storable
                and self._storable(entry)
            )
        except Exception:
            logger.exception("response cache verdict failed; serving the fresh answer uncached")
            return final
        if storable:
            return replace(final, refused=None)
        done = entry[-1] if isinstance(entry, tuple) else None
        if timed_out or (isinstance(done, DoneEvent) and done.timed_out):
            return replace(final, refused="timed_out")
        if degraded_leg:
            return replace(final, refused="degraded_leg")
        return replace(final, refused="read_cut") if self._request_reads.cut else final

    def _storable(self, entry: ResolveResponse | tuple[Event, ...]) -> bool:
        """Whether `entry` may be stored (`is_bundle_storable`, `is_storable`)."""
        if isinstance(entry, tuple):
            return is_bundle_storable(
                entry,
                timed_out=self._timed_out,
                degraded_leg=self._degraded_leg,
                trailing_incomplete=self._trailing_incomplete,
                refused_at_build=self._refused_at_build,
                skills_index_incomplete=self._skills_index_incomplete,
            )
        return is_storable(
            entry,
            timed_out=self._timed_out,
            degraded_leg=self._degraded_leg,
            refused_at_build=self._refused_at_build,
            skills_index_incomplete=self._skills_index_incomplete,
        )

    def _can_share(self) -> bool:
        """A flight cannot cross a purge or a change in database availability."""
        if self.durable is None:
            return True
        assert self._scope is not None
        return self.durable.can_share and self.durable.local_generation == self._scope.get(
            "purge_generation"
        )

    async def _publish(self, *, layer: Literal[1, 2], final: _Final) -> None:
        """Publish `final` to this request's lease on `layer`, if it has one.

        Cache errors are logged and never reach the pipeline. Both layers publish the one
        entry and verdict (`_finalise`). Publishing layer 1 also stores the answer in the
        durable memo, when the reader looked up is the one that read the query
        (`note_reader`) and the run had no model sample refused
        (`MemoRequest.sample_refused`). Such an answer is not stored on layer 2 either, where
        a later request would take it without the mark. Followers waiting there still get it,
        with the verdict that it is not storable. An answer whose plain size is over
        `MAX_PLAIN_ENTRY_BYTES` reaches followers under its own verdict and is not stored.
        Layer 2 abandons its lease when the answer used request text absent
        from the key (`_unkeyed_words`). Entry lifetime comes from the generation stamp
        captured before lookup.
        """
        if self.durable is not None and (
            self._generation.stamp().key != self._stamp.key
            or not await mixer_verified(self._generation)
        ):
            self.durable.failed = True
            await self._abandon_leases()
        answer = None
        if layer == 1 and self.durable is not None:
            if (
                self._read_by is not None
                and self._read_by == self._layer1_reader
                and not self.durable.sample_refused
                and final.refused is None
                and not self._catalogue_drift
                and not self._request_reads.cut
                and not self._fallbacks.reasons
                and not self._timed_out
                and not self._degraded_leg
                and not self._trailing_incomplete
            ):
                answer = final.encoded[0]
            await self.durable.publish(answer)
        if not self._local:
            return
        assert self._cache is not None
        lease = self._layer1_lease if layer == 1 else self._layer2_lease
        if lease is None:
            # No lease means this request cannot publish a cache entry on this layer.
            return
        try:
            if not self._can_share():
                await self._abandon_leases()
                return
            if layer == 2 and self._unkeyed_words():
                # The answer used text absent from the key. Followers rerun with their wording.
                self._layer2_lease = None
                await self._cache.abandon(lease)
                return
            entry = final.compressed
            if self._recovery_key is not None and answer is not None and final.fits:
                assert self.durable is not None
                generation, key = self._recovery_key
                if self.durable.memo.last_generation == generation:
                    await self._cache.retain_for_recovery(
                        key, entry, len(entry), max_age_s=self._stamp.max_age_s
                    )
            storable = final.refused is None
            if self.durable is not None:
                # Without a purge generation we can only serve current waiters.
                storable = storable and not self.durable.unavailable
                if layer == 2:
                    storable = storable and not self.durable.sample_refused
            kept = await self._cache.publish(
                lease,
                entry,
                len(entry),
                storable=storable,
                oversized=not final.fits,
                timed_out=final.timed_out,
                degraded_leg=final.degraded_leg,
                max_age_s=self._stamp.max_age_s,
            )
            if storable and not kept:
                self._oversized = True
            if layer == 1:
                self._layer1_lease = None
            else:
                self._layer2_lease = None
        except Exception:
            logger.exception("response cache store failed; serving the fresh answer uncached")

    def _unkeyed_words(self) -> list[str]:
        """Request texts a model call read that are absent from the layer-2 key.
        Whitespace is folded for the comparison."""
        return [
            text for text in self._request_reads.words if _folded(text) not in self._keyed_texts
        ]

    async def release(self) -> None:
        """Abandon unpublished leases to wake all waiters. Called from `finally`, so it runs
        on every exit.

        Safe after `observe` has published, which clears the published leases.
        """
        await self._abandon_leases()

    async def _abandon_leases(self) -> None:
        if not self.active or self._cache is None:
            return
        if self._layer1_lease is not None:
            await self._cache.abandon(self._layer1_lease)
            self._layer1_lease = None
        if self._layer2_lease is not None:
            await self._cache.abandon(self._layer2_lease)
            self._layer2_lease = None

    def _restore(
        self,
        entry: bytes,
        *,
        query: str | None,
        extract_skipped: bool,
        llm_usage: dict[str, int] | None,
        step: str,
    ) -> ResolveResponse:
        elapsed = now_ms() - self._start_ms
        if self._bundle:
            self._replay = from_bundle(entry)
            return refresh_response(
                self._replay.response.response,
                query=query,
                extract_skipped=extract_skipped,
                start_ms=self._start_ms,
                llm_usage=llm_usage,
                timing_by_step={step: elapsed},
            )
        return from_entry(
            entry,
            query=query,
            extract_skipped=extract_skipped,
            start_ms=self._start_ms,
            llm_usage=llm_usage,
            timing_by_step={step: elapsed},
        )

    async def hit_events(
        self,
        response: ResolveResponse,
        *,
        start_ms: int,
        llm_usage: dict | None = None,
        place_options: ReplayedPlaceOptions | None = None,
        route_frame: bool = False,
    ) -> AsyncGenerator[Event]:
        """The events a cache hit sends for the `response` a lookup returned.

        With `route_frame`, a response whose route offers Studio is preceded by the `route`
        event a fresh run sends before it. Layer 1 sets `route_frame`. Layer 2 runs after
        the live route decision and reuses any route event already sent.

        The `response` and `done` events are fresh (trace id, timing, usage). A bundle hit
        sends the stored slot-options and observations events after `response`, then the
        place options a fresh run streams, launched by `place_options` and awaited under
        the place-options budget (`enrichment.stream_place_options`), and keeps the stored
        `done` event's warnings and late departures. Any other hit sends `response` and
        `done` alone. `place_options` is `None` when the request streams no place options.

        A follower's `done` reports its leader's timeout and degraded-leg verdicts. A stored
        layer-1 or layer-2 hit has no leader and reports neither, and neither applies: no
        layer stores a timed-out or degraded answer (`is_storable`).

        The offered ids of each replayed event (`offered_refs`) are noted for the run
        (`spec_id.note_offers`) before it is sent, and read only while a run collects them
        (`spec_id.collects_offers`), so a consumer that stores definition rows
        (`definition_rows.definitions_first`) confirms them as the leader's listing named
        them. Every offered id a cached answer carries is the leader's listing's own: neither
        cached door, raw text or parsed, takes a posted `OfferedRef`.
        """
        route = response.route
        if route_frame and route is not None and route.mode == "offer":
            yield RouteEvent.of(route, trace_id=response.diagnostics.trace_id)
        replayed = ResponseEvent(response=response)
        collects = collects_offers()
        if collects:
            note_offers(offered_refs(replayed))
        yield replayed
        if self._replay is not None:
            for event in self._replay.trailing:
                if collects:
                    note_offers(offered_refs(event))
                yield event
            if place_options is not None:
                async with aclosing(
                    stream_place_options(place_options(response), deadline=self._deadline)
                ) as streamed:
                    async for event in streamed:
                        yield event
        _, done_event = _terminal_events(
            response,
            start_ms=start_ms,
            llm_usage=llm_usage,
            timed_out=self._served_timed_out,
            degraded_leg=self._served_degraded_leg,
        )
        if self._replay is not None:
            done_event = done_event.model_copy(
                update={
                    "warnings": self._replay.warnings,
                    "late_departures": self._replay.late_departures,
                }
            )
        yield done_event


class PartMemoScope:
    """One `dataset_resubmit` request's access to the part memo.

    Active when an enabled memo is given and `SEARCH_RESPONSE_CACHE_ENABLED` is on. An
    inactive scope looks up nothing and stores nothing. The generation stamp, the
    conversion catalogue revision, and the origin catalogue's build and UN System setting
    are read once, at construction, beside the build commit, coverage stamp and UTC day the
    caller passes, and key every identity entry the request looks up
    (`response_cache_keys.part_memo_key`). The stamp also sets each stored entry's
    lifetime. `hits` and `misses` count this request's lookups. `request_reads` is the
    request's record of the reads it lost or cut (`degraded_reads`). A read cut by the
    request's fail-open budget leaves the region unmarked, so it stays uncached.
    """

    def __init__(
        self,
        memo: PartMemo | None,
        *,
        request_reads: DegradedReads,
        build_commit: str,
        today: str,
        coverage: CoverageSnapshot,
        generation: GenerationProvider = UNKNOWN_GENERATION,
    ) -> None:
        self._memo = (
            memo
            if memo is not None and memo.enabled and config.settings().response_cache_enabled
            else None
        )
        self._stamp = generation.stamp()
        conversion = current_conversion_catalogue()
        self._build_commit = build_commit
        self._today = today
        self._coverage_stamp = coverage.stamp
        self._conversion = conversion.revision if conversion is not None else None
        origin = current_catalogue()
        self._origin_catalogue = origin.build_id
        self._un_system_enabled = origin.un_system_enabled
        self._refused_at_build = origin.un_blocked_places
        self._request_reads = request_reads
        self.hits = 0
        self.misses = 0

    @property
    def active(self) -> bool:
        return self._memo is not None

    def key(self, payload: ResubmitIdentityPayload, options: EngineOptions) -> str:
        """The memo key of `payload` resolved under `options`' four enrichment flags and
        the years its preview reads rows in (`EngineOptions.preview_years`)."""
        return part_memo_key(
            payload=payload,
            preview_years=options.preview_years,
            engine_flags={
                "include_option_coverage": options.include_option_coverage,
                "stream_slot_options": options.stream_slot_options,
                "include_observations": options.include_observations,
                "stream_observations": options.stream_observations,
            },
            build_commit=self._build_commit,
            graph_generation=self._stamp.key,
            coverage_stamp=self._coverage_stamp,
            conversion_catalogue=self._conversion,
            origin_catalogue=self._origin_catalogue,
            un_system_enabled=self._un_system_enabled,
            today=self._today,
            party_totals_left_out=leaves_party_totals_out(),
            unshown_left_out=leaves_unshown_out(),
            slot_menus_left_out=leaves_slot_menus_out(),
            counts_bound_options=counts_bound_options(),
            identity_version=issued_version(),
        )

    def lookup(self, key: str) -> RegionResult | None:
        """The stored region under `key`, without a closure, or `None`."""
        if self._memo is None:
            return None
        region = self._memo.get(self._stamp.key, key)
        if region is None:
            self.misses += 1
        else:
            self.hits += 1
        return region

    def store(self, key: str, region: RegionResult) -> None:
        """Store `region` without its closures when `is_region_storable` accepts it and the
        request has cut no read."""
        if (
            self._memo is None
            or self._request_reads.cut
            or not is_region_storable(region, refused_at_build=self._refused_at_build)
        ):
            return
        self._memo.put(self._stamp.key, key, without_relaunches(region))
