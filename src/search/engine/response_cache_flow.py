"""Compute raw-text signals and coordinate the two-layer response cache and its part memo.

`CacheScope` sequences lookups, writes, and release for eligible raw-text and parsed
requests. Callers do not re-check its `active` conditions. It looks up layer 1 before
layer 2, preventing a lease-order cycle. `PartMemoScope` serves a `dataset_resubmit`
request's identity entries from the part memo.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import aclosing
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from typing import Literal

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.binding.bind_repair import (
    declared_default_slots_named,
    declared_default_words_named,
)
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import Fallbacks
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedInput,
    ResolveRequest,
    ResubmitIdentityPayload,
    SourceMention,
)
from dfo_apis.search.models.doors.response import (
    ResolveResponse,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.spec.spec_id import note_offers
from dfo_apis.search.models.terms.dataset_ref import offered_refs
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    match_qualifier_readings,
    match_qualifier_ties,
    match_qualifiers,
    match_unsupported_qualifier_phrases,
    qualifier_occurrences,
)
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, without_scope_phrases
from dfo_apis.search.reading.model_reads.extract import ExtractedDate
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.words.role_text import (
    DoorRole,
    every_member_axis,
    parsed_role_query,
    role_contradicted,
)
from dfo_apis.search.reading.words.written_phrase import written_phrase
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.clients.llm import (
    LLM,
    SecondSamples,
)
from dfo_apis.search.runtime.clients.llm_clients import (
    AnyAgreement,
    SupportsLLM,
    settle,
)
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.durable_memo import MemoRequest
from dfo_apis.search.runtime.response_cache import Lease, ResponseCache
from dfo_apis.search.scope.state import ScopeIntake
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION, GraphGeneration
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.definition_rows import definition_rows_enabled
from search.engine.enrichment import stream_place_options
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import DoneEvent, Event, PlaceOptionsEvent, ResponseEvent, RouteEvent
from search.engine.memo_keys import memo_scope
from search.engine.region.bound_options import counts_bound_options
from search.engine.region.observations.party_totals import leaves_party_totals_out
from search.engine.region.result import RegionResult, without_relaunches
from search.engine.region.state import EngineOptions
from search.engine.response_cache_keys import (
    KeyedExclusion,
    StoredBundle,
    from_bundle,
    from_entry,
    is_bundle_storable,
    is_region_storable,
    is_storable,
    layer1_key,
    layer2_key,
    parsed_key,
    part_memo_key,
    refresh_response,
    scope_document,
    to_bundle,
    to_entry,
)
from search.engine.response_cache_memo import PartMemo

logger = logging.getLogger(__name__)

type ReplayedPlaceOptions = Callable[
    [ResolveResponse], Sequence[asyncio.Task[list[PlaceOptionsEvent]]]
]
"""Launches the place-options tasks a fresh run of a response launches
(`place_options.replayed_place_options`, with the request's clients bound)."""


# ---------------------------------------------------------------------------
# Raw-text inputs absent from Extraction: two `role_query` readers run on every leg. One
# checks each DoorRole occurrence (`role_text.role_contradicted`, which reads the words
# before the occurrences a raw-text role is tied to), the other reads the flow axis each
# dropped phrase asks every member of (`role_text.every_member_axis`). Single-variable requests also read
# qualifier vocabulary, defaults, written phrases and graph value names.
# `test_query_text_and_role_query_reader_counts_are_covered` guards this set.
# Graph value names are known only after retrieval, so their signal keeps the whole
# query. The other signals reuse the pipeline helpers and index.
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Layer2Signals:
    """JSON-safe raw-text signals combined with `Extraction` in the layer-2 key.

    Different queries share a key when their effective extractions and signals match.
    """

    role_contradictions: tuple[dict[str, object], ...]
    query_text_qualifier_matches: tuple[dict[str, object], ...]
    query_text_qualifier_ties: tuple[dict[str, object], ...]
    query_text_qualifier_readings: tuple[dict[str, object], ...]
    query_text_qualifier_occurrences: tuple[dict[str, object], ...]
    unsupported_qualifier_phrases: tuple[str, ...]
    declared_default_trigger_words: tuple[dict[str, str], ...]
    declared_default_slots_named: tuple[str, ...]
    written_variable_phrases: tuple[str | None, ...]
    every_member_axes: tuple[str | None, ...]
    query_text_value_source: str | None


def _role_contradiction(part: int, name: str, role: DoorRole, *, query: str) -> dict[str, object]:
    # Include the part and the entity name. A part reads only its roles, and distinct
    # names can share a span and axis while the pipeline checks each name's role
    # occurrences separately. `stated` comes from the query's words and changes the
    # disclosure, so two queries one extraction reads alike can differ in it alone.
    return {
        "part": part,
        "name": name,
        "span": role.span,
        "axis": role.axis,
        "stated": role.stated,
        "contradicts": role_contradicted(role, query=query),
    }


def compute_layer2_signals(
    *,
    query: str,
    entity_roles: Sequence[Mapping[str, Sequence[DoorRole]]],
    query_text: str | None,
    variables: Sequence[str] = (),
    dropped_qualifiers: Sequence[str] = (),
) -> Layer2Signals:
    """`query` supplies every leg's raw role signals. `entity_roles` runs parallel to the
    parts and lists each part's door-provided occurrences in mention order, and each of
    `dropped_qualifiers` gives the flow axis it asks every member of, read with the
    preposition `query` puts before it.
    `query_text` is set only for a single-variable request, matching the pipeline's
    raw-text readers. Each of
    `variables` gives the stretch of `query_text` that writes it (`written_phrase`), which
    the named-member binding reads.
    """
    role_contradictions = tuple(
        _role_contradiction(part, name, role, query=query)
        for part, part_roles in enumerate(entity_roles)
        for name, roles in part_roles.items()
        for role in roles
    )
    every_member_axes = tuple(
        every_member_axis(phrase, query=query) for phrase in dropped_qualifiers
    )
    if query_text is None:
        return Layer2Signals(
            role_contradictions=role_contradictions,
            query_text_qualifier_matches=(),
            query_text_qualifier_ties=(),
            query_text_qualifier_readings=(),
            query_text_qualifier_occurrences=(),
            unsupported_qualifier_phrases=(),
            declared_default_trigger_words=(),
            declared_default_slots_named=(),
            written_variable_phrases=(),
            every_member_axes=every_member_axes,
            query_text_value_source=None,
        )
    index = get_index()
    measure_index = get_measure_index()
    matches = match_qualifiers(query_text, index, measure_index)
    ties = match_qualifier_ties(query_text, index, measure_index)
    readings = match_qualifier_readings(query_text, index, measure_index)
    return Layer2Signals(
        role_contradictions=role_contradictions,
        query_text_qualifier_matches=tuple(asdict(match) for match in matches),
        query_text_qualifier_ties=tuple(asdict(tie) for tie in ties),
        query_text_qualifier_readings=tuple(asdict(reading) for reading in readings),
        query_text_qualifier_occurrences=qualifier_occurrences(query_text, index, measure_index),
        unsupported_qualifier_phrases=match_unsupported_qualifier_phrases(
            query_text,
            terms=frozenset(
                term
                for declaration in index.declarations.values()
                for term in declaration.no_vocabulary_terms
            ),
        ),
        declared_default_trigger_words=tuple(
            {"code_system": code_system, "word": word}
            for code_system, word in declared_default_words_named(query_text, index=index)
        ),
        declared_default_slots_named=declared_default_slots_named(query_text, index=index),
        written_variable_phrases=tuple(
            written_phrase(variable, query_text) for variable in variables
        ),
        every_member_axes=every_member_axes,
        query_text_value_source=query_text,
    )


# What a hit spends: no model call runs.
_NO_USAGE = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


@dataclass(frozen=True)
class _Final:
    """A request's cache entry once its bytes are final, and the verdict both layers publish
    it under (`CacheScope._finalise`): whether it may be stored before layer 1's agreement,
    and the timeout and degraded-leg status of this run or the leader it followed."""

    # The response, or a bundle's recorded events from `response` to `done`.
    entry: ResolveResponse | tuple[Event, ...]
    storable: bool
    timed_out: bool
    degraded_leg: bool

    @cached_property
    def encoded(self) -> tuple[bytes, int]:
        """The entry's bytes and size, encoded once for both layers."""
        if isinstance(self.entry, tuple):
            return to_bundle(self.entry)
        return to_entry(self.entry)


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
    query (`role_text.parsed_role_query`) as `_held_texts` reads it. The key leaves out
    the user's message and the included entries, so a text read from them is none of
    these."""
    return _held_texts((parsed_role_query(part) for part in parsed.parts), stated_scopes)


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
    so answers two binders give never share one. Layer 2 serves one query's answer to
    any query with the same extraction, which is valid only while the bind reads the
    extraction alone. A binder that reads the query's text
    (`Binder.reads_query_text`) skips the extraction-keyed lookup (`lookup_parsed`),
    and layer 1, which keys on the query, serves its repeats. Each key tracks the text
    versions it covers, before and after removing stated provider phrases (`_held_texts`).
    For single-variable raw text, the tracked query already excludes the requested spans
    (`Layer2Signals.query_text_value_source`). Removing the provider phrases gives
    `ResolveState.query_text`. A parsed request tracks each part's role query
    (`_parsed_texts`). Its key excludes the user's message and included entries apart
    from their stated scope. A raw-text request with several parts tracks no text.
    An answer that reads text absent from its key abandons its layer-2 lease.
    `degraded_reads.note_words_read` records this when a house move reads a part's
    `query_text` or `role_query`, or when a catalogue answer for several parts uses their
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
    Layer 1 stores an answer only when two samples of its query's exclusion read and two
    of its extraction each agreed on the reading (`note_extraction`), so layer 1 has no
    reading that rests on one sample. The request's reads serve their first sample at once
    and leave the second to the scope's holder (`hold_samples`), which ends each second
    `llm_second_sample_settle_s` after its first is read. Each second is judged as it
    answers, and an agreed read enters the extraction store then, whatever happens to the
    request after. A request without trailing events publishes layer 2 at `response`, or at
    `done` when it stores definition rows. Layer 1 publishes at `done`, once the agreements
    have ended, and `release` cancels and
    awaits any second sample still running. The LLM memo replays each sample of a
    wording for `llm_memo_ttl_s` whether or not they agreed. Cache clearing belongs to
    app wiring.
    `mixer_verified` is whether the live mixer serves the revision `generation`'s stamp names,
    as the caller awaited it (`mixer_verified`) when it took the stamp. Without it a durable
    memo admits nothing.
    `studio_routing` is the routing a routed request runs under
    (`studio_router.StudioRouting.key_document`), None for any other, and joins the scope.
    A routed request whose router had not answered when its parse returned, or failed in a
    way that may pass (`studio_router.JevOutcome.unsettled`), decided without it
    (`note_route_unsettled`), so layer 1 stores nothing under its query, and the next
    request of the wording asks again or routes on the verdict the router memoised.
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
        studio_routing: Mapping[str, object] | None = None,
        llm: SupportsLLM | None = None,
        injected_binder: bool = True,
    ) -> None:
        self._cache = cache
        self._skills_index_incomplete = skills_index_incomplete
        self._fallbacks = fallbacks
        self._request_reads = request_reads
        self._reads_query_text = binder.reads_query_text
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
                counts_bound_options=counts_bound_options(),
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
        self._layer2_lease: Lease | None = None
        self._layer2_key: str | None = None
        # Normalised texts covered by the layer-2 key, set during key construction.
        self._keyed_texts: frozenset[str] = frozenset()
        # The second samples of this request's reads, closed by `release`.
        self._samples = SecondSamples()
        self._agreements: tuple[AnyAgreement, ...] = ()
        # Whether the request's reads write agreed readings to an extraction store.
        self._stores_readings = False
        self._settled = False
        self._extraction_agreed: bool | None = None
        self._timed_out = False
        self._degraded_leg = False
        self._trailing_incomplete = False
        self._served_timed_out = False
        self._served_degraded_leg = False
        self._served_storable = True
        self._route_unsettled = False
        self._catalogue_drift = False
        # Events from `response` on, while this request records its bundle.
        self._recorded: list[Event] = []
        # The stored bundle a hit replays.
        self._replay: StoredBundle | None = None
        # The entry both layers publish and its verdict, taken once its bytes are final
        # (`_finalise`).
        self._final: _Final | None = None
        self._outcome: str = "inactive" if not self.active else "miss"

    @property
    def outcome(self) -> str:
        """Return this request's `inactive`, `miss`, `hit layer1`, or `hit layer2` result.

        Per-request state avoids inferring outcomes from concurrent global counters.
        """
        return self._outcome

    async def _acquire(self, key: str) -> tuple[bytes | None, Lease | None]:
        """Return `key`'s value, or `None` with the leader lease it acquired.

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

    async def lookup_raw(self, query: str) -> ResolveResponse | None:
        """Look up layer 1 by normalised query.

        A hit restores the response. The first miss gets the leader lease
        (`_acquire`).
        """
        if self.durable is not None:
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
                key = layer1_key(query=query, scope={**self._scope, "purge_generation": previous})
                self._recovery_key = (previous, key)
        if not self._local:
            return None
        assert self._scope is not None
        value, self._layer1_lease = await self._acquire(layer1_key(query=query, scope=self._scope))
        return self._hit(value, query=query) if value is not None else None

    def _hit(self, value: bytes, *, query: str) -> ResolveResponse:
        self._outcome = "hit layer1"
        return self._restore(
            value,
            query=query,
            extract_skipped=True,
            # A hit spends zero tokens. `None` means the model reported no usage metadata.
            llm_usage=dict(_NO_USAGE),
            step="response_cache_layer1",
        )

    async def lookup_parsed(
        self,
        *,
        variables: Sequence[str],
        entities: Sequence[ExtractedEntity],
        dates: Sequence[ExtractedDate],
        dropped_qualifiers: Sequence[str],
        variable_qualifiers: Sequence[tuple[CodedQualifier, ...]],
        operations: Sequence[tuple[Operation, ...]],
        query: str,
        text: str | None = None,
        exclusions: Sequence[KeyedExclusion] = (),
        entity_roles: Sequence[Mapping[str, Sequence[DoorRole]]],
        sources: Sequence[tuple[SourceMention, ...]],
        query_text: str | None,
        sources_alone: Sequence[str] | None = None,
        source_codes: Sequence[str | None] = (),
        unit_texts: Sequence[str | None] = (),
        separate: Sequence[bool] = (),
        extraction_warnings: Sequence[Warning] = (),
        measure_qualifiers: Sequence[tuple[str, ...]] = (),
        open_axes: Sequence[frozenset[RoleAxis]] = (),
        stated_scopes: Sequence[ScopeIntake] = (),
        source_requests: AbstractSet[
            tuple[str, str, tuple[tuple[frozenset[str], str, bool], ...]]
        ] = frozenset(),
        unread_sources: Sequence[str] = (),
        llm_usage: dict[str, int] | None = None,
    ) -> ResolveResponse | None:
        """Look up layer 2 by effective extraction and raw-text signals.

        `query_text`, and the parallel `entity_roles`, `variable_qualifiers`, `operations`
        and `sources` are required to build a complete key. `entities` include their
        measure positions in `variables` (`ExtractedEntity.variables`), so the key states
        the parts each scopes, and `entity_roles` has each part's roles. `source_codes`
        runs parallel to `variables` and has the publisher code the query names for each.
        `unit_texts` runs parallel to `variables` and has the unit text extraction peeled
        from each (`ExtractionResult.unit_texts`). `separate` runs parallel to
        `variables` and marks each one the raw query compares with another.
        `measure_qualifiers` runs parallel to `variables` and has the words narrowing each
        one's measure. `open_axes` runs parallel to `variables` and has the flow roles each
        one asks one value per member of. `stated_scopes` runs parallel to `variables`
        and has the scope entries and total intent each one's words state.
        `extraction_warnings` lists the warnings extraction adds to the answer, which a hit
        serves as stored. `query` is what a hit echoes, and `text` what the signals read: the
        query with each stretch it asks to leave out blanked, `query` itself when `None`.
        For a multipart request that names only sources, `sources_alone` records the exact
        words for each part's tables. Including these words in the key separates cache
        entries for different wordings.
        `exclusions` are the stretches blanked or disclosed, each with the positions in
        `variables` of the parts it qualifies and whether the response can quote it
        (`KeyedExclusion`), and `source_requests` the door read's compiled source requests
        (`exclusion_read.QueryReading.requested`), and `unread_sources` the words of each
        source the text names that nothing read (`source_scan.SourceScan.unread`). This
        lookup
        never waits on a layer-1 lease. The first miss owns the layer-2 lease (`_acquire`).
        A binder that reads the query's text looks up nothing here (`CacheScope`), nor does
        any request under reduced cache layers (`ResponseCache.reduced_layers`).

        Hits record the leader's health verdict. `observe` can then cache the
        request's literal query at layer 1 using that verdict. Layer-2 hits
        never republish the layer-2 key.
        """
        if not self._local or self._reads_query_text:
            return None
        assert self._cache is not None and self._scope is not None
        if self._cache.reduced_layers or not self._can_share():
            return None
        signals = compute_layer2_signals(
            query=query if text is None else text,
            entity_roles=entity_roles,
            query_text=query_text,
            variables=variables,
            dropped_qualifiers=dropped_qualifiers,
        )
        key = layer2_key(
            variables=variables,
            entities=entities,
            dates=dates,
            dropped_qualifiers=dropped_qualifiers,
            variable_qualifiers=variable_qualifiers,
            operations=operations,
            sources=sources,
            source_codes=source_codes,
            unit_texts=unit_texts,
            role_contradictions=signals.role_contradictions,
            query_text_qualifier_matches=signals.query_text_qualifier_matches,
            query_text_qualifier_ties=signals.query_text_qualifier_ties,
            query_text_qualifier_readings=signals.query_text_qualifier_readings,
            query_text_qualifier_occurrences=signals.query_text_qualifier_occurrences,
            unsupported_qualifier_phrases=signals.unsupported_qualifier_phrases,
            declared_default_trigger_words=signals.declared_default_trigger_words,
            declared_default_slots_named=signals.declared_default_slots_named,
            written_variable_phrases=signals.written_variable_phrases,
            every_member_axes=signals.every_member_axes,
            query_text_value_source=signals.query_text_value_source,
            sources_alone=sources_alone,
            scope=self._scope,
            separate=separate,
            exclusions=exclusions,
            source_requests=source_requests,
            unread_sources=unread_sources,
            extraction_warnings=extraction_warnings,
            measure_qualifiers=measure_qualifiers,
            open_axes=open_axes,
            stated_scopes=[intake_key_document(intake) for intake in stated_scopes],
        )
        self._layer2_key = key
        if signals.query_text_value_source is not None:
            self._keyed_texts = _held_texts([signals.query_text_value_source], stated_scopes)
        value, self._layer2_lease = await self._acquire(key)
        if value is None:
            return None
        return self._hit_layer2(value, query=query, llm_usage=llm_usage)

    async def lookup_parsed_input(
        self, parsed: ParsedInput, *, stated_scopes: Sequence[ScopeIntake] = ()
    ) -> ResolveResponse | None:
        """Look up layer 2 by a parsed request's input (`parsed_key`) and the scope each
        part is posted with, `stated_scopes`, in part order (`stated_scope.part_scope_intakes`).

        A hit skips binding, keeps the stored echo and spends no
        tokens. The first miss owns the layer-2 lease (`_acquire`).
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

    def _hit_layer2(
        self, value: bytes, *, query: str | None, llm_usage: dict[str, int] | None
    ) -> ResolveResponse:
        self._outcome = "hit layer2"
        return self._restore(
            value,
            query=query,
            extract_skipped=False,
            llm_usage=llm_usage,
            step="response_cache_layer2",
        )

    def hold_samples(self, llm: SupportsLLM) -> SupportsLLM:
        """`llm` handing its reads' second samples to this scope (`SecondSamples.bind`), so
        each read serves its first sample without waiting and no second sample outlives
        the request (`release`)."""
        self._stores_readings = isinstance(llm, LLM) and llm.extraction_store is not None
        return self._samples.bind(llm)

    def note_extraction(self, *agreed: AnyAgreement) -> None:
        """Record the agreements this request's reading rests on: the two samples of its
        exclusion read and the two of its extraction (`entry.raw_text._DoorRead.agreed`).
        The scope settles them when it publishes (`_settle_extraction`). An answer whose
        samples disagreed still reaches layer-1 followers, and layer 2 stores it as usual,
        keyed on the reading itself. Layer 1 stores nothing under the query, so the next
        caller of the wording misses layer 1. Within `llm_memo_ttl_s` its two samples come
        back from the LLM memo, so it gets the same reading."""
        self._agreements = agreed

    def second_sample_usage(self) -> dict | None:
        """What the second samples of this request's served reads cost, which the response's
        `llm_usage` leaves out (`SecondSamples.usage`); complete once `release` returns."""
        return self._samples.usage()

    async def _settle_extraction(self) -> None:
        """Settle the noted agreements once (`clients.llm_clients.settle`), awaiting how each
        second sample ended, with a deadline of `llm_second_sample_settle_s` after the first
        sample was read. The request waits only if it has a layer-1 lease or a sample writes
        to an extraction store. Each second sample logs its outcome, including defects
        (`clients.llm_clients.Agreement`). A fault in settling itself
        is logged at error with its traceback and leaves the reading unjudged. The answer is
        already computed, and only its storage depends on the verdict."""
        if self._settled or not self._agreements:
            return
        self._settled = True
        if self._layer1_lease is None and not self._stores_readings and self.durable is None:
            return
        try:
            self._extraction_agreed = await settle(self._agreements)
        except Exception:
            logger.exception("settling the second samples failed; the reading is unjudged")

    @property
    def extraction_agreed(self) -> bool | None:
        """Whether this request's reading was agreed (`note_extraction`), `None` when
        it extracted nothing (a parsed request, or one a cache hit answered), ended before
        it published, settled nothing (no response cache and no extraction store), or left a
        read unjudged, its second sample cut or failed (`clients.llm_clients.settle`)."""
        return self._extraction_agreed

    @property
    def extraction_agreement(self) -> AnyAgreement | None:
        """The agreement of the served extraction's two samples, noted last
        (`note_extraction`), None before one is noted."""
        return self._agreements[-1] if self._agreements else None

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

    def note_route_unsettled(self) -> None:
        """Mark the request as routed without the router's answer, which keeps its answer
        out of layer 1 (`_publish`)."""
        self._route_unsettled = True

    @property
    def served_unstored(self) -> bool:
        """Whether a lookup served a leader's answer that the leader did not store."""
        return not self._served_storable

    async def observe(self, event: Event) -> None:
        """Take one event of the live stream. Publish the answer once it is complete.

        A request without trailing events publishes layer 2 at `response`, since layer 2
        keys on the reading itself and its followers do not need any agreement. A request
        that stores definition rows publishes it at `done` instead, which `resolve_events`
        observes after its consumer took the `response` and stored the rows. Layer 1
        publishes at `done`, once the reads' second samples have settled
        (`_settle_extraction`). Settling can delay `done` after the `response`
        frame. A request without trailing events stores its response. A bundle request
        records events from `response` on, leaving out place options, which a hit runs again,
        and its bundle is complete only at `done`. The entry and its storability verdict are taken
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
                await self._settle_extraction()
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
            await self._settle_extraction()
            await self._publish(layer=1, final=self._final)

    def _finalise(self, entry: ResolveResponse | tuple[Event, ...]) -> _Final:
        """`entry` with the verdict both layers publish it under, taken where its bytes are
        final (`observe`): storable when it has no fallback, no read cut, a stored verdict
        that allows it where it served a hit, and passes the entry's checks
        (`is_storable`, `is_bundle_storable`). Layer 1 also needs the reading agreed at
        `done` (`_reading_agreed`). A check that raises is logged and stores nothing. An
        inactive scope judges nothing."""
        final = _Final(
            entry,
            storable=False,
            timed_out=self._timed_out or self._served_timed_out,
            degraded_leg=self._degraded_leg or self._served_degraded_leg,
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
        return replace(final, storable=storable)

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
        entry and verdict (`_finalise`), and layer 1 also needs an agreed reading
        (`note_extraction`). Layer 2 abandons its lease when the answer used request text
        absent from the key (`_unkeyed_words`). Entry lifetime comes from the
        generation stamp captured before lookup.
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
                self._extraction_agreed is True
                and final.storable
                and not self._route_unsettled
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
            entry, size = final.encoded
            if self._recovery_key is not None and answer is not None:
                assert self.durable is not None
                generation, key = self._recovery_key
                if self.durable.memo.last_generation == generation:
                    await self._cache.retain_for_recovery(
                        key, answer, size, max_age_s=self._stamp.max_age_s
                    )
            await self._cache.publish(
                lease,
                entry,
                size,
                storable=final.storable
                # Without a purge generation we can only serve current waiters.
                and (self.durable is None or not self.durable.unavailable)
                and (layer == 2 or (self._reading_agreed() and not self._route_unsettled)),
                timed_out=final.timed_out,
                degraded_leg=final.degraded_leg,
                max_age_s=self._stamp.max_age_s,
            )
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

    def _reading_agreed(self) -> bool:
        """Whether layer 1 may store under the query: no agreement was noted, or all
        settled agreed."""
        return not self._agreements or self._extraction_agreed is True

    async def release(self) -> None:
        """Cancel and await every second sample still running, then abandon unpublished
        leases to wake all waiters. Called from `finally`, so it runs on every exit.

        Safe after `observe` has published, which clears the published leases.
        """
        try:
            await self._samples.aclose()
        finally:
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
        (`spec_id.note_offers`) before it is sent, so a consumer that stores definition rows
        (`definition_rows.definitions_first`) confirms them as the leader's listing named
        them. Every offered id a cached answer carries is the leader's listing's own: neither
        cached door, raw text or parsed, takes a posted `OfferedRef`.
        """
        if route_frame and response.route is not None and response.route.mode == "offer":
            yield RouteEvent.of(response.route, trace_id=response.diagnostics.trace_id)
        replayed = ResponseEvent(response=response)
        note_offers(offered_refs(replayed))
        yield replayed
        if self._replay is not None:
            for event in self._replay.trailing:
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
            counts_bound_options=counts_bound_options(),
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
