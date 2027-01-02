"""Coordinate the two-layer response cache.

`CacheScope` sequences lookups, writes and release, and callers do not re-check `active`. Layer 1 is
looked up before layer 2, which prevents a lease-order cycle.
"""

from __future__ import annotations

import logging
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.binding.binders.fallback import Fallbacks
from dfo_apis.search.models.request import (
    ParsedInput,
    ResolveRequest,
)
from dfo_apis.search.models.response import (
    ResolveResponse,
)
from dfo_apis.search.reading.matches.stated_scope import intake_key_document, without_scope_phrases
from dfo_apis.search.reading.words.role_text import (
    parsed_role_query,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.budgets.deadline import await_bounded
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.runtime.response_cache import Lease, ResponseCache
from dfo_apis.search.scope.state import ScopeIntake
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from search.engine.entry.parsed_fields import parsed_bind_query
from search.engine.envelope import _terminal_events, now_ms
from search.engine.events import DoneEvent, Event, ResponseEvent, RouteEvent
from search.engine.response_cache_keys import (
    from_entry,
    is_storable,
    layer1_key,
    parsed_key,
    scope_document,
    to_entry,
)

logger = logging.getLogger(__name__)

MAX_PLAIN_ENTRY_BYTES = 8 * 1024 * 1024
"""Bytes before compression, which is what one hit loads into memory. The cache's caps count
compressed bytes.
"""

# An answer repeats its keys and names, so the fastest level packs it well.
_COMPRESSION_LEVEL = 1

type NotStored = Literal["timed_out", "degraded_leg", "read_cut", "size", "not_cacheable"]

_NO_USAGE = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


@dataclass(frozen=True)
class _Final:
    """A request's final cache entry and the verdict both layers publish it under."""

    response: ResolveResponse
    refused: NotStored | None
    timed_out: bool
    degraded_leg: bool
    row_identities: bool = False

    @cached_property
    def encoded(self) -> tuple[bytes, int]:
        return to_entry(self.response, row_identities=self.row_identities)

    @cached_property
    def compressed(self) -> bytes:
        """Compressed once, so both layers publish one object and the cache charges it once."""
        return zlib.compress(self.encoded[0], _COMPRESSION_LEVEL)

    @property
    def fits(self) -> bool:
        return self.encoded[1] <= MAX_PLAIN_ENTRY_BYTES


def _folded(text: str) -> str:
    return " ".join(text.split())


def _held_texts(texts: Iterable[str], stated_scopes: Sequence[ScopeIntake]) -> frozenset[str]:
    """Each text as given and without the provider phrases its stated scope reads, as the part's
    pass reads it.
    """
    given = set(texts)
    stripped = {without_scope_phrases(text, intake) for text in given for intake in stated_scopes}
    return frozenset(_folded(text) for text in given | stripped if text)


def _parsed_texts(parsed: ParsedInput, stated_scopes: Sequence[ScopeIntake]) -> frozenset[str]:
    """The texts in the layer-2 key, which excludes the user's message and included entries."""
    return _held_texts(
        (
            text
            for part in parsed.parts
            for text in (parsed_role_query(part), parsed_bind_query(part))
        ),
        stated_scopes,
    )


class CacheScope:
    """One request's access to the two-layer response cache. Inactive methods return None.

    An answer that read text absent from its layer-2 key abandons that lease, so no other wording is
    served it. A request served by a fallback binder, or that cut a read on the fail-open budget,
    stores nothing. Layer 1 keys a raw_text query on its expected reader and stores only if that
    reader read it; layer 2 keys parsed requests alone. Layer 2 publishes at the `ResponseEvent`,
    layer 1 at the `DoneEvent`.
    """

    def __init__(
        self,
        cache: ResponseCache | None,
        *,
        request: ResolveRequest,
        identity_version: IdentityVersion,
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
        skills_index_incomplete: bool,
        generation: GenerationProvider = UNKNOWN_GENERATION,
        studio_routing: bool = False,
    ) -> None:
        self._cache = cache
        self._skills_index_incomplete = skills_index_incomplete
        self._fallbacks = fallbacks
        self._request_reads = request_reads
        self._start_ms = start_ms
        self._deadline = deadline
        # Read once, so one stamp gives the key and the maximum age.
        self._stamp = generation.stamp()
        conversion = current_conversion_catalogue()
        origin = current_catalogue()
        self.active = (
            cache is not None
            and config.settings().response_cache_enabled
            and request.input.kind in ("raw_text", "parsed")
        )
        # Read once, so the key and the stored bytes agree.
        self._row_identities = cache is not None and cache.row_identities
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
                engine_model=config.settings().engine_model,
                move_decision_model=config.settings().move_decision_model,
                seed=seed,
                today=today,
                graph_generation=self._stamp.key,
                coverage_stamp=coverage.stamp,
                conversion_catalogue=conversion.revision if conversion is not None else None,
                origin_catalogue=origin.build_id,
                un_system_enabled=origin.un_system_enabled,
                studio_routing=studio_routing,
                row_identities=self._row_identities,
                profile=answer_profile.current(),
                identity_version=identity_version,
            )
            if self.active
            else None
        )
        self._layer1_lease: Lease | None = None
        self._layer1_reader: str | None = None
        self._layer2_lease: Lease | None = None
        self._keyed_texts: frozenset[str] = frozenset()
        self._timed_out = False
        self._degraded_leg = False
        self._served_timed_out = False
        self._served_degraded_leg = False
        self._served_storable = True
        self._final: _Final | None = None
        self._oversized = False
        self._outcome: str = "inactive" if not self.active else "miss"

    @property
    def outcome(self) -> str:
        """Per-request, since global counters could not tell concurrent outcomes apart."""
        return self._outcome

    @property
    def not_stored(self) -> NotStored | None:
        """Why a `miss`'s answer is not kept. None when it is kept, served from cache, or this
        request could not store an answer that passed its checks.
        """
        if not self.active or self._outcome != "miss" or self._final is None:
            return None
        return self._final.refused or ("size" if self._oversized else None)

    async def _acquire(self, key: str) -> tuple[bytes | None, Lease | None]:
        """Return `key`'s compressed value, or None with the leader lease.

        A follower past its deadline proceeds unleased (`(None, None)`) and cannot publish. If the
        leader abandons, followers bid again, so only one redoes the pipeline.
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
        """Look up layer 1 by normalised query and expected reader. The first miss takes the lease."""
        self._layer1_reader = reader
        if not self.active:
            return None
        assert self._scope is not None
        value, self._layer1_lease = await self._acquire(
            layer1_key(query=query, reader=reader, scope=self._scope)
        )
        return self._hit(zlib.decompress(value), query=query) if value is not None else None

    async def note_reader(self, reader: str) -> None:
        """A different reader, such as a fallback, abandons the layer-1 lease, so its answer is
        never stored under another reader's key.
        """
        if self._layer1_lease is None or reader == self._layer1_reader:
            return
        assert self._cache is not None
        lease, self._layer1_lease = self._layer1_lease, None
        try:
            await self._cache.abandon(lease)
        except Exception:
            logger.exception("response cache abandon failed")

    def _hit(self, value: bytes, *, query: str) -> ResolveResponse:
        """Lookups decompress and load on the event loop, so the process has one expanded entry at a
        time.
        """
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
        """Look up layer 2 by the parsed input and each part's stated scope, in part order. The
        first miss takes the lease.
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
        self._outcome = "hit layer2"
        return self._restore(
            zlib.decompress(value),
            query=None,
            extract_skipped=False,
            llm_usage=dict(_NO_USAGE),
            step="response_cache_layer2",
        )

    def note_health(self, *, timed_out: bool = False, degraded_leg: bool = False) -> None:
        """Flags stay set once set. Neither reaches the wire."""
        self._timed_out = self._timed_out or timed_out
        self._degraded_leg = self._degraded_leg or degraded_leg

    @property
    def served_unstored(self) -> bool:
        return not self._served_storable

    async def observe(self, event: Event) -> None:
        """Publish the answer once it is complete.

        Followers always get the answer, since storability controls storage, not delivery. A hit
        includes the leader's verdict, because degraded status is not in the bytes.
        """
        if isinstance(event, ResponseEvent):
            self._final = self._finalise(event.response)
            await self._publish(layer=2, final=self._final)
        elif isinstance(event, DoneEvent) and self._final is not None:
            await self._publish(layer=1, final=self._final)

    def _finalise(self, response: ResolveResponse) -> _Final:
        """A storability check that raises is logged and stores nothing."""
        timed_out = self._timed_out or self._served_timed_out
        degraded_leg = self._degraded_leg or self._served_degraded_leg
        final = _Final(
            response,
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
                and is_storable(
                    response,
                    timed_out=self._timed_out,
                    degraded_leg=self._degraded_leg,
                    refused_at_build=self._refused_at_build,
                    skills_index_incomplete=self._skills_index_incomplete,
                )
            )
        except Exception:
            logger.exception("response cache verdict failed; serving the fresh answer uncached")
            return final
        if storable:
            return replace(final, refused=None)
        if timed_out:
            return replace(final, refused="timed_out")
        if degraded_leg:
            return replace(final, refused="degraded_leg")
        return replace(final, refused="read_cut") if self._request_reads.cut else final

    async def _publish(self, *, layer: Literal[1, 2], final: _Final) -> None:
        """Cache errors are logged and never reach the pipeline. An oversized answer still reaches
        followers. Layer 2 abandons its lease when the answer used text absent from the key.
        """
        if not self.active:
            return
        assert self._cache is not None
        lease = self._layer1_lease if layer == 1 else self._layer2_lease
        if lease is None:
            return
        try:
            if layer == 2 and self._unkeyed_words():
                self._layer2_lease = None
                await self._cache.abandon(lease)
                return
            entry = final.compressed
            storable = final.refused is None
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
        return [
            text for text in self._request_reads.words if _folded(text) not in self._keyed_texts
        ]

    async def release(self) -> None:
        """Abandon unpublished leases to wake waiters. Called from `finally`."""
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
        return from_entry(
            entry,
            query=query,
            extract_skipped=extract_skipped,
            start_ms=self._start_ms,
            llm_usage=llm_usage,
            timing_by_step={step: elapsed},
        )

    def hit_events(self, response: ResolveResponse, *, offers_route: bool = False) -> list[Event]:
        """The events a cache hit sends. With `offers_route` (layer 1 only), a `RouteEvent` comes
        first, since layer 2 reuses one already sent.
        """
        route = response.route
        offer = (
            [RouteEvent.of(route, trace_id=response.diagnostics.trace_id)]
            if offers_route and route is not None and route.mode == "offer"
            else []
        )
        return [
            *offer,
            *_terminal_events(
                response,
                timed_out=self._served_timed_out,
                degraded_leg=self._served_degraded_leg,
            ),
        ]
