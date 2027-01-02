"""The reads a variable's availability takes for the node door's card.

Reads outlive the request that starts them: the request waits until its deadline, and they run on to
a detached bound and fill the caches. Node facts are read in chunks, so a scope of thousands of
places converges across requests. A failed read stores nothing and leaves a transient gap. Every
wait is awaited on the event loop, so a waiting caller occupies no thread.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.graph.nodes.availability import (
    UNAVAILABLE,
    AvailabilityRead,
    HeldFacets,
    ReadTargets,
    build_availability,
    held_facets,
)
from dfo_apis.graph.reader import GraphNodeReader
from dfo_apis.graph.reads.deps import DcpExecutorSaturated, DcpExecutorShutDown
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.arcs import display_name
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.entity_resolution.kinds import classify
from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy
from dfo_data_tools.indexes.entity_resolution.types import Kind
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.materialise.facets.facet_profile import FacetProfile, ProfileOutcome
from dfo_data_tools.materialise.facets.national_currency import read_national_currencies
from dfo_data_tools.materialise.vocabulary.errors import UpstreamResponseError
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache

if TYPE_CHECKING:
    from dfo_apis.graph.reads.deps import GraphDeps
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)

LABELS_GAP = "stat_var.availability.labels"
NATIONAL_CURRENCY_GAP = "stat_var.availability.national_currency"
PLACE_KINDS_GAPS = ("stat_var.availability.summary.places", "stat_var.availability.sources.places")
_FACTS: tuple[str, ...] = ("name", "typeOf")
_NATIONAL_CURRENCIES_KEY = "national_currencies"
_READ_FAILURES = (
    GraphReadError,
    UpstreamResponseError,
    TimeoutError,
    DcpExecutorSaturated,
    DcpExecutorShutDown,
)


@dataclass(frozen=True, slots=True)
class NodeFacts:
    """A node the graph does not have has neither."""

    name: str | None
    types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FactsRead:
    facts: dict[str, NodeFacts]
    complete: bool


class CardReadCaches:
    """The driver slots belong to the event loop that first waits on them, so one object serves one
    loop.
    """

    def __init__(
        self,
        *,
        graph: GraphNodeReader,
        executor: Executor,
        drivers: int,
        generation: GenerationProvider,
        maxsize: int,
        chunk_size: int,
        chunk_timeout_s: float,
        detached_timeout_s: float,
    ) -> None:
        self._graph = graph
        self._drivers = ThreadPoolExecutor(
            max_workers=drivers, thread_name_prefix="graph-card-reads"
        )
        # One slot per driver thread, so a submitted driver never waits in the pool's queue.
        self._driver_slots = asyncio.BoundedSemaphore(drivers)
        self._chunk_size = chunk_size
        self._detached_timeout_s = detached_timeout_s
        self._currencies: SingleFlightCache[str, dict[str, str]] = SingleFlightCache(
            maxsize=1,
            flight_timeout_s=detached_timeout_s,
            executor=executor,
            generation=generation,
        )
        self._facts: SingleFlightCache[_FactsKey, NodeFacts] = SingleFlightCache(
            maxsize=maxsize,
            flight_timeout_s=chunk_timeout_s,
            executor=executor,
            generation=generation,
        )

    def close(self) -> None:
        """Close the DCP-read executor first, so each driver ends at its next chunk."""
        self._drivers.shutdown(wait=True, cancel_futures=True)

    async def national_currencies(self, *, deadline: float) -> dict[str, str]:
        """Raises a read's failure, the executor's refusal, or `TimeoutError` at `deadline` while
        the read runs on.
        """
        return await self._currencies.aget_or_fetch(
            _NATIONAL_CURRENCIES_KEY,
            lambda flight_deadline: read_national_currencies(self._graph, deadline=flight_deadline),
            deadline=deadline,
        )

    async def node_facts(self, dcids: Sequence[str], *, deadline: float) -> FactsRead:
        """Facts of `dcids` read by `deadline`. The driver runs on after it and fills the cache."""
        wanted = list(dict.fromkeys(dcids))
        release = served_content_key()
        found = {
            dcid: facts
            for (dcid, _release), facts in self._facts.cached_many(
                [(dcid, release) for dcid in wanted]
            ).items()
        }
        missing = [(dcid, release) for dcid in wanted if dcid not in found]
        if not missing:
            return FactsRead(facts=found, complete=True)
        try:
            async with asyncio.timeout(max(deadline - time.monotonic(), 0.0)):
                await self._driver_slots.acquire()
        except TimeoutError:
            return FactsRead(facts=found, complete=False)
        # A free slot is taken without yielding, so the timeout above never fires for it.
        if time.monotonic() >= deadline:
            self._driver_slots.release()
            return FactsRead(facts=found, complete=False)
        lock = threading.Lock()
        stop = time.monotonic() + self._detached_timeout_s

        def drive() -> None:
            # A detached job logs its failure, since no caller may be left to see it.
            try:
                for chunk in itertools.batched(missing, self._chunk_size):
                    if time.monotonic() >= stop:
                        return
                    read = self._facts.get_or_fetch_many(
                        list(chunk), self._read_facts, deadline=stop
                    )
                    with lock:
                        found.update((dcid, facts) for (dcid, _release), facts in read.items())
            except Exception:
                logger.warning("Variable card's name and type read stopped", exc_info=True)

        try:
            # The driver's flights read under the caller's bound origin catalogue.
            driver = asyncio.wrap_future(submit_with_context(self._drivers, drive))
        except RuntimeError:
            # `ThreadPoolExecutor.submit` raises a bare `RuntimeError` after `close`.
            self._driver_slots.release()
            return FactsRead(facts=found, complete=False)
        # The slot frees when the driver ends, whether or not this caller waits.
        driver.add_done_callback(lambda _driver: self._driver_slots.release())
        await asyncio.wait([driver], timeout=max(deadline - time.monotonic(), 0.0))
        with lock:
            facts = dict(found)
        return FactsRead(facts=facts, complete=len(facts) == len(wanted))

    def _read_facts(self, keys: list[_FactsKey], deadline: float) -> dict[_FactsKey, NodeFacts]:
        dcids = [dcid for dcid, _release in keys]
        arcs = self._graph.node_arcs_many(dcids, properties=_FACTS, deadline=deadline)
        return {key: _facts(key[0], arcs.get(key[0])) for key in keys}


type _FactsKey = tuple[str, str]


def _facts(dcid: str, arcs: Mapping[str, tuple[str, ...]] | None) -> NodeFacts:
    if arcs is None:
        return NodeFacts(name=None, types=())
    return NodeFacts(name=display_name(arcs.get("name", ()), dcid), types=arcs.get("typeOf", ()))


@dataclass(frozen=True, slots=True)
class ProfileRead:
    """A variable whose profile missed has no `held` entry."""

    profiles: Mapping[str, ProfileOutcome]
    held: Mapping[str, HeldFacets]
    catalogue: Catalogue
    coverage: CoverageSnapshot
    caches: CardReadCaches

    @property
    def coverage_build(self) -> str:
        return self.coverage.manifest.build_id


async def read_profiles(
    deps: GraphDeps, stat_vars: Collection[str], *, deadline: float
) -> ProfileRead | None:
    """`None` when the surface has no profile cache."""
    if deps.profile_cache is None or deps.card_reads is None:
        return None
    catalogue = current_catalogue()
    coverage = deps.coverage.snapshot()
    profiles = await deps.profile_cache.aprofiles(
        stat_vars, catalogue=catalogue, coverage=coverage, deadline=deadline
    )
    held = {
        stat_var: held_facets(
            stat_var=stat_var, profile=profile, coverage=coverage.index, catalogue=catalogue
        )
        for stat_var, profile in profiles.items()
        if isinstance(profile, FacetProfile)
    }
    return ProfileRead(
        profiles=profiles,
        held=held,
        catalogue=catalogue,
        coverage=coverage,
        caches=deps.card_reads,
    )


@dataclass(frozen=True, slots=True)
class _Inputs:
    currencies: dict[str, str] | None
    facts: FactsRead


async def _read_inputs(
    caches: CardReadCaches, *, named: set[str], places: set[str], deadline: float
) -> _Inputs:
    async def currencies() -> dict[str, str] | None:
        if not places:
            return {}
        try:
            return await caches.national_currencies(deadline=deadline)
        except _READ_FAILURES:
            logger.warning("Variable card's national-currency read failed", exc_info=True)
            return None

    ordered = [*sorted(named), *sorted(places - named)]
    read_currencies, facts = await asyncio.gather(
        currencies(), caches.node_facts(ordered, deadline=deadline)
    )
    return _Inputs(currencies=read_currencies, facts=facts)


async def read_availability(
    read: ProfileRead,
    *,
    code_index: CodeIndex,
    membership: MembershipPolicy | None,
    deadline: float,
) -> dict[str, AvailabilityRead]:
    targets = {sv: held.targets for sv, held in read.held.items()}
    named = {dcid for found in targets.values() for dcid in found.named}
    places = {dcid for found in targets.values() for dcid in found.places}
    inputs = await _read_inputs(read.caches, named=named, places=places, deadline=deadline)
    facts = inputs.facts.facts
    labels = {dcid: fact.name for dcid, fact in facts.items() if fact.name is not None}
    kinds: dict[str, Kind] = {
        place: classify(
            dcid=place, types=facts[place].types, code_index=code_index, membership=membership
        )
        for place in places
        if place in facts
    }
    built = dict.fromkeys(read.profiles, UNAVAILABLE)
    for stat_var, found in targets.items():
        kinds_read = found.places <= kinds.keys()
        availability = build_availability(
            held=read.held[stat_var],
            catalogue=read.catalogue,
            parties=code_index.parties,
            national_currencies=inputs.currencies or {},
            place_kind=kinds.__getitem__ if kinds_read else None,
            labels=labels,
        )
        built[stat_var] = _degraded(availability, found, inputs)
    return built


def _degraded(read: AvailabilityRead, found: ReadTargets, inputs: _Inputs) -> AvailabilityRead:
    facts = inputs.facts.facts
    gaps = list(read.gaps)
    if not found.named <= facts.keys():
        gaps.append(LABELS_GAP)
    if not found.places <= facts.keys():
        gaps.extend(PLACE_KINDS_GAPS)
    if found.places and inputs.currencies is None:
        gaps.append(NATIONAL_CURRENCY_GAP)
    if len(gaps) == len(read.gaps):
        return read
    return AvailabilityRead(availability=read.availability, gaps=tuple(gaps), transient=True)
