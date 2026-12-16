"""Memoise `options_population` by identity shape, slots, role keys, and named dataset
across one surface.

The key has the role keys the identity binds entities under, which elect the role
class, and excludes the entities, because anchors do not change a `StatVar` population.
Each entry includes the graph-generation stamp and expires at its `max_age_s`.
a generation change clears the memo. The key also has the read identity of the
caller's reader (`dfo_data_tools.indexes.binding.read_identity.ReadIdentity`): its backends, its
generation stamp key, the bound catalogue build, and whether that build's walk table
answers for the bound release, which a release serving the same views from another
import can change. This bounds possible staleness while avoiding repeated graph
enumeration, which takes 2.6 to 5.3 seconds and about 110 round trips for some
populations.

Single-flight derivation is per key. A miss derives on `_POPULATION_FLIGHTS`
under its deadline, `request_timeout_s` from when it starts, so the request
that starts it bounds only its wait.
Callers share the result or exception. Failures are never stored. Every caller
runs in `asyncio.to_thread`, so a waiting caller occupies a worker thread unless
`deadline` bounds its wait or `join_inflight=False` raises `PopulationInFlight`.
The derivation always completes and publishes, even after every caller times out.

One memo is built per `search_surface` lifespan because populations use the
caller's `dfo_data_tools.materialise.reads.graph.GraphReader`. With no memo, derivation runs directly,
without lookup or single-flight bookkeeping.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Final

import rfc8785
from pydantic import JsonValue

import dfo_apis.search.runtime.config as config  # module-attribute access for runtime-resolved values
from dfo_apis.search.families.values.measure_election import identity_query
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.resolve.options.population import OptionsPopulation, options_population
from dfo_data_tools.indexes.binding.read_identity import ReadIdentity, reader_identity
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.views.members import family_query_digest
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.single_flight_cache import AlreadyInFlight, SingleFlightCache

_FOLLOWER_DEADLINE_EXCEEDED_DETAIL = (
    "population memo: caller deadline elapsed while the derivation was still running"
)

_POPULATION_FLIGHT_WORKERS: Final[int] = 8
"""Threads that run shared population derivations, process-wide: the place-options prefetch
pool's four plus as many /options requests."""

_POPULATION_FLIGHTS: Final = ThreadPoolExecutor(
    max_workers=_POPULATION_FLIGHT_WORKERS, thread_name_prefix="options-population"
)
"""Runs every memo's derivations. No caller of the memo runs on it, so a caller waiting for a
derivation never holds the thread that derivation needs."""


def _population_key(identity: BaseIdentity) -> str:
    """sha256 of the RFC 8785 (JCS) canonical JSON of `identity`'s shape, slots, and the
    digest of its `identity_query` (`family_query_digest`), which includes the role keys,
    the dataset and the source scope the query elects under. These are the fields
    `options_population` reads. It deliberately excludes the entities bound under each role
    key (see the module docstring). It has the bound release's content key
    (`served_content_key`), whose DFO variables a member walk reads."""
    document: dict[str, JsonValue] = {
        "shape": identity.shape.model_dump(mode="json", exclude_none=True),
        "slots": [slot.model_dump(mode="json") for slot in identity.slots],
        "query": family_query_digest(identity_query(identity)).hex(),
        "release": served_content_key(),
    }
    canonical = rfc8785.dumps(document)
    return hashlib.sha256(canonical).hexdigest()


class PopulationInFlight(Exception):
    """Raised by `get_or_derive(join_inflight=False)` when the key is
    already claimed by another caller's derivation -- no wait, no slot
    touched. See `get_or_derive`'s docstring for who raises this and
    why."""


class OptionsPopulationMemo:
    """Bounded, generation-keyed, single-flight cache of `OptionsPopulation`.

    Defaults come from `SEARCH_OPTIONS_POPULATION_CACHE_*` and
    `time.monotonic`. `max_entries` must be at least 1. Disabled mode derives
    directly without lookup or storage. Each call captures one generation
    stamp. Its key partitions in-flight work and its `max_age_s` sets entry
    lifetime. `stats()` and `clear()` support generation-provider hooks.
    """

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        max_entries: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        generation: GenerationProvider = UNKNOWN_GENERATION,
    ) -> None:
        self._enabled = (
            config.settings().options_population_cache_enabled if enabled is None else enabled
        )
        max_entries = (
            config.settings().options_population_cache_max_entries
            if max_entries is None
            else max_entries
        )
        if max_entries < 1:
            raise ValueError(f"max_entries must be at least 1, got {max_entries!r}")
        self._cache: SingleFlightCache[tuple[ReadIdentity, str], OptionsPopulation] = (
            SingleFlightCache(
                maxsize=max_entries,
                flight_timeout_s=config.settings().request_timeout_s,
                executor=_POPULATION_FLIGHTS,
                generation=generation,
                clock=clock,
                timeout_message=_FOLLOWER_DEADLINE_EXCEEDED_DETAIL,
            )
        )

    def get_or_derive(
        self,
        identity: BaseIdentity,
        graph: GraphReader,
        *,
        deadline: float | None = None,
        join_inflight: bool = True,
    ) -> OptionsPopulation:
        """Return the cached population or derive it on a miss, keyed on the identity's
        population key (`_population_key`) and the read identity of `graph`.

        Derivation refusals and infrastructure errors propagate and are never
        stored. `deadline` bounds this caller's wait, whether it started the
        derivation or joined it. Its expiry raises `TimeoutError` while the
        derivation completes under its deadline. Disabled, `deadline` bounds
        the graph walk, whose expiry raises `MemberReadDeadline`. With
        `join_inflight=False`, a cache hit returns normally, a free key can be
        claimed, and an occupied key raises `PopulationInFlight` without
        waiting. Place-options prefetch uses this to preserve worker capacity.
        """
        if not self._enabled:
            return options_population(identity, graph, deadline=deadline)

        read = reader_identity(graph)
        try:
            return self._cache.get_or_fetch(
                (read, _population_key(identity)),
                lambda flight_deadline: options_population(
                    identity, graph, deadline=flight_deadline
                ),
                deadline=deadline,
                join_inflight=join_inflight,
            )
        except AlreadyInFlight as exc:
            raise PopulationInFlight(*exc.args) from exc

    def stats(self) -> Mapping[str, int]:
        """Hit/miss/eviction counters plus the current entry count, for the
        `dfo_data_tools.platform.generation` provider to read on registration (elsewhere)."""
        return self._cache.stats()

    def clear(self) -> None:
        """Drops every stored entry and the bookkeeping for every in-flight slot (never the owner's derivation itself, which always runs
        to completion). Called by the `dfo_data_tools.platform.generation` provider on a token
        change once this memo is registered (elsewhere)."""
        self._cache.clear()
