"""Memoise `options_population` across one surface.

Anchors do not change a population, so the key leaves out entities. Flights run on a separate pool,
so a caller that waits never holds the thread its derivation needs. Failures are never stored, and a
derivation completes and publishes even after every caller times out.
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
from dfo_data_tools.indexes.binding.read_identity import ReadIdentity, reader_identity
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.views.members import family_query_digest
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.single_flight_cache import SingleFlightCache
from search.engine.options.population import OptionsPopulation, options_population

_FOLLOWER_DEADLINE_EXCEEDED_DETAIL = (
    "population memo: caller deadline elapsed while the derivation was still running"
)

_POPULATION_FLIGHT_WORKERS: Final[int] = 8
_POPULATION_FLIGHTS: Final = ThreadPoolExecutor(
    max_workers=_POPULATION_FLIGHT_WORKERS, thread_name_prefix="options-population"
)
"""No caller of the memo runs on it, so waiting cannot starve a derivation."""


def _population_key(identity: BaseIdentity) -> str:
    """The key over what `options_population` reads, leaving out the bound entities. It has the
    release content key because a member walk reads the release's DFO variables.
    """
    document: dict[str, JsonValue] = {
        "shape": identity.shape.model_dump(mode="json", exclude_none=True),
        "slots": [slot.model_dump(mode="json") for slot in identity.slots],
        "query": family_query_digest(identity_query(identity)).hex(),
        "release": served_content_key(),
    }
    canonical = rfc8785.dumps(document)
    return hashlib.sha256(canonical).hexdigest()


class OptionsPopulationMemo:
    """Bounded, generation-keyed, single-flight cache of `OptionsPopulation`. Disabled mode derives
    directly.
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
    ) -> OptionsPopulation:
        """Return the cached population or derive it on a miss.

        Errors propagate and are never stored. `deadline` bounds this caller's wait, raising
        `TimeoutError` while the derivation carries on. Disabled, it bounds the graph walk, raising
        `MemberReadDeadline`.
        """
        if not self._enabled:
            return options_population(identity, graph, deadline=deadline)

        read = reader_identity(graph)
        return self._cache.get_or_fetch(
            (read, _population_key(identity)),
            lambda flight_deadline: options_population(identity, graph, deadline=flight_deadline),
            deadline=deadline,
        )

    def stats(self) -> Mapping[str, int]:
        return self._cache.stats()

    def clear(self) -> None:
        """Drop every stored entry and in-flight slot. A running derivation still completes."""
        self._cache.clear()
