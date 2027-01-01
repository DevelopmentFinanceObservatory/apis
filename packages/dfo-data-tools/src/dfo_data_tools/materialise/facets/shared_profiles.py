"""The process's facet profile caches, one per source, reference-counted and shared by every
surface.

The token is part of the source, so surfaces with different credentials never share a cache. The
last release blocks for up to `FLIGHT_TIMEOUT_S`, so an async caller runs it off the event loop.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph import (
    OriginGraphClient,
)
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    ARCS_CACHE_SIZE,
    LABEL_TYPE_CACHE_SIZE,
    OBS_CACHE_SIZE,
    OBS_PROPERTIES_CACHE_SIZE,
    build_graph_client,
)
from dfo_data_tools.materialise.facets.facet_profile import (
    FLIGHT_TIMEOUT_S,
    MAX_BYTES,
    PROFILE_CACHE_MAXSIZE,
    FacetProfileCache,
    ProfileBreadth,
)
from dfo_data_tools.platform.generation.protocol import GenerationProvider

if TYPE_CHECKING:
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)

PROFILE_WORKERS = 16
FACET_READ_WORKERS = 16


@dataclass(frozen=True, slots=True)
class ProfileSource:
    """Where profile flights read, and as whom. Each address is an API root including `/core/api`.

    `token` is compared, so one cache serves one credential, and is left out of the logged repr.
    """

    graph_base_url: str
    sdmx_base_url: str
    un_base_url: str
    token: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        for name in ("graph_base_url", "sdmx_base_url", "un_base_url"):
            object.__setattr__(self, name, getattr(self, name).rstrip("/"))


@dataclass(frozen=True, slots=True, eq=False)
class SharedProfiles:
    """Use `acquire_shared_profiles` and `release_shared_profiles`."""

    cache: FacetProfileCache
    source: ProfileSource
    generation: GenerationProvider
    executor: ThreadPoolExecutor
    reads: ThreadPoolExecutor
    graph: OriginGraphClient
    availability: SdmxClient

    def breadth(self, coverage: Callable[[], CoverageSnapshot]) -> ProfileBreadth:
        return ProfileBreadth(profiles=self.cache, coverage=coverage)


def _build(*, source: ProfileSource, generation: GenerationProvider) -> SharedProfiles:
    graph = build_graph_client(
        base_url=source.graph_base_url,
        token=source.token,
        generation=generation,
        un_base_url=source.un_base_url,
        un_availability=SdmxClient(base_url=source.un_base_url),
        label_cache_size=LABEL_TYPE_CACHE_SIZE,
        type_cache_size=LABEL_TYPE_CACHE_SIZE,
        arcs_cache_size=ARCS_CACHE_SIZE,
        obs_properties_cache_size=OBS_PROPERTIES_CACHE_SIZE,
        obs_cache_size=OBS_CACHE_SIZE,
    )
    availability = SdmxClient(base_url=source.sdmx_base_url, token=source.token)
    executor = ThreadPoolExecutor(max_workers=PROFILE_WORKERS, thread_name_prefix="profile")
    reads = ThreadPoolExecutor(max_workers=FACET_READ_WORKERS, thread_name_prefix="profile-facets")
    cache = FacetProfileCache(
        graph=graph,
        availability=availability,
        executor=executor,
        reads=reads,
        generation=generation,
        flight_timeout_s=FLIGHT_TIMEOUT_S,
        maxsize=PROFILE_CACHE_MAXSIZE,
        max_bytes=MAX_BYTES,
    )
    return SharedProfiles(
        cache=cache,
        source=source,
        generation=generation,
        executor=executor,
        reads=reads,
        graph=graph,
        availability=availability,
    )


def _close(shared: SharedProfiles) -> None:
    # Running flights and reads end by their deadline, so the wait is bounded by the same figure.
    def drain() -> None:
        shared.executor.shutdown(wait=True, cancel_futures=True)
        shared.reads.shutdown(wait=True, cancel_futures=True)

    draining = threading.Thread(target=drain, name="profile-shutdown", daemon=True)
    draining.start()
    draining.join(FLIGHT_TIMEOUT_S)
    if draining.is_alive():
        logger.warning(
            "a facet profile flight still runs %.0f s after shutdown; closing its clients",
            FLIGHT_TIMEOUT_S,
        )
    shared.availability.close()
    shared.graph.close()


type _SourceKey = tuple[ProfileSource, int]
"""A held cache keeps its generation alive, so the identity cannot be reused while the key is held.
"""

_lock = threading.Lock()
held_profiles: dict[_SourceKey, tuple[SharedProfiles, int]] = {}


def _held_sources() -> list[ProfileSource]:
    return [shared.source for shared, _count in held_profiles.values()]


def acquire_shared_profiles(
    *, source: ProfileSource, generation: GenerationProvider
) -> SharedProfiles:
    key = (source, id(generation))
    with _lock:
        held = held_profiles.get(key)
        if held is None:
            shared, count = _build(source=source, generation=generation), 0
        else:
            shared, count = held
        held_profiles[key] = (shared, count + 1)
        if held is None:
            logger.info("facet profile caches held: %s", _held_sources())
    return shared


def release_shared_profiles(shared: SharedProfiles) -> None:
    """Raises `RuntimeError` for a stale or extra release."""
    key = (shared.source, id(shared.generation))
    with _lock:
        held = held_profiles.get(key)
        if held is None or held[0] is not shared:
            raise RuntimeError(
                "release_shared_profiles() called on a facet profile cache that "
                "acquire_shared_profiles() never returned, or more times than it was acquired"
            )
        count = held[1] - 1
        if count:
            held_profiles[key] = (shared, count)
            return
        del held_profiles[key]
        logger.info("facet profile caches held: %s", _held_sources())
    _close(shared)
