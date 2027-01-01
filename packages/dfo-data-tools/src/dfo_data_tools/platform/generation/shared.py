"""Reference-counted process-wide `GraphGeneration`.

The first acquire reads the source synchronously, so async callers use `asyncio.to_thread`.
"""

from __future__ import annotations

from collections.abc import Callable

import httpx

from dfo_data_tools.platform.generation.build import build_from_env
from dfo_data_tools.platform.generation.protocol import CatalogueBuilds, ReleaseRevisions
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.serving_revision import Credentials
from dfo_data_tools.platform.runtime.singleton import RefCountedSingleton


def _build(
    *,
    catalogue: CatalogueBuilds,
    release: ReleaseRevisions | None,
    expected_graph_base: str | None,
    transport: httpx.BaseTransport | None,
    credentials_factory: Callable[[], Credentials] | None,
) -> GraphGeneration:
    instance = build_from_env(
        catalogue=catalogue,
        release=release,
        expected_graph_base=expected_graph_base,
        transport=transport,
        credentials_factory=credentials_factory,
    )
    instance.refresh_now()
    return instance


singleton: RefCountedSingleton[GraphGeneration] = RefCountedSingleton(
    build=_build, close=GraphGeneration.close, label="provider"
)


def acquire_shared(
    *,
    catalogue: CatalogueBuilds,
    release: ReleaseRevisions | None = None,
    expected_graph_base: str | None = None,
    transport: httpx.BaseTransport | None = None,
    credentials_factory: Callable[[], Credentials] | None = None,
) -> GraphGeneration:
    """Only the first caller's arguments apply."""
    return singleton.acquire(
        catalogue=catalogue,
        release=release,
        expected_graph_base=expected_graph_base,
        transport=transport,
        credentials_factory=credentials_factory,
    )


def release_shared(shared: GraphGeneration) -> None:
    """Raises `RuntimeError` for a stale or extra release."""
    singleton.release(shared)
