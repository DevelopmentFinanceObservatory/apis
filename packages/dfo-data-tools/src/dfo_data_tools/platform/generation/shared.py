"""Reference-counted process-wide `GraphGeneration`.

The first acquire reads the source synchronously. Lifespan callers use `asyncio.to_thread`.
Unconfigured or unreachable sources already degrade to unknown. The last release closes the
provider, which ends its subscription to the graph release."""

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
    """Acquire the process-wide provider, building it from the environment on first use.

    `catalogue` is the origin catalogue the process serves: every stamp includes the build id of
    the catalogue the calling request is bound to, and a change of the loaded build clears
    registered caches by default. `release` is the graph release the process serves, which the
    token follows under `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE`. Only the first caller's injected arguments apply.
    Reference counting closes it after the last release. Build `GraphGeneration` directly for
    test-specific inputs."""
    return singleton.acquire(
        catalogue=catalogue,
        release=release,
        expected_graph_base=expected_graph_base,
        transport=transport,
        credentials_factory=credentials_factory,
    )


def release_shared(shared: GraphGeneration) -> None:
    """Release a reference and discard the instance at zero.

    Raise `RuntimeError` for stale or extra releases."""
    singleton.release(shared)
