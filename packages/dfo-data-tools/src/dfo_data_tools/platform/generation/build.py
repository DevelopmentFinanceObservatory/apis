"""Build `GraphGeneration` from environment settings. Fixed token overrides Cloud Run.
Every stamp includes the build id of the origin catalogue the calling request is bound to.
With `DFO_GRAPH_GENERATION_FOLLOWS_RELEASE` set, the token follows the process's graph release.

The shared singleton calls this builder. Tests inject a source into `GraphGeneration` directly."""

from __future__ import annotations

import logging
from collections.abc import Callable

import httpx

from dfo_data_tools.platform.generation import config
from dfo_data_tools.platform.generation.protocol import CatalogueBuilds, ReleaseRevisions
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.serving_revision import Credentials
from dfo_data_tools.platform.generation.source import (
    CloudRunGenerationSource,
    FixedGenerationSource,
    GenerationSource,
)

logger = logging.getLogger(__name__)


def build_from_env(
    *,
    catalogue: CatalogueBuilds,
    release: ReleaseRevisions | None = None,
    expected_graph_base: str | None = None,
    transport: httpx.BaseTransport | None = None,
    credentials_factory: Callable[[], Credentials] | None = None,
) -> GraphGeneration:
    source: GenerationSource | None
    if config.DFO_GRAPH_GENERATION:
        source = FixedGenerationSource(token=config.DFO_GRAPH_GENERATION)
    elif config.DFO_GRAPH_GENERATION_SERVICE:
        if credentials_factory is not None:
            source = CloudRunGenerationSource(
                service=config.DFO_GRAPH_GENERATION_SERVICE,
                transport=transport,
                credentials_factory=credentials_factory,
            )
        else:
            source = CloudRunGenerationSource(
                service=config.DFO_GRAPH_GENERATION_SERVICE, transport=transport
            )
    else:
        logger.warning(
            "graph generation: neither DFO_GRAPH_GENERATION nor "
            "DFO_GRAPH_GENERATION_SERVICE is set; every graph-derived cache runs under "
            "the unknown generation (1h lifetime) for this process's whole lifetime"
        )
        source = None
    if config.DFO_GRAPH_GENERATION_FOLLOWS_RELEASE and release is None:
        raise ValueError(
            "DFO_GRAPH_GENERATION_FOLLOWS_RELEASE is set, but the graph generation provider "
            "was built without the process's graph release"
        )
    return GraphGeneration(
        source=source,
        catalogue=catalogue,
        release=release if config.DFO_GRAPH_GENERATION_FOLLOWS_RELEASE else None,
        expected_graph_base=expected_graph_base,
    )
