"""The process-wide graph generation the datasets graph clients key their caches on.

Search and the datasets doors acquire the same `dfo_data_tools.platform.generation` provider, so a stamp key, and
with it a default-scope memo entry (`dfo_data_tools.materialise.reads.place_scope`), agrees across them in one process.
"""

from __future__ import annotations

import asyncio
import functools
from contextlib import AsyncExitStack

from dfo_data_tools.indexes.binding.release import ServedRevisions
from dfo_data_tools.indexes.origin_catalogue.serving.service import (
    CatalogueService,
    get_catalogue_service,
)
from dfo_data_tools.materialise.reads.place_scope import clear_memo, memo_stats
from dfo_data_tools.platform.generation.protocol import GenerationProvider
from dfo_data_tools.platform.generation.shared import acquire_shared, release_shared
from dfo_data_tools.release.serving.service import ReleaseService

PLACE_SCOPE_MEMO_NAME = "datasets.default_place_scope"
"""The memo's registration name on the datasets surface. The worker app registers its own."""


async def enter_shared_generation(
    stack: AsyncExitStack,
    *,
    catalogue: CatalogueService | None,
    release: ReleaseService,
    graph_base_url: str,
) -> GenerationProvider:
    """Acquire the shared provider and release it when `stack` closes.

    The first acquire reads the generation source synchronously, so it runs off the event loop.
    `catalogue` defaults to the process-wide service. `release` is the process's graph release
    service."""
    generation = await asyncio.to_thread(
        functools.partial(
            acquire_shared,
            catalogue=catalogue if catalogue is not None else get_catalogue_service(),
            release=ServedRevisions(release),
            expected_graph_base=graph_base_url,
        )
    )
    stack.callback(release_shared, generation)
    return generation


def register_place_scope_memo(
    stack: AsyncExitStack, generation: GenerationProvider, *, name: str
) -> None:
    """Register the default-scope memo on `generation` until `stack` closes."""
    handle = generation.register(name, stats=memo_stats, clear=clear_memo)
    stack.callback(handle.close)
