"""Live clients for eval processes.

``score_clients`` gives the eval runner process the graph, SDMX and coverage reads its
checks need. ``live_engine_clients``, ``bind_run_catalogue`` and ``skills_index_snapshot``
serve scripts that run the engine in process: one catalogue version, one graph release and
one skills index build for the whole run.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.sdmx import LiveSdmxClient
from dfo_apis.search.runtime.config import settings
from dfo_apis.stores.specs.issued import admitting
from dfo_data_tools.indexes.binding.catalogue import bind_catalogue, bound_catalogue
from dfo_data_tools.indexes.binding.release import bind_release, bound_served_release
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.shared import ServedCoverage, get_coverage_service
from dfo_data_tools.indexes.skills_index.build import build_index
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.release.serving.service import get_release_service


def bind_run_catalogue() -> None:
    """Bind the process-wide catalogue service's loaded snapshot for the rest of the process,
    and the release service's served release.

    For scripts that call the engine without `live_engine_clients`. Raises
    `CatalogueUriMissingError` when `ORIGIN_CATALOGUE_URI` is unset and
    `ReleaseUriMissingError` when `GRAPH_RELEASE_URI` is unset. Asyncio tasks started
    afterwards inherit the bindings. Worker threads and child processes bind separate contexts.
    """
    bind_catalogue(get_catalogue_service().snapshot())
    bind_release(get_release_service().snapshot())


@contextmanager
def live_engine_clients() -> Generator[tuple[LiveGraphClient, LiveSdmxClient]]:
    """Yield a (LiveGraphClient, LiveSdmxClient) pair, closing both on exit.

    Binds the process-wide catalogue service's loaded snapshot for the block, and the release
    service's served release, so every query in the run reads one catalogue version and one
    release, and issues identity version 1, as `/api` does. Closes both clients in a finally
    block even when the caller's block raises.
    """
    catalogue = get_catalogue_service()
    release = get_release_service()
    graph = LiveGraphClient.from_search_settings(settings())
    sdmx = LiveSdmxClient()
    try:
        with (
            admitting("spec1"),
            bound_catalogue(catalogue.snapshot()),
            bound_served_release(release),
        ):
            yield graph, sdmx
    finally:
        graph.close()
        sdmx.close()


@dataclass(frozen=True, slots=True)
class ScoreClients:
    """The live reads a scoring process needs: graph, SDMX and the coverage service."""

    graph: LiveGraphClient
    sdmx: LiveSdmxClient
    coverage: ServedCoverage


@contextmanager
def score_clients() -> Generator[ScoreClients]:
    """Yield the clients the checks read, closing the graph and SDMX clients on exit.

    The coverage service reads the graph release the caller binds around every read.
    """
    graph = LiveGraphClient.from_search_settings(settings())
    sdmx = LiveSdmxClient()
    try:
        yield ScoreClients(graph=graph, sdmx=sdmx, coverage=get_coverage_service())
    finally:
        graph.close()
        sdmx.close()


@dataclass(frozen=True, slots=True)
class SkillsIndexSnapshot:
    """One skills index build that serves every request of a run.

    ``index`` is ``None`` when the build failed, so requests asking for skills get the
    ``skills_index_unavailable`` warning.
    """

    index: SkillsIndex | None


def skills_index_snapshot(graph: LiveGraphClient) -> SkillsIndexSnapshot:
    """Build the skills index once from ``graph``, the build the service serves.

    The snapshot is built once and kept, so every golden in a run is scored against one
    skill roster. A failed build prints a warning and yields an unset index, and every case
    whose expectation names ``skills`` then fails the ``skills`` check.
    """
    try:
        # LiveGraphClient satisfies SkillsGraph structurally, but the two
        # Protocols name separately defined SubjectsPage classes.
        index = build_index(graph=graph)  # ty: ignore[invalid-argument-type]
    except Exception as exc:
        print(
            f"WARNING: the skills index build failed ({exc!r}); cases that expect skills will fail."
        )
        return SkillsIndexSnapshot(index=None)
    return SkillsIndexSnapshot(index=index)
