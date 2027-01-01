"""Live graph, SDMX and coverage clients for eval processes, with one release and one catalogue
version per run.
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
    """Worker threads and child processes do not inherit the bindings."""
    bind_catalogue(get_catalogue_service().snapshot())
    bind_release(get_release_service().snapshot())


@contextmanager
def live_engine_clients() -> Generator[tuple[LiveGraphClient, LiveSdmxClient]]:
    """Binds one catalogue version and release, issuing identity version 1."""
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
    graph: LiveGraphClient
    sdmx: LiveSdmxClient
    coverage: ServedCoverage


@contextmanager
def score_clients() -> Generator[ScoreClients]:
    """The coverage service reads the release the caller binds around every read."""
    graph = LiveGraphClient.from_search_settings(settings())
    sdmx = LiveSdmxClient()
    try:
        yield ScoreClients(graph=graph, sdmx=sdmx, coverage=get_coverage_service())
    finally:
        graph.close()
        sdmx.close()


@dataclass(frozen=True, slots=True)
class SkillsIndexSnapshot:
    """`index` is None when the build failed."""

    index: SkillsIndex | None


def skills_index_snapshot(graph: LiveGraphClient) -> SkillsIndexSnapshot:
    """Built once, so every golden in a run is scored against one skill roster."""
    try:
        # `LiveGraphClient` satisfies `SkillsGraph`, but the two Protocols name separate
        # `SubjectsPage` classes.
        index = build_index(graph=graph)  # ty: ignore[invalid-argument-type]
    except Exception as exc:
        print(
            f"WARNING: the skills index build failed ({exc!r}); cases that expect skills will fail."
        )
        return SkillsIndexSnapshot(index=None)
    return SkillsIndexSnapshot(index=index)
