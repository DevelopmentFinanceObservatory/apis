"""Pins that a swapped-out graph release is freed once the requests that bound it end.

A surface that kept the old `Release` (or anything holding it) past its request would keep
its mapped parts resident after every import, which ends in an out-of-memory kill. Each
surface is built through the process's release service, as in production, and binds its
request scope with no lifespan running.

The release carries its views, and each request scope reads the code index from them. The
datasets and graph surfaces also run their lifespans across the swap, over the coverage
`get_coverage_service()` serves, and `/v2` lists a place's indicators from that coverage per
request. A per-index memo, a construction-time read or a lifespan that kept the old release's
code index or coverage would keep it alive after the swap.
"""

from __future__ import annotations

import gc
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import dfo_data_tools.release.serving.service as service_module
from dfo_apis.datasets.doors.surface import datasets_surface
from dfo_apis.graph.app import graph_surface
from dfo_apis.graph.reads.deps import GraphDepsCell
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.release.serving.service import ReleaseService
from search.engine.app import search_surface
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.data_tools.release.support import build_view_release
from tests.search_catalogue.support import origin_snapshot

_RECHECK = 60.0
_PLACE = "country/KEN"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _request(surface: Surface, *, release_id: str) -> None:
    """Binds the request scope of `surface`, and checks it serves `release_id` and its code index."""
    assert surface.request_scope is not None
    with surface.request_scope():
        release = current_release()
        assert release.release_id == release_id
        assert get_index() is release.views.code_index


def _graph_client_beside_datasets(stack: ExitStack) -> tuple[TestClient, GraphDepsCell]:
    """Runs the datasets and graph surfaces' lifespans until `stack` closes, every live
    dependency injected and the coverage `get_coverage_service()` serves, and returns a client of
    the `/v2` graph routes over the graph surface, with the cell they read."""
    unused = {
        name: object()
        for name in (
            "registry",
            "spec_reader",
            "snapshot_reader",
            "version_writer",
            "head_writer",
            "version_lister",
            "operation_store",
            "recipe_store",
            "export_store",
            "description_store",
            "reference_writer",
            "allowances",
            "graph",
            "sdmx",
            "task_client",
        )
    }
    datasets = datasets_surface(artifact_store=FakeArtifactStore(), **unused)
    stack.enter_context(TestClient(create_app([datasets])))
    # A place's indicator list reads the place's node and nothing from the resolver.
    cell = GraphDepsCell()
    graph = graph_surface(
        graph=FakeGraphNodeReader(nodes={_PLACE: {"typeOf": ("Country",), "name": ("Kenya",)}}),
        resolver=object(),
        coverage=get_coverage_service(),
        deps_cell=cell,
    )
    app = create_app([graph])
    mount_v2(app, build_v2_app([RouteGroup.GRAPH], graph_deps=cell))
    return stack.enter_context(TestClient(app)), cell


def _coverage_build(client: TestClient, cell: GraphDepsCell) -> str:
    """The coverage build a `/v2` graph request reads, after one lists a place's indicators."""
    response = client.get("/v2/graph/node/members", params={"id": _PLACE, "relation": "variable"})
    assert response.status_code == 200, response.text
    assert response.json()["items"]
    runtime = cell.get()
    with runtime.request_scope():
        return runtime.deps.coverage.snapshot().manifest.build_id


def _publish(root: str, *, revision: str, coverage_taken_over: bool) -> str:
    """A view release whose coverage view the next revision's release takes over when
    `coverage_taken_over` and rebuilds otherwise."""
    scaling = None if coverage_taken_over else revision
    return build_view_release(root, dc_serving_revision=revision, facet_scaling=scaling).release_id


# Unbound, so the surfaces read the code index at construction only under the release they bind.
@pytest.mark.unbound_release
@pytest.mark.parametrize("coverage_taken_over", [False, True], ids=["rebuilt", "taken-over"])
def test_a_swapped_out_release_dies_after_a_request_through_every_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    serve_catalogue: Callable[[Catalogue], None],
    coverage_taken_over: bool,
):
    """The replaced release and its mapped parts die. The code index, whose blocks the two
    releases share, and a coverage index the new release takes over live on with it, and a
    coverage index the new release rebuilds dies."""
    serve_catalogue(origin_snapshot(tmp_path / "catalogue"))
    root = (tmp_path / "releases").as_uri()
    first = _publish(root, revision="first", coverage_taken_over=coverage_taken_over)
    clock = _Clock()
    service = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=_RECHECK, clock=clock
    )
    served = service.snapshot()
    old = [weakref.ref(served), weakref.ref(served.loaded)]
    old_code_index = weakref.ref(served.views.code_index)
    old_coverage = weakref.ref(served.views.coverage)
    del served
    monkeypatch.setenv("GRAPH_RELEASE_URI", root)

    with service_module.singleton.poisoned_for_test(service), ExitStack() as running:
        surfaces = [datasets_surface(), graph_surface(), presentation_surface(), search_surface()]
        for surface in surfaces:
            _request(surface, release_id=first)
        graph = _graph_client_beside_datasets(running)
        assert _coverage_build(*graph) == first

        second = _publish(root, revision="second", coverage_taken_over=coverage_taken_over)
        clock.now += _RECHECK
        service.snapshot()
        service.close()
        for surface in surfaces:
            _request(surface, release_id=second)
        assert _coverage_build(*graph) == second

        gc.collect()
        assert [ref() for ref in old] == [None, None]
        assert old_code_index() is service.snapshot().views.code_index
        if coverage_taken_over:
            assert old_coverage() is service.snapshot().views.coverage
        else:
            assert old_coverage() is None
