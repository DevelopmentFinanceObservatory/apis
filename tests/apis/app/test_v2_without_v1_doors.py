"""Exercise the application lifespans with the legacy HTTP routers omitted."""

import os
import subprocess
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as entry
import dfo_apis.datasets.doors.surface as datasets
import dfo_apis.graph.app as graph
import dfo_apis.skills.app as skills
import dfo_apis.v2.mount as mount
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogueService
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_surface
from tests.apis.graph.conftest import FakeGraphNodeReader
from tests.apis.search.support._harness import EMPTY_SDMX, member_walk_reader
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as versions
from tests.apis.v2.answer.doubles import Ledger
from tests.apis.v2.answer.test_route import _SKILLS, _pinned_date, _query, _SpendingBank
from tests.apis.v2.support import fake_graph_checks
from tests.apis.v2.test_components_routes import NOTE, Store
from tests.apis.v2.test_versions_live import (
    _SIGNED_IN,
    _enable_v2_identity,
    _promotable,
    _rig,
    _store_definition,
)
from tests.fixtures import FakeGraph, make_resolver
from tests.search_catalogue.support import origin_snapshot

store = versions.store


def test_surface_factories_do_not_mount_legacy_paths(monkeypatch):
    for surface in ("GRAPH", "DATASETS", "PRESENTATION", "SKILLS"):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", "true")
    surfaces = entry.deployed_surfaces(with_doors=False)
    assert {surface.name for surface in surfaces} == {
        "search",
        "datasets",
        "graph",
        "presentation",
        "skills",
    }
    for surface in surfaces:
        assert surface.lifespan is not None
        assert not surface.router.routes
        assert not surface.registry_endpoints
        assert not surface.public_paths


@pytest.mark.live
@pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN for the v2 journey")
def test_v2_without_v1_doors(tmp_path, serve_catalogue, monkeypatch, request):
    # Search selects the identity models when it is imported.
    if os.environ.get("DFO_V2_IDENTITY") != "true":
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-q",
                "--tb=short",
                "-p",
                "no:xdist",
                "-p",
                "no:testmon",
                f"{__file__}::{request.node.name}",
            ],
            env={**os.environ, "DFO_V2_IDENTITY": "true"},
            timeout=120,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0 and "1 passed" in result.stdout, result.stdout + result.stderr
        return
    request.getfixturevalue("_shared_resolvekit_pack")
    request.getfixturevalue("live_database")
    database = request.getfixturevalue("store")
    _enable_v2_identity(monkeypatch, request)
    dataset, definition = _promotable()
    rig = _rig(database, tmp_path, sync_budget_rows=1, dataset=dataset)
    _store_definition(database, rig.dataset, definition)
    serve_catalogue(origin_snapshot(tmp_path))
    for group in ("GRAPH", "DATASETS", "SEARCH", "JOBS", "SERVICE", "COMPONENTS"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    for surface in ("GRAPH", "DATASETS", "PRESENTATION", "SKILLS"):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", "true")
    monkeypatch.setenv("DFO_BUILD_COMMIT", "c0ffee")
    monkeypatch.setenv("DFO_WORKER_SURFACE", "false")
    index = SimpleNamespace(index=_SKILLS)

    def search(**kwargs):
        reader = FakeGraph()
        return search_surface(
            **kwargs,
            graph=reader,
            resolver=make_resolver(reader),
            llm=_SpendingBank(),
            sdmx=EMPTY_SDMX,
            conversion_catalogue=ConversionCatalogueService(),
            materialise_graph=member_walk_reader(reader),
            skills_index=index,
            generation=FakeGeneration(token="gen-a"),
        )

    graph_factory = graph.graph_surface
    skill_factory = skills.skills_surface
    nodes = FakeGraphNodeReader(nodes={"country/KEN": {"typeOf": ("Country",), "name": ("Kenya",)}})
    monkeypatch.setattr(entry, "search_surface", search)
    monkeypatch.setattr(graph, "graph_surface", lambda **kw: graph_factory(**kw, graph=nodes))
    monkeypatch.setattr(
        skills, "skills_surface", lambda **kw: skill_factory(**kw, skills_index=index)
    )

    @asynccontextmanager
    async def open_deps(**kwargs):
        yield rig.deps

    @asynccontextmanager
    async def open_runtime(cell, *, datasets):
        assert datasets.bundle() is rig.deps
        cell.set(rig.runtime)
        try:
            yield
        finally:
            cell.set(None)

    monkeypatch.setattr(datasets, "open_deps", open_deps)
    monkeypatch.setattr(datasets, "follow_stamp_moves", lambda *_: lambda: None)
    monkeypatch.setattr(mount, "open_live_runtime", open_runtime)
    allowance = Ledger()
    build = mount.build_v2_app
    monkeypatch.setattr(
        mount,
        "build_v2_app",
        lambda *a, **kw: build(
            *a,
            **kw,
            edit_checks=fake_graph_checks(),
            component_store=Store(),
            search_answers=AnswerServices(
                callers=AnswerCallers(
                    principals=rig.runtime.principals, caller=rig.runtime.settings.caller
                ),
                ledger=lambda: allowance,
                release_id=lambda: "release",
            ),
            release_id=lambda: "release",
        ),
    )
    app = entry.create_app(with_doors=False)
    with TestClient(app, follow_redirects=False) as client:
        for path in (
            "/api/search/resolve",
            "/api/datasets/healthz",
            "/api/graph/node/country/KEN",
            "/api/presentation/components",
            "/api/skills/healthz",
        ):
            assert client.get(path).status_code == 404
        created = client.post(
            f"/v2/datasets/{rig.dataset}/versions",
            json={},
            headers={**_SIGNED_IN, "Prefer": "wait=0"},
        )
        assert created.status_code == 202, created.text
        rig.run_worker(created.json()["id"])
        job = client.get(created.headers["location"], headers={"Prefer": "wait=20"})
        assert job.status_code == 200 and job.json()["status"] == "succeeded", job.text
        with _pinned_date():
            answer = client.post(
                "/v2/search/resolve", json={"question": _query("agricultural-land-kenya")}
            )
        assert answer.status_code == 200, answer.text
        assert answer.json()["parts"][0].get("dataset"), answer.text
        answered = answer.json()["parts"][0]["dataset"]["id"]
        options = client.get(f"/v2/datasets/{answered}/options", params={"role": "unit"})
        assert options.status_code == 200, options.text
        batch = client.get("/v2/graph/node", params={"id": "country/KEN"})
        assert batch.status_code == 200 and batch.json()["items"][0]["label"] == "Kenya", batch.text
        detail = client.get("/v2/graph/node/detail", params={"id": "country/KEN"})
        assert detail.status_code == 200 and detail.json()["label"] == "Kenya", detail.text
        component = client.get(f"/v2/components/{NOTE}")
        assert component.status_code == 200 and component.json()["id"] == NOTE, component.text
