"""Exercise the application lifespans with the legacy HTTP routers omitted."""

from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as entry
import dfo_apis.datasets.doors.surface as datasets
import dfo_apis.graph.app as graph
import dfo_apis.presentation.app as presentation
import dfo_apis.skills.app as skills
import dfo_apis.v2.mount as mount
from dfo_apis.citations import CITE_PREFIX
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.store.shares import ShareNotFound
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogueService
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.components import DRAWING_PATH as COMPONENT_DRAWING
from dfo_apis.v2.components import LEGACY_PATH
from dfo_apis.v2.datasets import DRAWING_PATH as VERSION_DRAWING
from dfo_apis.v2.graph import NAMES_PATH, NODES_PATH
from dfo_apis.v2.service import CATALOGUE_PATH
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore, FakeRevisionStore
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_surface
from tests.apis.graph.schema_fixture import NODES, schema_graph
from tests.apis.search.support._harness import EMPTY_SDMX, member_walk_reader
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as versions
from tests.apis.v2.answer.doubles import Ledger
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS
from tests.apis.v2.answer.test_route import _SKILLS, _pinned_date, _SpendingBank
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
_REFRESH = "refresh-secret"

_RELEASE = "9f2c5e1a7b3d48e6a0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6a7b8c9d0e1f2a3"


def test_surface_factories_do_not_mount_legacy_paths(monkeypatch):
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "false")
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
        assert surface.capability_version
        assert not surface.router.routes
        assert not surface.registry_endpoints
        assert not surface.public_paths


@pytest.mark.parametrize("path", ["/api/search/stated-scope-read", "/internal/search/stated-scope"])
@pytest.mark.parametrize(
    "mount_search",
    [
        pytest.param(
            False,
            marks=pytest.mark.conformance_exempt(
                "the unmounted group returns the outer app's 404",
                paths=("/internal/search/stated-scope",),
            ),
        ),
        True,
    ],
)
def test_first_party_scope_follows_v2_search_when_legacy_doors_are_disabled(
    monkeypatch, mount_search, path
):
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", str(mount_search).lower())
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "secret")
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "scope-test")
    client = TestClient(entry.create_app(with_doors=False))
    body = {"texts": ["total US ODA"]}
    accepted = {"x-dfo-principal": "scope-test"}
    control = client.post(path, json=body, headers=accepted)
    if not mount_search:
        assert control.status_code == 404
        return

    assert control.status_code == 200, control.text
    (reading,) = control.json()["readings"]
    assert reading["total"] is True
    assert control.headers["cache-control"] == "no-store"
    denied = client.post(path, content=b"invalid JSON")
    expected = (401, "unauthenticated") if path.startswith("/internal/") else (403, "forbidden")
    assert (denied.status_code, denied.json()["code"]) == expected
    assert path not in client.get("/openapi.json").json()["paths"]
    assert client.post("/api/search/stated-scope", json=body, headers=accepted).status_code == 404


@pytest.mark.live
@pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN for the v2 journey")
def test_v2_without_v1_doors(live_database, tmp_path, serve_catalogue, monkeypatch, request):  # noqa: F811
    request.getfixturevalue("_shared_resolvekit_pack")
    database = request.getfixturevalue("store")
    _enable_v2_identity(monkeypatch, request)
    dataset, definition = _promotable()
    rig = _rig(database, tmp_path, sync_budget_rows=1, dataset=dataset)
    runtime = replace(
        rig.runtime,
        principals=Principals(
            header="x-dfo-principal",
            secrets=(("first-party-secret", Grant.publish), (_REFRESH, Grant.refresh)),
        ),
    )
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
    nodes = schema_graph(
        nodes={**NODES, "country/KEN": {"typeOf": ("Country",), "name": ("Kenya",)}}
    )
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
        cell.set(runtime)
        try:
            yield
        finally:
            cell.set(None)

    monkeypatch.setattr(datasets, "open_deps", open_deps)
    monkeypatch.setattr(datasets, "follow_stamp_moves", lambda *_: lambda: None)
    monkeypatch.setattr(mount, "open_live_runtime", open_runtime)
    allowance = Ledger()
    present = presentation.presentation_surface

    def missing_share(*, share_id, limit, before):
        raise ShareNotFound(share_id)

    monkeypatch.setattr(
        presentation,
        "presentation_surface",
        lambda **kw: present(
            **kw,
            revision_store=FakeRevisionStore(),
            share_store=SimpleNamespace(served_frames=missing_share),
            frame_store=FakeFrameStore(),
            allowances=allowance,
            caller_settings=runtime.settings.caller,
            dataset_store=database,
            check_frame=refusing_withdrawn(database),
        ),
    )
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
                release_id=lambda: _RELEASE,
            ),
            release_id=lambda: _RELEASE,
        ),
    )
    app = entry.create_app(with_doors=False)
    with TestClient(app, follow_redirects=False) as client:
        for path in (
            "/api/search/resolve",
            "/api/datasets/healthz",
            "/api/graph/node/country/KEN",
            "/api/presentation/components",
            "/api/presentation/shares/Ab3dEf7h",
            "/api/skills/healthz",
        ):
            assert client.get(path).status_code == 404
        for name in ("schema", "un-terms", "stated-scope"):
            warmed = client.get(f"/readyz/v2/{name}")
            assert warmed.status_code == 200, name
            assert warmed.content == b""
            assert warmed.headers["cache-control"] == "no-store"
        from dfo_apis.graph.operations import explorer
        from dfo_apis.graph.operations.schema import SchemaBuildPending, UnOriginNotServed

        async def pending(deps):
            raise SchemaBuildPending()

        async def disabled(deps):
            raise UnOriginNotServed()

        with monkeypatch.context() as patch:
            patch.setattr(explorer, "get_schema", pending)
            patch.setattr(explorer, "get_un_schema_terms", disabled)
            retry = client.get("/readyz/v2/schema")
            assert retry.status_code == 503 and int(retry.headers["retry-after"]) > 0
            assert client.get("/readyz/v2/un-terms").status_code == 200
        assert client.get("/internal/graph/schema").status_code == 401
        assert client.post("/internal/search/stated-scope", json={"texts": []}).status_code == 401
        denied = client.get("/internal/presentation/shares/Ab3dEf7h/history")
        assert denied.status_code == 401, denied.text
        assert denied.json()["code"] == "unauthenticated"
        missing = client.get(
            "/internal/presentation/shares/Ab3dEf7h/history",
            headers={"x-dfo-principal": _REFRESH},
        )
        assert missing.status_code == 404, missing.text
        assert missing.json()["code"] == "not_found"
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
                "/v2/search/resolve",
                json={"question": RECORDED_QUESTIONS["agricultural-land-kenya"]},
            )
        assert answer.status_code == 200, answer.text
        assert answer.json()["parts"][0].get("dataset"), answer.text
        answered = answer.json()["parts"][0]["dataset"]["id"]
        options = client.get(f"/v2/datasets/{answered}/options", params={"axis": "unit"})
        assert options.status_code == 200, options.text
        batch = client.get("/v2/graph/node", params={"id": "country/KEN"})
        assert batch.status_code == 200 and batch.json()["items"][0]["label"] == "Kenya", batch.text
        detail = client.get("/v2/graph/node/detail", params={"id": "country/KEN"})
        assert detail.status_code == 200 and detail.json()["label"] == "Kenya", detail.text
        component = client.get(f"/v2/components/{NOTE}")
        assert component.status_code == 200 and component.json()["id"] == NOTE, component.text
        cv = job.json()["result"]["version"]
        first_party = {"x-dfo-principal": _REFRESH}
        # The component store double knows only the `/v2/components` reads, so a drawing it
        # cannot serve answers 500: the route is mounted either way.
        probe = TestClient(app, raise_server_exceptions=False)
        for path, params in (
            (CATALOGUE_PATH, {}),
            (COMPONENT_DRAWING.format(component_id=NOTE), {}),
            (LEGACY_PATH.format(component_id=NOTE), {}),
            (VERSION_DRAWING.format(dataset_id=rig.dataset, version_id=cv), {}),
            (NODES_PATH, {"id": "country/KEN"}),
            (NAMES_PATH, {"name": "Kenya"}),
        ):
            served = probe.get(path, params=params, headers=first_party)
            # The note comes from no v1 card, so its legacy projection is missing. A route that is
            # not mounted fails the two checks below.
            unmapped = path == LEGACY_PATH.format(component_id=NOTE)
            assert (served.status_code == 404) is unmapped, (path, served.text)
            refused = probe.get(path, params=params)
            assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated"), path
            # The publish secret is a valid proof without the refresh grant.
            forbidden = probe.get(
                path, params=params, headers={"x-dfo-principal": "first-party-secret"}
            )
            assert (forbidden.status_code, forbidden.json()["code"]) == (403, "forbidden"), path
        cited = client.get(f"{CITE_PREFIX}/{cv}")
        assert cited.status_code != 404, cited.text


def test_graph_explorer_can_authenticate_without_a_dataset_runtime(monkeypatch):
    monkeypatch.delenv("DFO_PUBLIC_SITE_URL", raising=False)
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "false")
    monkeypatch.setenv("DFO_PRESENTATION_SURFACE", "false")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_GRAPH", "true")
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "false")
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "secret")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "reader")
    client = TestClient(entry.create_app(with_doors=False))
    for route in ("/internal/graph/nodes", "/internal/graph/names", "/internal/graph/codes"):
        absent = client.get(route)
        assert (absent.status_code, absent.json()["code"]) == (401, "unauthenticated")
        malformed = client.get(route, headers={"x-dfo-principal": "reader"})
        assert (malformed.status_code, malformed.json()["code"]) == (400, "request_invalid")
    path = "/internal/graph/schema/check"
    refused = client.post(path, content=b"invalid")
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    accepted = client.post(path, json={"rows": []}, headers={"x-dfo-principal": "reader"})
    assert (accepted.status_code, accepted.json()["code"]) == (400, "request_invalid")


def test_v2_composition_with_the_listed_packages_unavailable(tmp_path, monkeypatch):
    """Build the real app in a fresh interpreter so earlier imports cannot hide a dependency."""
    import subprocess
    import sys
    from pathlib import Path

    from tests.data_tools.indexes.origin_catalogue.support import publish_sample
    from tests.data_tools.release.support import build_session_release

    root = Path(__file__).resolve().parents[3]
    folders = [
        line
        for line in (root / "v1-folders.txt").read_text().splitlines()
        if line and not line.startswith("#")
    ]
    assert folders and all(folder.startswith("src/") for folder in folders)
    catalogue = (tmp_path / "origin-catalogue").as_uri()
    release = (tmp_path / "release").as_uri()
    publish_sample(catalogue)
    build_session_release(release)
    monkeypatch.setenv("ORIGIN_CATALOGUE_URI", catalogue)
    monkeypatch.setenv("GRAPH_RELEASE_URI", release)
    for surface in ("GRAPH", "DATASETS", "PRESENTATION", "SKILLS"):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", "true")
    for group in ("GRAPH", "DATASETS", "SEARCH", "JOBS", "SERVICE", "COMPONENTS"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    code = """
import os
import sys
from pathlib import Path
import dfo_apis
import search
if os.getenv("DFO_TEST_WITHOUT_V1") == "1":
    source = Path(os.environ["PYTHONPATH"]).resolve()
    for package in (dfo_apis, search):
        assert Path(package.__file__).resolve().is_relative_to(source)
    for folder in sys.argv[1:]:
        assert not (source / Path(folder).relative_to('src')).exists(), folder
else:
    for folder in sys.argv[1:]:
        sys.modules[folder.removeprefix('src/').removesuffix('.py').replace('/', '.')] = None
from dfo_apis.app import create_v2_app
from fastapi.testclient import TestClient
client = TestClient(create_v2_app())
paths = client.get('/v2/openapi.json').json()['paths']
for route in ('/v2/graph/node', '/v2/search/resolve', '/v2/components', '/internal/graph/schema',
              '/internal/presentation/shares', '/internal/presentation/shares/{id}/slots/{slot}',
              '/internal/presentation/datasets/{id}/versions/{cv}/download',
              '/internal/presentation/datasets/{id}/versions/{cv}/files/{digest}'):
    assert route in paths, route
os.environ["DFO_WORKER_SURFACE"] = "true"
worker = create_v2_app()
assert "/internal/datasets/operations/{operation_id}/run" in worker.openapi()["paths"]
from dfo_apis.maintenance.cli import build_parser
assert build_parser().format_help()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, *folders], cwd=root, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, result.stderr
