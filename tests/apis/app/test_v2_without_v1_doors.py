"""Exercise the application lifespans with the legacy HTTP routers omitted."""

import socket
from contextlib import asynccontextmanager, contextmanager
from contextvars import copy_context
from dataclasses import replace
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from typing import NamedTuple

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

import dfo_apis.app as entry
import dfo_apis.datasets.doors.surface as datasets
import dfo_apis.graph.app as graph
import dfo_apis.presentation.app as presentation
import dfo_apis.v2.mount as mount
from dfo_apis.citations import CITE_PREFIX
from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.store.shares import ShareNotFound
from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogueService
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.components import DRAWING_PATH as COMPONENT_DRAWING
from dfo_apis.v2.components import LEGACY_PATH
from dfo_apis.v2.datasets import DRAWING_PATH as VERSION_DRAWING
from dfo_apis.v2.graph import NAMES_PATH, NODES_PATH
from dfo_apis.v2.service import CATALOGUE_PATH
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore, FakeRevisionStore
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.platform.generation.fake import FakeGeneration
from search.engine.app import search_surface
from tests.apis.e2e.kenya import OBSERVATIONS, QUESTION, VALUES, YEARS
from tests.apis.graph.schema_fixture import NODES, schema_graph
from tests.apis.presentation.components import test_component_write_crash_live as write_fixtures
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._harness import (
    EMPTY_SDMX,
    materialise_double_from_obs,
    member_walk_reader,
    with_member_arcs,
)
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as versions
from tests.apis.v2.answer.doubles import Ledger
from tests.apis.v2.answer.recorded_questions import RECORDED_QUESTIONS
from tests.apis.v2.answer.test_route import _SKILLS, _pinned_date, _SpendingBank
from tests.apis.v2.support import contract, fake_graph_checks
from tests.apis.v2.test_components_routes import NOTE, Store
from tests.apis.v2.test_versions_live import (
    _SIGNED_IN,
    _enable_v2_identity,
    _promotable,
    _Rig,
    _rig,
    _store_definition,
)
from tests.apis.v2.token_support import install_signer
from tests.fixtures import FakeGraph, make_resolver
from tests.search_catalogue.support import origin_snapshot

store = versions.store
component_database = write_fixtures.presentation
_REFRESH = "refresh-secret"
_RECORDS = "records-secret"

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
    }
    for surface in surfaces:
        assert surface.capability_version
        assert not surface.router.routes
        assert not surface.registry_endpoints
        assert not surface.public_paths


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
    monkeypatch, mount_search
):
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", str(mount_search).lower())
    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "secret")
    monkeypatch.setenv("DATASETS_FIRST_PARTY_PRINCIPAL", "scope-test")
    path = "/internal/search/stated-scope"
    client = TestClient(entry.create_v2_app())
    body = {"texts": ["total US ODA"]}
    accepted = {"x-dfo-principal": "scope-test"}
    control = client.post(path, json=body, headers=accepted)
    for old_path in ("/api/search/stated-scope", "/api/search/stated-scope-read"):
        assert client.post(old_path, json=body, headers=accepted).status_code == 404
    if not mount_search:
        assert control.status_code == 404
        return

    assert control.status_code == 200, control.text
    (reading,) = control.json()["readings"]
    assert reading["total"] is True
    assert control.headers["cache-control"] == "no-store"
    denied = client.post(path, content=b"invalid JSON")
    expected = (401, "unauthenticated")
    assert (denied.status_code, denied.json()["code"]) == expected
    assert path not in client.get("/openapi.json").json()["paths"]


@contextmanager
def _serve_v2():
    """Start the stripped image's Uvicorn factory over a loopback socket."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        config = uvicorn.Config(
            "dfo_apis.app:create_v2_app", factory=True, log_config=None, access_log=False
        )
        server = uvicorn.Server(config)
        context = copy_context()
        thread = Thread(target=lambda: context.run(server.run, sockets=[sock]), daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                assert thread.is_alive() and monotonic() < deadline, "v2 factory failed to start"
                sleep(0.01)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive(), "v2 factory failed to stop"


def _install_surfaces(
    monkeypatch,
    serve_catalogue,
    tmp_path,
    rig,
    reader,
    materialiser,
    components,
    feed=None,
    stored_shares=None,
    grants=(),
):
    runtime = replace(
        rig.runtime,
        principals=Principals(
            header="x-dfo-principal",
            secrets=(("first-party-secret", Grant.publish), (_REFRESH, Grant.refresh), *grants),
        ),
    )
    serve_catalogue(origin_snapshot(tmp_path))
    for group in ("GRAPH", "DATASETS", "SEARCH", "JOBS", "SERVICE", "COMPONENTS"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    for surface in ("GRAPH", "DATASETS", "PRESENTATION", "SKILLS"):
        monkeypatch.setenv(f"DFO_{surface}_SURFACE", "true")
    monkeypatch.setenv("DFO_BUILD_COMMIT", "c0ffee")
    monkeypatch.setenv("DFO_WORKER_SURFACE", "false")
    index = SimpleNamespace(index=_SKILLS)

    def search(**kwargs):
        return search_surface(
            **kwargs,
            graph=reader,
            resolver=make_resolver(reader),
            llm=_SpendingBank(),
            sdmx=EMPTY_SDMX,
            conversion_catalogue=ConversionCatalogueService(),
            materialise_graph=materialiser,
            materialise_sdmx=feed,
            skills_index=index,
            generation=FakeGeneration(token="gen-a"),
        )

    graph_factory = graph.graph_surface
    nodes = schema_graph(
        nodes={**NODES, "country/KEN": {"typeOf": ("Country",), "name": ("Kenya",)}}
    )
    monkeypatch.setattr(entry, "search_surface", search)
    monkeypatch.setattr(graph, "graph_surface", lambda **kw: graph_factory(**kw, graph=nodes))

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
            **(
                stored_shares
                or {
                    "revision_store": FakeRevisionStore(),
                    "share_store": SimpleNamespace(served_frames=missing_share),
                    "frame_store": FakeFrameStore(),
                }
            ),
            allowances=allowance,
            caller_settings=runtime.settings.caller,
            dataset_store=rig.store,
            check_frame=refusing_withdrawn(rig.store),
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
            component_store=components,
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


def _rows(store) -> dict[str, list[str]]:
    """The rows, as text, of every table the store's role can read, without the count of a caller's
    requests, which every metered read adds to."""
    with store.transaction() as tx:
        tables = tx.fetch_all(
            "SELECT format('%I.%I', schemaname, tablename) AS name FROM pg_tables "
            "WHERE schemaname IN ('datasets', 'presentation') AND tablename <> 'daily_count' "
            "AND has_table_privilege(format('%I.%I', schemaname, tablename), 'SELECT')"
        )
        return {
            table["name"]: sorted(
                row["row"] for row in tx.fetch_all(f"SELECT t::text AS row FROM {table['name']} t")
            )
            for table in tables
        }


_CHOSEN_QUERY = {
    "/v2/components": {"listed": "true"},
    "/v2/graph/node": {"id": "country/KEN"},
}
_NOT_HELD = {
    "/internal/search/catalogue",
    "/internal/presentation/components/{id}/legacy",
    "/internal/presentation/components/{id}/legacy/data",
    "/internal/presentation/shares/{id}",
    "/internal/presentation/shares/{id}/history",
    "/internal/presentation/shares/{id}/slots/{slot}",
    "/internal/presentation/shares/{id}/slots/{slot}/data",
    "/internal/datasets/records/{id}/versions/{cv}/inputs",
    "/internal/presentation/datasets/{id}/versions/{cv}/recipe",
    "/internal/presentation/datasets/{id}/versions/{cv}/files/{digest}",
    "/internal/presentation/datasets/{id}/versions/{cv}/download",
    "/v2/graph/node/members",
    "/internal/graph/codes",
    "/internal/graph/schema/terms/un_system",
    "/internal/graph/schema/node",
}
"""The GET routes that answer an error in `test_question_to_chart`, whose fixtures hold no share,
v1 card, calculation, published search catalogue, group, code system or UN graph."""


def _every_get_changes_no_row(client, stores, ids) -> None:
    """Call each GET route of the contract, and compare the databases' rows before and after.
    `ids` names the first path parameter by the path part before it. A use moves a dataset's
    `last_used_at` once a day, so the sweep starts with one two days old."""
    chosen = {
        "axis": "unit",
        "name": "Kenya",
        "q": "population",
        "relation": "includes",
        "revision": "1",
        "code_system": "iso3",
    }
    with stores[0].transaction() as tx:
        tx.execute("UPDATE datasets.v2_dataset SET last_used_at = now() - interval '2 days'")
    before = [_rows(store) for store in stores]
    assert before[0]["datasets.v2_dataset"] and any(before[1].values())
    refused = {}
    for path, operations in contract()["paths"].items():
        if "get" not in operations:
            continue
        parameters = [
            contract()["components"]["parameters"][each["$ref"].rsplit("/", 1)[1]]
            if "$ref" in each
            else each
            for each in (
                *operations.get("parameters", ()),
                *operations["get"].get("parameters", ()),
            )
        ]
        params = {
            each["name"]: "country/KEN" if each["name"] == "id" else chosen[each["name"]]
            for each in parameters
            if each["in"] == "query" and each.get("required")
        }
        params |= _CHOSEN_QUERY.get(path, {})
        served = client.get(
            path.format(
                id=next((made for part, made in ids.items() if part in path), None),
                cv=ids["/versions/"],
                slot="0",
                digest="sha256:" + "0" * 64,
            ),
            params=params,
            headers={"x-dfo-principal": _RECORDS if "/records/" in path else _REFRESH},
        )
        if served.is_error:
            refused[path] = served.text
    assert refused.keys() == _NOT_HELD, refused
    assert [_rows(store) for store in stores] == before


class _Journey(NamedTuple):
    """The served v2 app with a chart of the version that a question's dataset built."""

    client: httpx.Client
    rig: _Rig
    components: LiveDatasetStore
    owner: dict[str, str]
    job: str
    dataset: str
    version: str
    chart: str


@contextmanager
def _question_to_chart(tmp_path, serve_catalogue, monkeypatch, request, shares=None, grants=()):
    """Answer `QUESTION`, build its dataset and chart it, all over HTTP. `shares` gives the stores
    of the share routes from the rig and the component database, and `grants` more first-party
    secrets."""
    request.getfixturevalue("_shared_resolvekit_pack")
    _enable_v2_identity(monkeypatch, request)
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setenv("RECORDS_PRINCIPAL", _RECORDS)
    database = request.getfixturevalue("store")
    components = request.getfixturevalue("component_database")
    owner = install_signer(tmp_path, monkeypatch)()
    reader = FakeGraph()
    facets, feed = materialise_double_from_obs(OBSERVATIONS)
    materialiser = with_member_arcs(facets, reader)
    rig = _rig(database, tmp_path, sync_budget_rows=1, dataset="unused", graph=materialiser)
    index = build_coverage_index(
        [("Count_Person", "f0", ABSENT_ENTITY, "country/KEN", list(map(int, YEARS)))],
        role_names={"Count_Person": RoleNames(donor=None, recipient="observationAbout")},
        facet_metadata={"f0": FacetMetadata(provenance_id="dc/base/WorldDevelopmentIndicators")},
    )
    rig.deps = replace(rig.deps, sdmx=feed, coverage=FakeCoverageService(index))
    rig.runtime = replace(rig.runtime, definition_deps=lambda: rig.deps)
    _install_surfaces(
        monkeypatch,
        serve_catalogue,
        tmp_path,
        rig,
        reader,
        materialiser,
        components,
        feed,
        shares and shares(rig, components),
        grants,
    )
    with feed, _serve_v2() as client:
        with _pinned_date():
            answer = client.post("/v2/search/resolve", json={"question": QUESTION})
        assert answer.status_code == 200, answer.text
        (part,) = answer.json()["parts"]
        assert part.get("dataset"), answer.text
        dataset = part["dataset"]["id"]
        made = client.post(
            f"/v2/datasets/{dataset}/versions",
            json={},
            headers={**owner, "Prefer": "wait=0"},
        )
        assert made.status_code == 202, made.text
        rig.run_worker(made.json()["id"])
        built = client.get(made.headers["location"])
        assert built.json()["status"] == "succeeded", built.text
        version = built.json()["result"]["version"]
        chart = client.post(
            "/v2/components",
            json={
                "kind": "line",
                "source": {"dataset": dataset, "version": version},
                "select": {"intent": {}},
            },
            headers={**owner, "Idempotency-Key": "9e6d994e4cf5421bbc4ea71e6f427611"},
        )
        assert chart.status_code == 201, chart.text
        yield _Journey(
            client=client,
            rig=rig,
            components=components,
            owner=owner,
            job=made.json()["id"],
            dataset=dataset,
            version=version,
            chart=chart.json()["id"],
        )


_BOTH_STORES = pytest.mark.skipif(
    not SERVER_DSN or not write_fixtures._PRESENTATION_DSN,
    reason="set both live store DSNs for the rehearsal",
)


@pytest.mark.live
@_BOTH_STORES
@pytest.mark.usefixtures("live_database")
def test_question_to_chart(tmp_path, serve_catalogue, monkeypatch, request):
    with _question_to_chart(tmp_path, serve_catalogue, monkeypatch, request) as made:
        client, dataset, version = made.client, made.dataset, made.version
        drawing = client.get(
            COMPONENT_DRAWING.format(component_id=made.chart),
            headers={"x-dfo-principal": _REFRESH},
        )
        assert drawing.status_code == 200, drawing.text
        card = drawing.json()
        assert card["kind"] == "line"
        assert card["source"]["dataset"]["id"] == dataset
        assert card["source"]["version"] == card["drawn_on"]["version"] == version
        rows = card["payload"]["rows"]
        assert len(rows) == len(YEARS)
        assert {r["time_period"]: r["value"] for r in rows} == dict(zip(YEARS, VALUES, strict=True))
        assert {(r["stat_var"], r["observationAbout"]) for r in rows} == {
            ("Count_Person", "country/KEN")
        }
        ids = {
            "/v2/datasets/": dataset,
            "/internal/presentation/datasets/": dataset,
            "/records/": dataset,
            "/jobs/": made.job,
            "/components/": made.chart,
            "/shares/": "Ab3dEf7h",
            "/versions/": version,
        }
        _every_get_changes_no_row(client, (made.rig.store, made.components), ids)


@pytest.mark.live
@pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN for the v2 journey")
def test_v2_without_v1_doors(live_database, tmp_path, serve_catalogue, monkeypatch, request):  # noqa: F811
    request.getfixturevalue("_shared_resolvekit_pack")
    database = request.getfixturevalue("store")
    _enable_v2_identity(monkeypatch, request)
    dataset, definition = _promotable()
    rig = _rig(database, tmp_path, sync_budget_rows=1, dataset=dataset)
    _store_definition(database, rig.dataset, definition)
    reader = FakeGraph()
    _install_surfaces(
        monkeypatch, serve_catalogue, tmp_path, rig, reader, member_walk_reader(reader), Store()
    )
    app = entry.create_v2_app()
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
        for payload in ({"query": "q"}, {"parts": [{}]}):
            unreadable = client.post(
                "/internal/presentation/shares",
                json={
                    "kind": "search",
                    "latest": True,
                    "payload": payload,
                    "write_token": "t" * 43,
                },
                headers={"x-dfo-principal": _REFRESH},
            )
            assert unreadable.status_code == 400, unreadable.text
            assert unreadable.json()["pointer"] == "/payload/parts"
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
    client = TestClient(entry.create_v2_app())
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
