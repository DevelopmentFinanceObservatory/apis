"""The head launcher must not replace the service revision being measured."""

import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from scripts import eval_v2_app
from scripts.stage_eval_resubmits import seed
from search.eval.bank_cli import case_requests

ROOT = Path(__file__).resolve().parents[2]


def test_launcher_checks_the_imported_checkout(tmp_path):
    eval_v2_app.check_source(ROOT)
    with pytest.raises(RuntimeError, match="was not loaded from the selected checkout"):
        eval_v2_app.check_source(tmp_path)


@pytest.mark.parametrize("with_identity", [False, True])
def test_native_launch_requires_identity_writes(monkeypatch, with_identity):
    from dfo_apis.stores.specs.runtime import opens_new_definitions

    for group in ("SERVICE", "DATASETS", "SEARCH"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    monkeypatch.setenv("DFO_V2_IDENTITY", str(with_identity))
    opens_new_definitions.cache_clear()
    try:
        if with_identity:
            eval_v2_app.check_launch()
        else:
            with pytest.raises(RuntimeError, match="DFO_V2_IDENTITY"):
                eval_v2_app.check_launch()
    finally:
        opens_new_definitions.cache_clear()


def test_native_launch_requires_search_routes(monkeypatch):
    monkeypatch.setenv("DFO_V2_MOUNT_SERVICE", "true")
    monkeypatch.setenv("DFO_V2_MOUNT_DATASETS", "true")
    monkeypatch.delenv("DFO_V2_MOUNT_SEARCH", raising=False)
    with pytest.raises(RuntimeError, match="search"):
        eval_v2_app.check_launch()


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"members": [{"ref": "statVar/control"}], "served_count": 1}, None),
        ({"members": [], "served_count": 0}, RuntimeError),
        ({"members": [{"ref": "statVar/control"}], "served_count": 2}, httpx.RemoteProtocolError),
    ],
)
def test_members_control_reads_the_seeded_case(body, error):
    registered = {}

    class Registry:
        def register_definition(self, *, supplied_spec_id, **_fields):
            registered[supplied_spec_id] = SimpleNamespace(
                spec_id=supplied_spec_id, identity_version="spec1"
            )

    class Reader:
        def read_definition(self, dataset_id):
            return registered[dataset_id]

    assert seed(case_requests(("spec-std-01",)), registry=Registry(), reader=Reader()) == 1
    (dataset_id,) = registered
    requests = []

    def respond(request):
        assert request.url.host == "127.0.0.1"
        assert request.method == "GET"
        requests.append(request.url.path)
        if request.url.path == "/v2/openapi.json":
            return httpx.Response(
                200,
                json={
                    "paths": {
                        "/v2/search/resolve": {"post": {}},
                        "/v2/datasets/{id}": {"get": {}},
                    }
                },
            )
        assert request.url.path == f"/internal/datasets/records/{dataset_id}/members"
        assert request.headers.get_list("x-dfo-principal") == ["local-records-grant"]
        return httpx.Response(200, json=body)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        if error is None:
            eval_v2_app.check_reads(8101, principal="local-records-grant", client=client)
        else:
            with pytest.raises(error):
                eval_v2_app.check_reads(8101, principal="local-records-grant", client=client)
    assert requests == ["/v2/openapi.json", f"/internal/datasets/records/{dataset_id}/members"]


def test_guide_proof_exposes_the_served_release(monkeypatch):
    from fastapi import FastAPI

    from dfo_data_tools.release.serving import service
    from search.engine import deps

    class Shared:
        async def ready(self, *, timeout_s):
            from dataclasses import make_dataclass

            index = make_dataclass(
                "Index", [("failed_reads", bool), ("may_omit_published_skills", bool)]
            )
            return index(False, False)

    monkeypatch.setattr(deps, "SEARCH_DEPS_SLOT", lambda _: SimpleNamespace(skills_index=Shared()))
    monkeypatch.setattr(
        service,
        "get_release_service",
        lambda: SimpleNamespace(snapshot=lambda: SimpleNamespace(release_id="served-release")),
    )
    app = FastAPI()
    eval_v2_app.install_guide_proof(app)
    with TestClient(app) as client:
        body = client.get("/internal/eval/guide-index").json()
    assert body["complete"] is True
    assert body["release"] == "served-release"


def test_each_parser_read_carries_the_id_of_its_question(monkeypatch):
    from fastapi import FastAPI

    from dfo_apis.search.runtime.clients import parser_service

    seen = []
    both_waiting = asyncio.Event()

    async def replay(request):
        seen.append((json.loads(request.content), request.headers.get("x-eval-request")))
        if len(seen) == 2:
            both_waiting.set()
        await both_waiting.wait()
        return httpx.Response(200)

    shared = httpx.AsyncClient(transport=httpx.MockTransport(replay))
    monkeypatch.setattr(parser_service, "_client", lambda: shared)
    app = FastAPI()

    @app.post("/ask/{name}")
    async def ask(name: str):
        await asyncio.create_task(parser_service._client().post("http://parser.test", json=name))

    eval_v2_app.forward_request_ids(app)

    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://app.test") as client:
            await asyncio.gather(
                *(client.post(f"/ask/{n}", headers={"x-eval-request": f"id-{n}"}) for n in "ab")
            )
            await client.post("/ask/c")

    asyncio.run(go())
    assert sorted(seen) == [("a", "id-a"), ("b", "id-b"), ("c", None)]


def test_the_replay_app_refuses_tasks_and_replays_the_fallback(monkeypatch, tmp_path):
    """The Datasets surface of the app the launcher serves takes the client that refuses
    every task, which also turns off its startup sweep, and the app sends eval ids on."""
    from dfo_apis.datasets.doors import surface
    from dfo_apis.search.runtime.clients import parser_service
    from dfo_apis.stores.specs.runtime import opens_new_definitions
    from search.eval import reader_bank

    store, misses = tmp_path / "bank.jsonl", tmp_path / "misses.jsonl"
    monkeypatch.setenv(reader_bank.STORE_ENV, str(store))
    monkeypatch.setenv(reader_bank.MISSES_ENV, str(misses))
    monkeypatch.setenv("DFO_DATASETS_SURFACE", "true")
    for group in ("SERVICE", "DATASETS", "SEARCH"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    opens_new_definitions.cache_clear()
    shared_client = parser_service._client
    monkeypatch.setattr(parser_service, "_client", shared_client)  # restored after the test
    with (
        patch.object(reader_bank, "fallback_reads", return_value=nullcontext()) as fallback,
        patch.object(surface, "datasets_surface", wraps=surface.datasets_surface) as built,
    ):
        try:
            app = eval_v2_app.replay_v2_app()
        finally:
            opens_new_definitions.cache_clear()

    assert parser_service._client is not shared_client
    fallback.assert_called_once_with(store, misses=misses)
    (build,) = built.call_args_list
    with pytest.raises(NotImplementedError):
        build.kwargs["task_client"].enqueue(operation_id="fixture", submission_count=1)
    assert TestClient(app).get("/v2/openapi.json").status_code == 200
