"""The head launcher must not replace the service revision being measured."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from scripts import eval_v2_app
from scripts.stage_eval_resubmits import seed
from search.eval.bank_cli import case_requests

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("selected", ["actual", "different"])
def test_launcher_checks_the_imported_checkout(selected, tmp_path):
    root = ROOT if selected == "actual" else tmp_path
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/eval_v2_app.py"), "--check-source"],
        cwd=ROOT,
        env={
            **os.environ,
            "SEARCH_GRAPH_BASE": "https://graph.invalid",
            "EVAL_SELECTED_CHECKOUT": str(root),
            "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'packages/dfo-data-tools/src'}:{ROOT}",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if selected == "actual":
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert "was not loaded from the selected checkout" in result.stderr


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
    from fastapi.testclient import TestClient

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


def test_replay_disables_stamp_sweeps_and_task_submission(monkeypatch, tmp_path):
    from contextlib import nullcontext

    import dfo_apis.app as entrypoint
    from dfo_apis.datasets.doors import surface
    from dfo_apis.datasets.serving.operations.task_client import NullTaskClient
    from search.eval import reader_bank

    monkeypatch.setenv(reader_bank.STORE_ENV, str(tmp_path))
    monkeypatch.setenv(reader_bank.MISSES_ENV, str(tmp_path / "misses"))
    monkeypatch.setattr(reader_bank, "fallback_reads", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(eval_v2_app, "check_launch", lambda: None)
    monkeypatch.setattr(eval_v2_app, "install_guide_proof", lambda app: None)

    def dependencies(*, task_client=None):
        return task_client

    monkeypatch.setattr(surface, "datasets_surface", dependencies)
    monkeypatch.setattr(entrypoint, "create_v2_app", lambda: surface.datasets_surface())
    client = eval_v2_app.replay_v2_app()
    assert isinstance(client, NullTaskClient)
    with pytest.raises(NotImplementedError):
        client.enqueue(operation_id="fixture", submission_count=1)
    assert surface.datasets_surface is dependencies
    monkeypatch.setattr(entrypoint, "create_v2_app", lambda: None)
    with pytest.raises(RuntimeError, match="isolate"):
        eval_v2_app.replay_v2_app()
