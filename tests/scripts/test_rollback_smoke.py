"""The rollback smoke crosses image boundaries through compatible rows and mounted routes."""

from __future__ import annotations

import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from dfo_apis.presentation.shares.models import CreateAnswerShareBody
from dfo_apis.v2.components import _withhold_search_parts
from dfo_apis.v2.problems import install_problem_handlers
from dfo_data_tools.indexes.binding.release import current_release
from scripts.rollback_rehearsal_data import agent


class OperationRows:
    def __init__(self) -> None:
        self.rows: dict[str, SimpleNamespace] = {}

    def create(self, operation_id: str) -> str:
        self.rows[operation_id] = SimpleNamespace(id=operation_id, state="pending")
        return operation_id

    def get(self, operation_id: str) -> SimpleNamespace | None:
        return self.rows.get(operation_id)


@pytest.fixture
def rehearsal(monkeypatch, tmp_path):
    operations = OperationRows()
    shares: dict[str, dict] = {}
    worker_runs: list[tuple[str, str]] = []
    native_health = True

    def run_worker(_client, store, operation_id):
        row = store.get(operation_id)
        assert row is not None and row.state == "pending"
        if agent.runs_v1_operations():
            row.state = "done"
        worker_runs.append((operation_id, row.state))
        return {"id": operation_id, "status": 200, "state": row.state}

    def deployed(*, stripped):
        app = FastAPI()
        if stripped:
            install_problem_handlers(app)
            if native_health:

                @app.get("/v2")
                async def health():
                    return {"release": current_release().release_id}

            @app.post(agent._PRIVATE_SHARE, status_code=201)
            async def native_write(request: Request):
                proof = agent.share_proof()
                assert {name: request.headers[name] for name in proof} == proof
                assert request.headers["x-forwarded-for"] == agent.CLIENT
                body = CreateAnswerShareBody.model_validate(await request.json())
                assert body.write_token is not None
                assert body.cards == [] and body.answer is None
                shares["native01"] = {
                    "id": "native01",
                    "kind": body.share_kind,
                    "mode": "live" if body.latest else "snapshot",
                    "payload": body.payload,
                }
                return {"id": "native01", "write_token": body.write_token}

            @app.get(agent._PRIVATE_SHARE + "/{share_id}")
            async def native_read(share_id: str, request: Request):
                proof = agent.share_proof()
                assert {name: request.headers[name] for name in proof} == proof
                document = dict(shares[share_id])
                _withhold_search_parts(document, withdrawn=lambda _refs: set())
                return document
        else:

            async def historical_health():
                return {"ok": True}

            for _method, path, _status in agent.REQUESTS:
                app.add_api_route(path, historical_health, methods=["GET"])

            @app.get("/api/datasets/operations/{operation_id}")
            async def operation(operation_id: str):
                assert operations.get(operation_id) is not None
                return JSONResponse({"code": "operation_not_found"}, status_code=404)

            @app.post(agent._PUBLIC_SHARE, status_code=201)
            async def historical_write(request: Request):
                assert request.headers["x-forwarded-for"] == agent.CLIENT
                body = await request.json()
                assert body == agent.SHARE_BODY
                share_id = f"old{len(shares):05d}"
                shares[share_id] = {
                    "id": share_id,
                    "kind": "search",
                    "mode": "snapshot",
                    "payload": body["payload"],
                }
                return {"id": share_id}

            @app.get(agent._PUBLIC_SHARE + "/{share_id}")
            async def historical_read(share_id: str):
                return {"payload": shares[share_id]["payload"]}

        return TestClient(app)

    monkeypatch.setattr(agent, "bound_inputs", nullcontext)
    monkeypatch.setattr(agent, "operation_rows", lambda: operations)
    monkeypatch.setattr(agent, "worker_client", lambda _store: nullcontext())
    monkeypatch.setattr(agent, "run_operation", run_worker)
    monkeypatch.setattr(agent, "deployed_client", deployed)

    def smoke(tree, *, health=True):
        nonlocal native_health
        native_health = health
        monkeypatch.setattr(
            agent, "find_spec", lambda _module: None if tree == "head" else object()
        )
        return agent.smoke(tmp_path / "state.json", tree)

    return smoke, operations, shares, worker_runs


def test_stripped_and_historical_rounds_share_rows_both_ways(rehearsal, capsys):
    smoke, _, shares, worker_runs = rehearsal

    assert smoke("previous") == 0
    historical = json.loads(capsys.readouterr().out)
    assert historical["counts"] == {
        "requests": 9,
        "operations_finished": 1,
        "operations_polled": 2,
        "shares_written": 1,
        "shares_read": 1,
        "shares_of_other_trees": 0,
    }

    assert smoke("head") == 0
    native = json.loads(capsys.readouterr().out)
    assert native["counts"]["operations_left_pending"] == 1
    assert "operations_finished" not in native["counts"]
    assert native["counts"]["operations_polled"] == 2
    assert native["counts"]["shares_of_other_trees"] == 1

    assert smoke("previous") == 0
    rollback = json.loads(capsys.readouterr().out)
    assert rollback["counts"]["operations_finished"] == 2
    assert rollback["counts"]["shares_of_other_trees"] == 1
    assert shares["native01"]["payload"] == agent.SHARE_BODY["payload"]
    # The stripped image leaves the row the older one queued, and the older one finishes it.
    handoff = "rehearsal-previous-1-handoff"
    assert [run for run in worker_runs if run[0] == handoff] == [
        (handoff, "pending"),
        (handoff, "done"),
    ]


def test_a_tree_with_no_v1_row_before_it_reports_no_operation_count(rehearsal, capsys):
    """A leg fails on a zero count, so a rehearsal between two stripped images reports none."""
    smoke, _, _, _ = rehearsal

    assert smoke("head") == 0
    counts = json.loads(capsys.readouterr().out)["counts"]
    assert not [name for name in counts if name.startswith("operations")]


def test_stripped_health_route_must_answer_even_when_share_routes_work(rehearsal, capsys):
    smoke, _, _, _ = rehearsal
    assert smoke("head", health=False) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["shares_read"] == 1
    assert result["failures"] == ["GET /v2 answered 404, expected 200"]


def test_stripped_surface_refuses_legacy_health_and_public_shares():
    app = FastAPI()
    app.add_api_route(agent._SHARE_IMPORT, lambda: None, methods=["PUT"])
    surfaces = [SimpleNamespace(router=app.router)]
    agent._check_stripped_surfaces([])
    agent._check_stripped_surfaces(surfaces)

    app.add_api_route("/api/datasets/healthz", lambda: None, methods=["GET"])
    with pytest.raises(SystemExit, match=r"still mount.*healthz"):
        agent._check_stripped_surfaces(surfaces)

    public = FastAPI()
    public.add_api_route(agent._PUBLIC_SHARE + "/{share_id}", lambda: None, methods=["GET"])
    with pytest.raises(SystemExit, match=r"still mount.*shares"):
        agent._check_stripped_surfaces([SimpleNamespace(router=public.router)])


def test_stripped_smoke_fails_on_a_missing_historical_operation_row(rehearsal, capsys):
    smoke, operations, _, _ = rehearsal
    assert smoke("previous") == 0
    capsys.readouterr()
    del operations.rows["rehearsal-previous-1-own"]

    assert smoke("head") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["operations_left_pending"] == 1
    assert result["failures"] == ["operation rehearsal-previous-1-own is missing, expected done"]


def test_stripped_smoke_fails_on_a_historical_payload_without_saved_parts(rehearsal, capsys):
    smoke, _, shares, _ = rehearsal
    assert smoke("previous") == 0
    capsys.readouterr()
    shares["old00000"]["payload"] = {"query": "rollback rehearsal"}

    assert smoke("head") == 1
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["shares_read"] == 1
    assert result["failures"] == [
        "GET /internal/presentation/shares/old00000 answered 404, expected 200"
    ]
