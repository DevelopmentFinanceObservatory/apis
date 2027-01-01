"""The local v2 smoke uses the native public and first-party request contracts."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from jsonschema import Draft202012Validator

_LOCAL = Path(__file__).parents[2] / "scripts" / "local-stack"


@pytest.fixture
def smoke(monkeypatch):
    monkeypatch.syspath_prepend(str(_LOCAL))
    spec = importlib.util.spec_from_file_location("local_stack_smoke_v2", _LOCAL / "smoke_v2.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_snapshot_controls_post_native_contracts_and_read_the_exact_share(smoke, monkeypatch):
    spec = "spec_" + "a" * 32
    version = "cv_" + "b" * 32
    component = "comp_" + "0" * 26
    share = "AbCd1234"
    calls = []
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "refresh-test")
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", "caller-test")
    monkeypatch.setattr(
        smoke,
        "_psql",
        lambda sql: f"component|{component}\npin|share:{share}" if "holder_kind" in sql else "t|t",
    )
    monkeypatch.setattr(smoke, "read_version", lambda *args: {"id": version})
    monkeypatch.setattr(
        smoke, "create_version", lambda *args, **kwargs: (None, {"retention": "kept"})
    )

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        path = request.url.path
        headers = {"x-dfo-commit": "test", "cache-control": "no-store"}
        if (request.method, path) == ("POST", "/v2/components"):
            body = json.loads(request.content)
            schema = smoke._absolute_refs(
                smoke.SPEC["components"]["schemas"]["ComponentCreateRequest"]
            )
            assert not list(Draft202012Validator(schema, registry=smoke.REGISTRY).iter_errors(body))
            assert body == {"kind": "table", "source": {"dataset": spec, "version": version}}
            assert request.headers["idempotency-key"]
            assert request.headers["x-dfo-caller-principal"] == "caller-test"
            headers["cache-control"] = "no-store, no-transform"
            return httpx.Response(
                201,
                headers=headers,
                json={
                    "id": component,
                    "kind": "table",
                    "revision": 1,
                    "revisions": [],
                    "published": True,
                    "listed": False,
                    "created_at": "2026-01-01T00:00:00Z",
                },
            )
        if (request.method, path) == ("POST", "/internal/presentation/shares"):
            body = json.loads(request.content)
            schema = smoke._absolute_refs(smoke.SPEC["components"]["schemas"]["StoredShareCreate"])
            assert not list(Draft202012Validator(schema, registry=smoke.REGISTRY).iter_errors(body))
            assert request.headers["x-dfo-principal"] == "refresh-test"
            assert body["latest"] is False and body["kind"] == "search"
            assert body["answer"]["parts"] == [
                {"part_index": 0, "dataset": spec, "version": version}
            ]
            return httpx.Response(
                201, headers=headers, json={"id": share, "write_token": body["write_token"]}
            )
        if (request.method, path) == ("GET", f"/internal/presentation/shares/{share}"):
            assert request.headers["x-dfo-principal"] == "refresh-test"
            return httpx.Response(
                200,
                headers=headers,
                json={
                    "id": share,
                    "kind": "search",
                    "mode": "snapshot",
                    "title": None,
                    "revision": 1,
                    "created_at": "2026-01-01T00:00:00Z",
                    "slots": [],
                    "payload": {"version_parts": [{"spec_id": spec, "content_version": version}]},
                },
            )
        if (request.method, path) == ("GET", f"/v2/datasets/{spec}/versions"):
            headers["cache-control"] = "public, max-age=0, must-revalidate, s-maxage=60"
            return httpx.Response(
                200,
                headers=headers,
                json={
                    "items": [
                        {
                            "id": version,
                            "retention": "kept",
                            "built_at": "2026-01-01T00:00:00Z",
                            "href": f"/v2/datasets/{spec}/versions/{version}",
                        }
                    ]
                },
            )
        pytest.fail(f"unexpected request {request.method} {path}")

    with httpx.Client(
        base_url="http://local.invalid", transport=httpx.MockTransport(reply)
    ) as client:
        smoke.check_keep(client, spec, version, "Count_Person")
    assert [(request.method, request.url.path) for request in calls] == [
        ("POST", "/v2/components"),
        ("POST", "/internal/presentation/shares"),
        ("GET", f"/internal/presentation/shares/{share}"),
        ("GET", f"/v2/datasets/{spec}/versions"),
    ]


def test_native_seed_registers_every_fixture_without_a_v1_route(smoke, monkeypatch):
    monkeypatch.syspath_prepend(str(_LOCAL))
    spec = importlib.util.spec_from_file_location("local_stack_seed_v2", _LOCAL / "seed_v2.py")
    assert spec and spec.loader
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    readings = smoke.load_fixture().readings
    seen = []

    def reply(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/v2/datasets")
        body = json.loads(request.content)
        schema = smoke._absolute_refs(smoke.SPEC["components"]["schemas"]["DatasetCreateRequest"])
        assert not list(Draft202012Validator(schema, registry=smoke.REGISTRY).iter_errors(body))
        assert body["definition"]["identity_version"] == 2
        seen.append(body["definition"])
        dataset_id, _ = seed.prepare_definition(body["definition"], rules=seed.enabled_rules())
        return httpx.Response(201, json={"id": dataset_id})

    with httpx.Client(
        base_url="http://local.invalid", transport=httpx.MockTransport(reply)
    ) as client:
        seeded = seed.seed(client, readings)
    assert len(seeded) == len(seen) == len(readings) == 5
    assert [entry["name"] for entry in seeded] == [reading.name for reading in readings]
    assert seen[0]["shape"] == {"variable": readings[0].stat_vars[0]}
    assert seen[0]["roles"] == {
        "provider": ["country/DEU"],
        "recipient": ["country/KEN", "country/GHA", "country/NGA"],
    }
    assert "family" in seen[-1]


def test_native_seed_refuses_a_mismatched_registered_id(smoke, monkeypatch):
    monkeypatch.syspath_prepend(str(_LOCAL))
    spec = importlib.util.spec_from_file_location("local_stack_seed_v2", _LOCAL / "seed_v2.py")
    assert spec and spec.loader
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    reading = smoke.load_fixture().readings[0]
    transport = httpx.MockTransport(
        lambda request: httpx.Response(201, json={"id": "spec_" + "0" * 32})
    )
    with (
        httpx.Client(base_url="http://local.invalid", transport=transport) as client,
        pytest.raises(RuntimeError, match="expected"),
    ):
        seed.seed(client, [reading])


def test_local_app_enables_component_writes_only_for_the_mounted_group(monkeypatch):
    from contextlib import nullcontext

    from fastapi import FastAPI

    monkeypatch.syspath_prepend(str(_LOCAL))
    spec = importlib.util.spec_from_file_location("local_stack_app", _LOCAL / "local_app.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", "http://local.invalid")
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setattr(
        module, "datasets_link", lambda: SimpleNamespace(cell=object(), running_analyses=object())
    )
    monkeypatch.setattr(module, "load_fixture", lambda: object())
    monkeypatch.setattr(module, "bound_served_release", lambda _: nullcontext())
    monkeypatch.setattr(module, "get_release_service", lambda: object())
    monkeypatch.setattr(module, "coverage", lambda _: object())
    monkeypatch.setattr(module, "graph_reader", lambda _: object())
    monkeypatch.setattr(module, "sdmx_client", lambda _: object())
    monkeypatch.setattr(module, "fake_catalogue_service", lambda: object())
    monkeypatch.setattr(module, "datasets_surface", lambda **kwargs: object())
    monkeypatch.setattr(module, "build_presentation_surface", lambda *args, **kwargs: object())
    monkeypatch.setattr(module, "platform_create_app", lambda *args, **kwargs: FastAPI())
    monkeypatch.setattr(module, "InProcessTaskClient", lambda _: object())
    monkeypatch.setattr(module, "graph_nodes", lambda _: {})
    monkeypatch.setattr(module, "mount_v2", lambda *args: None)
    captured = []
    monkeypatch.setattr(
        module,
        "build_v2_app",
        lambda groups, **kwargs: captured.append((groups, kwargs)) or FastAPI(),
    )
    monkeypatch.setattr(module, "v2_route_groups", lambda: ("service", "datasets", "components"))
    module.create_app()
    assert module.RouteGroup.COMPONENTS in captured[0][0]
    assert captured[0][1]["component_writes"] is True
    monkeypatch.setattr(module, "v2_route_groups", lambda: ("service", "datasets"))
    module.create_app()
    assert captured[1][1]["component_writes"] is False


def test_the_local_launcher_mounts_the_routes_its_seed_and_smoke_use(monkeypatch):
    from dfo_apis.app import datasets_link, v2_route_groups
    from dfo_apis.v2.mount import RouteGroup, build_v2_app

    launcher = (_LOCAL / "stack.sh").read_text()
    flags = launcher.split("V2_SETTINGS=(", 1)[1].split(")", 1)[0].split()
    monkeypatch.delenv("DFO_V2_IDENTITY", raising=False)
    for name in flags:
        monkeypatch.setenv(name, "1")
    app = build_v2_app(
        [RouteGroup(group) for group in v2_route_groups()],
        datasets_deps=datasets_link().cell,
        component_writes="DFO_V2_COMPONENT_WRITES" in flags,
    )
    offered = {
        (method, route.path) for route in app.state.offered_routes for method in route.methods
    }
    assert ("GET", "/v2") in offered
    assert ("POST", "/v2/components") in offered
    assert ("POST", "/internal/presentation/shares") in offered
    if "scripts/local-stack/seed_v2.py" in launcher:
        assert ("POST", "/v2/datasets") in offered


@pytest.mark.parametrize(("asked", "waited"), [(0, 2.0), (30, 30)])
def test_a_dispatched_job_waits_on_the_local_clients_timer(monkeypatch, asked, waited):
    monkeypatch.syspath_prepend(str(_LOCAL))
    module = importlib.import_module("in_process_tasks")
    timers = []

    def timer(seconds, _run, args):
        timers.append((seconds, args))
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(module.threading, "Timer", timer)
    queued = SimpleNamespace(
        id="job_1",
        kind="file",
        state="pending",
        dispatched_at=None,
        submission_count=1,
        priority="background",
    )
    module.dispatch_job_if_due(
        queued,
        job_store=SimpleNamespace(mark_dispatched=lambda *args, **kwargs: queued),
        task_client=module.InProcessTaskClient(None),
        delay_seconds=asked,
    )
    assert timers == [(waited, ("job_1", 1))]
