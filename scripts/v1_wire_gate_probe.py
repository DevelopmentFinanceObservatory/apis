"""Dump one source tree's v1 wire for `scripts/v1_wire_gate.py`.

The gate runs this file with the tree's own interpreter, from the tree's root, under
`env -i` and the gate's environment file:

    python -B v1_wire_gate_probe.py seed <release-dir>
    python -B v1_wire_gate_probe.py dump <release-dir> <data-dir> <work-dir> <out.json>
    python -B v1_wire_gate_probe.py record <release-dir> <data-dir> <work-dir> <leg>

`seed` builds the session release the tree's test support builds, once, into
`<release-dir>`. The gate seeds with the base tree and both trees read that one release.
`dump` writes the static wire (OpenAPI documents, route tables with hidden routes,
middleware, code registries) of the deployed app and of the worker app, then answers
`corpus/probes.json` without a lifespan, then each other `corpus/<leg>.json` through
its module in `v1_wire_gate_legs`, in an app of its own with its lifespan entered. Every
socket connection beyond loopback is refused, and a leg that tried one fails, naming the
host, even when the tree's client absorbs the error. `record` answers one leg with the network open, so the
leg's inputs record the exchanges its app makes.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import socket
import sys
import tempfile
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

V1_SURFACE_FLAGS = ("DATASETS", "GRAPH", "PRESENTATION", "SKILLS")
DROPPED_HEADERS = frozenset({"date", "content-length", "server-timing"})


LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


# Hosts a replay tried to reach without the recorder, in the order refused.
REFUSED: list[str] = []


def refuse(address: object, kind: str) -> OSError:
    host = address[0] if isinstance(address, tuple) and address else address
    REFUSED.append(str(host))
    return OSError(f"v1 wire gate: {kind} refused {host!r}")


def deny_network() -> None:
    """Refuse every outbound connection and name lookup in this process except to
    loopback, where the database legs' Postgres and storage emulator listen. Each refused
    host joins `REFUSED`, so a leg whose client swallows the error still fails."""
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex
    getaddrinfo, create_connection = socket.getaddrinfo, socket.create_connection

    def local(address: object) -> bool:
        return isinstance(address, str) or (
            isinstance(address, tuple) and bool(address) and address[0] in LOOPBACK
        )

    def guarded_connect(self: socket.socket, address: object) -> None:
        if not local(address):
            raise refuse(address, "network")
        return connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: object) -> int:
        if not local(address):
            raise refuse(address, "network")
        return connect_ex(self, address)

    def guarded_getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if host not in LOOPBACK:
            REFUSED.append(str(host))
            raise socket.gaierror(f"v1 wire gate: name lookup refused {host!r}")
        return getaddrinfo(host, *args, **kwargs)

    def guarded_create_connection(address: tuple, *args: object, **kwargs: object) -> object:
        if not local(address):
            raise refuse(address, "network")
        return create_connection(address, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]


def seed(release_dir: Path) -> None:
    from tests.data_tools.release.support import build_session_release

    build_session_release((release_dir / "releases").as_uri())


@contextlib.contextmanager
def bound_inputs(release_dir: Path):
    import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
    from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_served_release
    from dfo_data_tools.release.serving.service import get_release_service
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        fake_catalogue_service,
    )

    os.environ[URI_ENV_VAR] = (release_dir / "releases").as_uri()
    with contextlib.ExitStack() as stack:
        stack.enter_context(catalogue_service.singleton.poisoned_for_test(fake_catalogue_service()))
        stack.enter_context(bound_served_release(get_release_service()))
        yield


def endpoint_name(endpoint: Any) -> str | None:
    if endpoint is None:
        return None
    return f"{endpoint.__module__}.{getattr(endpoint, '__qualname__', endpoint)}"


def route_rows(routes: Any) -> list[dict[str, Any]]:
    """Every route the app dispatches, including routes hidden from the schema and
    routes of included routers."""
    from fastapi import routing

    included = getattr(routing, "_IncludedRouter", None)
    effective = getattr(routing, "_EffectiveRouteContext", None)
    rows: list[dict[str, Any]] = []
    for route in routes:
        if included is not None and isinstance(route, included):
            rows.extend(route_rows(route.effective_candidates()))
            rows.extend(route_rows(route.effective_low_priority_routes()))
            continue
        if effective is not None and isinstance(route, effective):
            prefix = route.frontend_prefix or ""
            path = route.path if prefix and route.path.startswith(prefix) else prefix + route.path
            kind = type(route.original_route).__name__
        else:
            path = getattr(route, "path", "")
            kind = type(route).__name__
        rows.append(
            {
                "kind": kind,
                "path": path,
                "methods": sorted(getattr(route, "methods", None) or []),
                "name": getattr(route, "name", None),
                "include_in_schema": getattr(route, "include_in_schema", None),
                "endpoint": endpoint_name(getattr(route, "endpoint", None)),
            }
        )
    return rows


def middleware_rows(app: Any) -> list[str]:
    return [getattr(m.cls, "__qualname__", str(m.cls)) for m in app.user_middleware]


def app_wire(app: Any) -> dict[str, Any]:
    return {
        "openapi": app.openapi(),
        "routes": route_rows(app.routes),
        "middleware": middleware_rows(app),
    }


def code_registries() -> dict[str, Any]:
    from dfo_apis.app import all_surfaces
    from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE

    registries = {
        surface.name: {code: list(row) for code, row in surface.codes.items()}
        for surface in all_surfaces()
    }
    registries["_platform"] = {code: list(row) for code, row in PLATFORM_CODE_CATALOGUE.items()}
    return json.loads(json.dumps(registries, default=str))


def deployed_app() -> Any:
    from dfo_apis.app import create_app

    return create_app()


def worker_app() -> Any:
    os.environ["DFO_WORKER_SURFACE"] = "1"
    try:
        return deployed_app()
    finally:
        del os.environ["DFO_WORKER_SURFACE"]


def answer(client: Any, request: dict[str, Any]) -> dict[str, Any]:
    try:
        response = client.request(
            request["method"],
            request["path"],
            headers=request.get("headers") or {},
            json=request.get("body"),
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    try:
        body: Any = response.json()
    except ValueError:
        body = response.text
    return {
        "status": response.status_code,
        "headers": {
            name: value
            for name, value in sorted(response.headers.items())
            if name not in DROPPED_HEADERS
        },
        "body": body,
    }


def fetched(client: Any, path: str) -> dict[str, Any]:
    """The bytes `path` answers with, as digests: the whole body's sha256, and for a zip
    each member's, so a change inside an artefact names the member."""
    import hashlib
    import io
    import zipfile

    try:
        response = client.get(path)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    body = response.content
    result: dict[str, Any] = {
        "status": response.status_code,
        "content-type": response.headers.get("content-type"),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    if zipfile.is_zipfile(io.BytesIO(body)):
        with zipfile.ZipFile(io.BytesIO(body)) as bundle:
            result["members"] = {
                name: hashlib.sha256(bundle.read(name)).hexdigest()
                for name in sorted(bundle.namelist())
            }
    return result


POINTER_FIELD = re.compile(r"\{(/[^{}]*)\}")


def pointed(document: Any, pointer: str) -> Any:
    for segment in pointer.lstrip("/").split("/"):
        segment = segment.replace("~1", "/").replace("~0", "~")
        document = document[int(segment)] if isinstance(document, list) else document[segment]
    return document


def filled(read: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    """`read` with each `{<json pointer>}` in its path and header values taken from the
    first answer."""

    def fill(text: str) -> str:
        return POINTER_FIELD.sub(lambda match: str(pointed(first, match.group(1))), text)

    headers = {name: fill(value) for name, value in (read.get("headers") or {}).items()}
    fields = {name: fill(value) for name, value in (read.get("fields") or {}).items()}
    return {**read, "path": fill(read["path"]), "headers": headers, "fields": fields}


def answer_all(
    client: Any,
    requests: list[dict[str, Any]],
    seed: Callable[[str, dict[str, str]], None] | None = None,
) -> list[dict[str, Any]]:
    """Answer each request once, or twice when it is marked `repeat` (a miss, then a
    hit), then each step named in `then`. A step is a read, whose path and headers may
    name values of the first answer by JSON pointer, as in
    `/api/datasets/{/body/dataset_id}`, a fetch, `{"fetch": <path>}`, which answers the
    digests of the bytes the path serves (`fetched`), or a seed, `{"seed": <name>, "fields": {...}}`,
    which writes state no v1 request can write through the leg's `seed` and answers
    nothing."""
    answers = []
    for request in requests:
        given = [answer(client, request)]
        if request.get("repeat"):
            given.append(answer(client, request))
        for step in request.get("then", []):
            try:
                if "fetch" in step:
                    path = filled({"path": step["fetch"]}, given[0])["path"]
                    given.append(fetched(client, path))
                    continue
                if "seed" in step:
                    if seed is None:
                        raise ValueError(f"the leg has no seed for {step['seed']!r}")
                    fields = filled({"path": "", **step}, given[0])["fields"]
                    seed(step["seed"], fields)
                    continue
                given.append(answer(client, filled(step, given[0])))
            except (KeyError, IndexError, TypeError, ValueError) as missing:
                given.append({"error": f"step names no value: {missing!r}"})
        answers.append({"id": request["id"], "answers": given})
    return answers


def leg_names(data: Path) -> list[str]:
    return sorted(p.stem for p in (data / "corpus").glob("*.json") if p.stem != "probes")


def corpus_rows(data: Path, name: str) -> list[dict[str, Any]]:
    return json.loads((data / "corpus" / f"{name}.json").read_text(encoding="utf-8"))


# Background startup builds a leg waits for before its first request.
STARTUP_TASKS = frozenset({"graph-schema-warm"})


def await_startup_builds(client: Any, *, limit: float) -> list[str]:
    """Wait, at most `limit` seconds, for the app's background startup builds on its own
    event loop: the Skills index's first build attempt and the Graph schema warm. Each
    tree then answers its first request from the same built state, in recording and in
    replay alike. Returns the builds still running at the limit."""
    import asyncio

    async def builds() -> list[str]:
        from dfo_data_tools.indexes.skills_index import shared

        waits = [task for task in asyncio.all_tasks() if task.get_name() in STARTUP_TASKS]
        index = shared.singleton._instance
        first_build = (
            None if index is None else asyncio.ensure_future(index.wait_for_first_build_attempt())
        )
        if first_build is not None:
            waits.append(first_build)
        pending: set[asyncio.Future[Any]] = set()
        if waits:
            _, pending = await asyncio.wait(waits, timeout=limit)
        if first_build is not None:
            first_build.cancel()
        return sorted(
            "skills-index-first-build" if task is first_build else task.get_name()
            for task in pending
        )

    return client.portal.call(builds)


def replay_leg(data: Path, work: Path, leg: str, *, recording: bool) -> list[dict[str, Any]]:
    """Answer one leg's corpus through an app of its own, with its lifespan entered."""
    from fastapi.testclient import TestClient
    from v1_wire_gate_legs import leg_inputs, leg_module, transport

    module = leg_module(leg)
    for flag in V1_SURFACE_FLAGS:
        os.environ[f"DFO_{flag}_SURFACE"] = "1" if flag in module.SURFACES else "0"
    # The app is built after the leg's inputs set the environment it reads.
    REFUSED.clear()
    # Live reads are slower, so a recording waits longer for the app's startup reads.
    quiet, limit = (5.0, 300.0) if recording else (1.0, 120.0)
    with (
        leg_inputs(module, data, work, recording=recording),
        TestClient(deployed_app(), raise_server_exceptions=False) as live,
    ):
        # Live builds run to the schema warm's recording deadline.
        pending = await_startup_builds(live, limit=900.0 if recording else 120.0)
        if pending:
            raise TimeoutError(f"{leg}: startup builds still running: {', '.join(pending)}")
        if not transport.ACTIVITY.settle(quiet=quiet, limit=limit):
            raise TimeoutError(f"{leg}: upstream reads did not settle before the corpus")
        seed = getattr(module, "seed", None)
        answers = answer_all(
            live,
            corpus_rows(data, leg),
            None if seed is None else lambda name, fields: seed(work, name, fields),
        )
        if not transport.ACTIVITY.settle(quiet=quiet, limit=limit):
            raise TimeoutError(f"{leg}: upstream reads did not settle after the corpus")
    if REFUSED:
        hosts = ", ".join(sorted(set(REFUSED)))
        raise ConnectionRefusedError(f"{leg}: connections outside the recorder to {hosts}")
    return answers


SECRET_NAME = re.compile(r"key|token|secret|password|credential", re.I)


def settings_models() -> dict[str, Any]:
    """Every pydantic settings model the built apps imported, read at the gate
    environment: each field's value, a secret replaced by its kind, or the error and the
    missing fields when the model refuses that environment."""
    from pydantic import ValidationError
    from pydantic_settings import BaseSettings

    def every(cls: type) -> list[type]:
        found = []
        for sub in cls.__subclasses__():
            found += [sub, *every(sub)]
        return found

    models: dict[str, Any] = {}
    for cls in every(BaseSettings):
        name = f"{cls.__module__}.{cls.__qualname__}"
        if "<locals>" in name or not name.startswith(("dfo_apis.", "search.", "dfo_data_tools.")):
            continue
        try:
            # pydantic dumps a SecretStr as asterisks; a plain str named like a secret is
            # replaced by its kind below.
            values = cls().model_dump(mode="json")
        except ValidationError as exc:
            models[name] = {"refused": sorted(".".join(map(str, e["loc"])) for e in exc.errors())}
            continue
        except Exception as exc:  # a model that cannot read this environment at all
            models[name] = {"refused": type(exc).__name__}
            continue
        models[name] = {
            field: f"<{type(value).__name__}>"
            if SECRET_NAME.search(field) and isinstance(value, str) and value
            else value
            for field, value in values.items()
        }
    return models


def dump(release_dir: Path, data: Path, work: Path, out: Path) -> None:
    from fastapi.testclient import TestClient

    leaked = sorted(name for name in os.environ if name.startswith("DFO_V2"))
    if leaked:
        raise SystemExit(f"v2 settings reached the probe: {leaked}")
    result: dict[str, Any] = {"python": sys.version.split()[0]}
    with bound_inputs(release_dir):
        for flag in V1_SURFACE_FLAGS:
            os.environ[f"DFO_{flag}_SURFACE"] = "1"
        app = deployed_app()
        REFUSED.clear()
        result["static"] = {
            "deployed": app_wire(app),
            "worker": app_wire(worker_app()),
            "codes": code_registries(),
            "settings": settings_models(),
        }
        client = TestClient(app, raise_server_exceptions=False)
        result["probe"] = answer_all(client, corpus_rows(data, "probes"))
        result["replay"], result["leg_errors"] = {}, {}
        if REFUSED:
            hosts = ", ".join(sorted(set(REFUSED)))
            result["leg_errors"]["static-and-probes"] = (
                f"ConnectionRefusedError: static wire and probes reached {hosts}"
            )
        for leg in leg_names(data):
            try:
                result["replay"][leg] = replay_leg(data, work, leg, recording=False)
            except Exception:  # a failed leg fails the gate; the others still report
                result["leg_errors"][leg] = traceback.format_exc()[-3000:]
    out.write_text(json.dumps(result, indent=1, sort_keys=True, default=str), encoding="utf-8")


def record(release_dir: Path, data: Path, work: Path, leg: str) -> None:
    """Answer one leg with the network open, so its `inputs` record the exchanges."""
    with bound_inputs(release_dir):
        answers = replay_leg(data, work, leg, recording=True)
    for row in answers:
        for answer in row["answers"]:
            body = answer.get("body")
            detail = body.get("detail") if isinstance(body, dict) else None
            print(row["id"], answer.get("status", answer.get("error")), detail)


def main() -> None:
    # The day comes from `recordings/DAY` through the gate, and is pinned before the
    # tree's app, or anything else reading the date, is imported.
    from v1_wire_gate_legs import clock

    day = os.environ.get("V1_WIRE_GATE_DAY")
    if not day:
        raise SystemExit("V1_WIRE_GATE_DAY is unset; the gate passes recordings/DAY")
    clock.pin(day)
    os.environ["RESOLVEKIT_CACHE_DIR"] = tempfile.mkdtemp(prefix="v1-wire-gate-resolvekit-")
    mode, release_dir = sys.argv[1], Path(sys.argv[2])
    if mode != "record":
        deny_network()
    try:
        if mode == "seed":
            seed(release_dir)
        elif mode == "dump":
            dump(release_dir, Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
        elif mode == "record":
            record(release_dir, Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
        else:
            raise SystemExit(f"unknown mode {mode!r}")
    except Exception:
        traceback.print_exc()
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
