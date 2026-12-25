"""Dump one source tree's v1 wire for `scripts/v1_wire_gate.py`.

The gate runs this file with the tree's own interpreter, from the tree's root, under
`env -i` and the gate's environment file:

    python -B v1_wire_gate_probe.py seed <release-dir>
    python -B v1_wire_gate_probe.py dump <release-dir> <data-dir> <work-dir> <out.json>
    python -B v1_wire_gate_probe.py record <release-dir> <data-dir> <work-dir> <leg>

`seed` builds the session release the tree's test support builds, once, into
`<release-dir>`. The gate seeds with the base tree and both trees read that one release.
`dump` writes the static wire (route tables with hidden routes, middleware, code
registries) of the deployed app and of the worker app, then answers
`corpus/probes.json` without a lifespan, then each other `corpus/<leg>.json` through
its module in `v1_wire_gate_legs`, in an app of its own with its lifespan entered. It
builds the two apps' OpenAPI documents last: a build changes the JSON schemas pydantic
gives for some models, and a server freezes the schemas it serves before any request
can ask for an OpenAPI document. Every
socket connection beyond loopback is refused, and a leg that tried one fails, naming the
host, even when the tree's client absorbs the error. `record` answers one leg with the network open, so the
leg's inputs record the exchanges its app makes.
"""

from __future__ import annotations

import contextlib
import enum
import json
import os
import re
import socket
import sys
import tempfile
import traceback
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, os.getcwd())

V1_SURFACE_FLAGS = ("DATASETS", "GRAPH", "PRESENTATION", "SKILLS")
DROPPED_HEADERS = frozenset({"date", "content-length", "server-timing"})


LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


# Hosts a replay tried to reach without the recorder, in the order refused.
REFUSED: list[str] = []
# The path templates of the routes that answered the current request, innermost last.
ROUTED: list[str] = []


def track_routes() -> None:
    """Record the path template of each route FastAPI selects, so each answer names the
    route that answered it. FastAPI reports the selected route through
    `fastapi.routing._route_selected`; without that hook the probe stops, because coverage
    reads the answering route of every answer."""
    from fastapi import routing

    selected = getattr(routing, "_route_selected", None)
    if selected is None:
        raise SystemExit("fastapi.routing has no _route_selected; answers cannot name a route")

    def recorded(*, scope: Any, path: str | None, mount: bool = False) -> None:
        # `path` is the route's path format, `{id}` for `{id:dfo_spec_id}`; the selected
        # route's own path restores each parameter's convertor, which tells apart routes
        # one format shares.
        route = scope.get("route")
        own_format, own_path = getattr(route, "path_format", None), getattr(route, "path", None)
        if path is not None and own_format and own_path and path.endswith(own_format):
            ROUTED.append(path.removesuffix(own_format) + own_path)
        elif path is not None:
            ROUTED.append(path)
        selected(scope=scope, path=path, mount=mount)

    routing._route_selected = recorded


def routed(method: str) -> str | None:
    """The answering route of the request just sent, as `METHOD /template`."""
    return f"{method.upper()} {ROUTED[-1]}" if ROUTED else None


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


def kept_headers(headers: Any, *, dropped: frozenset[str] = DROPPED_HEADERS) -> dict[str, str]:
    return {name: value for name, value in sorted(headers.items()) if name not in dropped}


def answer(client: Any, request: dict[str, Any]) -> dict[str, Any]:
    ROUTED.clear()
    try:
        # A redirect is an answer of its own: a v1 route that begins to redirect differs.
        response = client.request(
            request["method"],
            request["path"],
            headers=request.get("headers") or {},
            json=request.get("body"),
            follow_redirects=False,
        )
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    try:
        body: Any = response.json()
    except ValueError:
        body = response.text
    return {
        "status": response.status_code,
        "route": routed(request["method"]),
        "headers": kept_headers(response.headers),
        "body": body,
    }


def fetched(client: Any, path: str) -> dict[str, Any]:
    """The bytes `path` answers with, as digests: the whole body's sha256, and for a zip
    each member's, so a change inside an artefact names the member. A redirect, as a file
    read answers with a signed storage URL, is recorded as its target without the query,
    whose signature differs per request, and the bytes come from that target on loopback.

    `status` and `content-type` are those of the bytes, so the storage's after a redirect.
    `answered` and `headers` are the route's own status and headers. `signed` holds the
    `response-*` fields of a signed URL, which set the headers the storage answers with."""
    import hashlib
    import io
    import urllib.parse
    import urllib.request
    import zipfile

    ROUTED.clear()
    try:
        response = client.get(path, follow_redirects=False)
        route = routed("GET")
        redirect, signed = None, {}
        if response.is_redirect:
            location = response.headers["location"]
            target = urllib.parse.urlsplit(location)
            redirect = target._replace(query="").geturl()
            signed = {
                name: value
                for name, value in urllib.parse.parse_qsl(target.query)
                if name.startswith("response-")
            }
            # urllib, which the replay transport leaves alone: the storage emulator
            # is live on loopback, and no recording holds its answers.
            if target.hostname not in ("127.0.0.1", "localhost"):
                raise ValueError(f"a redirect off loopback: {redirect}")
            with urllib.request.urlopen(location, timeout=30) as stored:
                status, headers, body = stored.status, stored.headers, stored.read()
        else:
            status, headers, body = response.status_code, response.headers, response.content
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    result: dict[str, Any] = {
        "status": status,
        "route": route,
        "answered": response.status_code,
        "headers": kept_headers(response.headers, dropped=DROPPED_HEADERS | {"location"}),
        "content-type": headers.get("content-type"),
        "sha256": hashlib.sha256(body).hexdigest(),
    }
    if redirect is not None:
        result |= {"redirect": redirect, "signed": signed}
    if zipfile.is_zipfile(io.BytesIO(body)):
        with zipfile.ZipFile(io.BytesIO(body)) as bundle:
            result["members"] = {
                name: hashlib.sha256(bundle.read(name)).hexdigest()
                for name in sorted(bundle.namelist())
            }
    return result


POINTER_FIELD = re.compile(r"\{(/[^{}]*)\}")
# A placeholder whose pointer lacks its first slash, as in `{body/id}`.
MISTYPED_FIELD = re.compile(r"\{[^{}/\s\"':]+/[^{}\s]*\}")


def pointed(document: Any, pointer: str) -> Any:
    for segment in pointer.lstrip("/").split("/"):
        segment = segment.replace("~1", "/").replace("~0", "~")
        document = document[int(segment)] if isinstance(document, list) else document[segment]
    return document


def filled(read: dict[str, Any], first: dict[str, Any]) -> dict[str, Any]:
    """`read` with each `{<json pointer>}` in its path, header values, seed fields and body
    strings taken from the first answer.

    Raises:
        ValueError: A pointer lands on something other than a string or a number, or a
            placeholder lacks the first slash of its pointer."""

    def value_at(match: re.Match[str]) -> str:
        value = pointed(first, match.group(1))
        if isinstance(value, bool) or not isinstance(value, str | int | float):
            raise ValueError(f"{match.group(1)} holds {type(value).__name__}, not text")
        return str(value)

    def fill(text: str) -> str:
        if mistyped := MISTYPED_FIELD.search(text):
            raise ValueError(f"{mistyped.group()} is no JSON pointer")
        return POINTER_FIELD.sub(value_at, text)

    def fill_body(value: Any) -> Any:
        if isinstance(value, str):
            return fill(value)
        if isinstance(value, list):
            return [fill_body(item) for item in value]
        if isinstance(value, dict):
            return {name: fill_body(item) for name, item in value.items()}
        return value

    headers = {name: fill(value) for name, value in (read.get("headers") or {}).items()}
    fields = {name: fill(value) for name, value in (read.get("fields") or {}).items()}
    taken = {**read, "path": fill(read["path"]), "headers": headers, "fields": fields}
    if "body" in read:
        taken["body"] = fill_body(read["body"])
    return taken


def answer_all(
    client: Any,
    requests: list[dict[str, Any]],
    seed: Callable[[str, dict[str, str]], None] | None = None,
) -> list[dict[str, Any]]:
    """Answer each request once, or twice when it is marked `repeat` (a miss, then a
    hit), then each step named in `then`. A step is a read, whose path, headers and body
    may name values of the first answer by JSON pointer, as in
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
    transport.READS.clear()
    # Live reads are slower, so a recording waits longer for the app's startup reads.
    quiet, limit = (5.0, 300.0) if recording else (1.0, 120.0)
    with (
        leg_inputs(module, data, work, recording=recording),
        TestClient(deployed_app(), raise_server_exceptions=False, follow_redirects=False) as live,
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
    LEG_READS[leg] = dict(sorted(transport.READS.items()))
    return answers


# Each replayed leg's upstream read counts (`transport.read_items`), startup reads
# included.
LEG_READS: dict[str, dict[str, int]] = {}


SECRET_NAME = re.compile(r"key|token|secret|password|credential|principal|hmac|dsn", re.I)
CREDENTIALS_IN_URL = re.compile(r"://[^/@\s]+@")


def settings_values(model: Any) -> Any:
    """A settings model's values as JSON, with each secret replaced by its kind: a field
    typed `SecretStr` or `SecretBytes`, a value whose name says it is a key, token,
    secret, password, credential, principal, HMAC key or DSN, and a URL carrying
    credentials. A field whose type is a closed set, a `Literal` or an `Enum`, shows its
    value whatever its name, since no secret is one of a few fixed words. Nested models,
    dicts and lists are walked."""
    from pydantic import BaseModel, SecretBytes, SecretStr
    from pydantic_core import to_jsonable_python

    def closed(annotation: Any) -> bool:
        if typing.get_origin(annotation) is typing.Literal:
            return True
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            return True
        arguments = typing.get_args(annotation)
        return bool(arguments) and all(
            closed(argument) or argument is type(None) for argument in arguments
        )

    def walk(name: str, value: Any) -> Any:
        if isinstance(value, SecretStr | SecretBytes):
            return f"<{type(value).__name__}>"
        if isinstance(value, BaseModel):
            fields = type(value).model_fields
            return {
                field: to_jsonable_python(getattr(value, field), fallback=str)
                if closed(info.annotation)
                else walk(field, getattr(value, field))
                for field, info in fields.items()
            }
        if isinstance(value, dict):
            return {str(key): walk(str(key), item) for key, item in value.items()}
        if isinstance(value, list | tuple | set | frozenset):
            items = [walk(name, item) for item in value]
            return sorted(items, key=json.dumps) if isinstance(value, set | frozenset) else items
        if (
            isinstance(value, str)
            and value
            and (SECRET_NAME.search(name) or CREDENTIALS_IN_URL.search(value))
        ):
            return "<str>"
        jsonable = to_jsonable_python(value, fallback=str)
        if isinstance(jsonable, str) and CREDENTIALS_IN_URL.search(jsonable):
            return f"<{type(value).__name__}>"
        if jsonable and SECRET_NAME.search(name) and not isinstance(jsonable, bool | int | float):
            return f"<{type(value).__name__}>"
        return jsonable

    return walk("", model)


def settings_models() -> dict[str, Any]:
    """Every pydantic settings model the built apps imported, read at the gate
    environment: its values with secrets replaced by their kind (`settings_values`), or
    the refused fields when the model refuses that environment."""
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
            models[name] = settings_values(cls())
        except ValidationError as exc:
            models[name] = {"refused": sorted(".".join(map(str, e["loc"])) for e in exc.errors())}
        except Exception as exc:  # a model that cannot read this environment at all
            models[name] = {"refused": type(exc).__name__}
    return models


V2_BEHAVIOUR = frozenset(
    {
        "DFO_ADMISSION",
        "DATASETS_PRINCIPAL_SOURCE",
        "DFO_SEARCH_CACHE_LAYERS",
        "DFO_EDGE_PURGE_DATASET_FILES",
        "DFO_EMIT_V2_PATHS",
    }
)


IDENTITY_2 = "DFO_V2_IDENTITY"


def refuse_v2_settings(when: str, *, given: frozenset[str] = frozenset()) -> None:
    """Stop the dump when a setting that selects v2 behaviour, besides those `given`, is in
    this process's environment, as one a tree's `.env` loader adds when the app is imported."""
    selects = {n for n in os.environ if n.startswith("DFO_V2") or n in V2_BEHAVIOUR}
    leaked = sorted(selects - given)
    if leaked:
        raise SystemExit(f"v2 settings reached the probe {when}: {', '.join(leaked)}")


def refused_by(part: str) -> str:
    return f"ConnectionRefusedError: {part} reached {', '.join(sorted(set(REFUSED)))}"


def dump(release_dir: Path, data: Path, work: Path, out: Path, *, identity_2: bool = False) -> None:
    """Write the tree's v1 wire to `out`, from a process that may store identity version 2
    when `identity_2`."""
    from fastapi.testclient import TestClient

    refuse_v2_settings("before the app was built")
    given = frozenset({IDENTITY_2} if identity_2 else ())
    for name in given:
        os.environ[name] = "true"
    result: dict[str, Any] = {"python": sys.version.split()[0]}
    with bound_inputs(release_dir):
        for flag in V1_SURFACE_FLAGS:
            os.environ[f"DFO_{flag}_SURFACE"] = "1"
        REFUSED.clear()
        apps = {"deployed": deployed_app()}
        refuse_v2_settings("while the app was built", given=given)
        apps["worker"] = worker_app()
        result["static"] = {
            **{name: app_wire(app) for name, app in apps.items()},
            "codes": code_registries(),
            "settings": settings_models(),
        }
        client = TestClient(apps["deployed"], raise_server_exceptions=False, follow_redirects=False)
        result["probe"] = answer_all(client, corpus_rows(data, "probes"))
        result["replay"], result["leg_errors"] = {}, {}
        if REFUSED:
            result["leg_errors"]["static-and-probes"] = refused_by("static wire and probes")
        for leg in leg_names(data):
            try:
                result["replay"][leg] = replay_leg(data, work, leg, recording=False)
                result.setdefault("reads", {})[leg] = LEG_READS[leg]
            except Exception:  # a failed leg fails the gate; the others still report
                result["leg_errors"][leg] = traceback.format_exc()[-3000:]
        REFUSED.clear()
        for name, app in apps.items():
            result["static"][name]["openapi"] = app.openapi()
        if REFUSED:
            result["leg_errors"]["openapi"] = refused_by("OpenAPI documents")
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
    track_routes()
    try:
        if mode == "seed":
            seed(release_dir)
        elif mode == "dump":
            identity_2 = os.environ.get("V1_WIRE_GATE_IDENTITY_2") == "true"
            paths = (Path(arg) for arg in sys.argv[3:6])
            dump(release_dir, *paths, identity_2=identity_2)
        elif mode == "record":
            record(release_dir, Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5])
        else:
            raise SystemExit(f"unknown mode {mode!r}")
    except Exception:
        traceback.print_exc()
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
