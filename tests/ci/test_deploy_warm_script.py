"""Test `deploy_warm.sh` against a local server standing in for the service and the IAM
Credentials API, with a stub `gcloud`."""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
import stat
import subprocess
import threading
import time
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "deploy_warm.sh"
_DOCKERFILE = Path(__file__).resolve().parents[2] / "Dockerfile"

_DEPLOYER = "dfo-apis-deployer@dev-fin-observatory.iam.gserviceaccount.com"
_MINT_PATH = f"/v1/projects/-/serviceAccounts/{_DEPLOYER}:generateIdToken"
_WARM_PATHS = (
    "/api/skills",
    "/api/graph/schema",
    "/api/graph/schema/terms/un_system",
    "/api/search/stated-scope",
)
_UN_TERMS = "/api/graph/schema/terms/un_system"
_STATED_SCOPE = "/api/search/stated-scope"
_REVISION = "dfo-dev-apis-00002-bbb"


# The staged revision's environment: the v2 service mount off (other settings only) or on.
def _revision(*containers: list[dict]) -> dict:
    """A revision as `gcloud run revisions describe --format=json` prints it, one container
    per env list; with more than one, the first declares the port."""
    listed = [{"env": env} for env in containers]
    if len(listed) > 1:
        listed[0]["ports"] = [{"containerPort": 8080}]
    return {"spec": {"containers": listed}}


_MOUNT_OFF = _revision([{"name": "DFO_V2_MOUNT_DATASETS", "value": "true"}])
_MOUNT_ON = _revision([{"name": "DFO_V2_MOUNT_SERVICE", "value": "true"}])

# A 503 the script retries: `Retry-After: 0` keeps the retry immediate.
_BUILDING = (503, {"Retry-After": "0"})


def _id_token(audience: str) -> str:
    """An unsigned JWT whose payload carries `audience` as its `aud` claim."""
    payload = base64.urlsafe_b64encode(json.dumps({"aud": audience}).encode()).rstrip(b"=")
    return f"eyJhbGciOiJSUzI1NiJ9.{payload.decode()}.sig"


class _Server:
    """Answers each path from its scripted statuses in order, repeating the last, and records
    every request. A 200 from the mint path carries an ID token for the requested audience,
    or for `audience` when set. A status of 0 answers nothing for 3 s, past the script's
    per-attempt timeout under a 2 s deadline."""

    def __init__(self, replies: dict[str, list[tuple[int, dict[str, str]]]]) -> None:
        self.replies = replies
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        self.bodies: dict[str, bytes] = {}
        self.audience: str | None = None
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                server.requests.append((self.path, dict(self.headers), body))
                queue = server.replies.get(self.path, [(404, {})])
                status, headers = queue.pop(0) if len(queue) > 1 else queue[0]
                if status == 0:
                    time.sleep(3)
                    return
                if self.path == _MINT_PATH and status == 200:
                    audience = server.audience or json.loads(body)["audience"]
                    payload = json.dumps({"token": _id_token(audience)}).encode()
                else:
                    payload = server.bodies.get(self.path, b"{}")
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = _answer
            do_POST = _answer

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def paths(self) -> list[str]:
        return [path for path, _, _ in self.requests]


@pytest.fixture
def serve() -> Iterator:
    servers: list[_Server] = []

    def start(replies: dict[str, list[tuple[int, dict[str, str]]]]) -> _Server:
        server = _Server(replies)
        threading.Thread(target=server.httpd.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.httpd.shutdown()
        server.httpd.server_close()


def _fake_gcloud(
    bin_dir: Path,
    *,
    url: str,
    tagged_url: str,
    tag_revision: str | None,
    describe_exit: int = 0,
    revision: dict | None = None,
) -> None:
    """A PATH shim for `gcloud auth print-access-token`, `gcloud run services describe`, which
    prints the service as JSON: its URL, the serving revision, and a traffic entry tagged
    `candidate` on `tag_revision` at `tagged_url`, or none when `tag_revision` is None; and
    `gcloud run revisions describe`, which prints a revision whose container has
    `revision`, or fails when it is None."""
    traffic: list[dict] = [{"percent": 100, "revisionName": "dfo-dev-apis-00001-aaa"}]
    if tag_revision is not None:
        traffic.append({"revisionName": tag_revision, "tag": "candidate", "url": tagged_url})
    described = json.dumps({"status": {"url": url, "traffic": traffic}})
    revision_exit = 1 if revision is None else 0
    revision_text = json.dumps(revision or {})
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "gcloud"
    script.write_text(
        f"""#!/usr/bin/env bash
if [ "$1" = auth ]; then
  echo access-token
  exit 0
fi
if [ "$2" = revisions ]; then
  [ "{revision_exit}" = 0 ] || {{ echo "revision unreadable" >&2; exit 1; }}
  echo '{revision_text}'
  exit 0
fi
if [ "{describe_exit}" != 0 ]; then
  echo "describe failed" >&2
  exit {describe_exit}
fi
for arg in "$@"; do
  if [ "$arg" = --format=json ]; then
    echo '{described}'
    exit 0
  fi
done
echo "{url}"
"""
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)


def _target(root: Path, *, v1: bool, reads_mounts: bool = True) -> Path:
    """A checkout with the v2 readiness module, with `v1` the `/api` packages, and with
    `reads_mounts` the settings that turn each `/v2` route group on."""
    package = root / "src/dfo_apis"
    package.mkdir(parents=True, exist_ok=True)
    (package / "readiness.py").touch()
    (package / "app.py").write_text("v2_mount_service: bool = False\n" if reads_mounts else "")
    if v1:
        (package / "skills").mkdir(exist_ok=True)
    return root


def _run_warm(
    server: _Server,
    tmp_path: Path,
    *,
    deadline: int = 30,
    describe_exit: int = 0,
    tagged_url: str | None = None,
    tag_revision: str | None = _REVISION,
    extra_env: dict[str, str] | None = None,
    revision: dict | None = _MOUNT_OFF,
    cwd: Path | None = None,
) -> tuple[subprocess.CompletedProcess, str]:
    """Runs the script against `server` as the service and the IAM Credentials API. The
    candidate answers at `tagged_url`, which defaults to `server` too. `cwd` is the checkout
    of the staged image, by default one that has the `/api` routes and v2 readiness."""
    if cwd is None:
        cwd = _target(tmp_path / "target", v1=True)
    bin_dir = tmp_path / "bin"
    _fake_gcloud(
        bin_dir,
        url=server.url,
        tagged_url=tagged_url or server.url,
        tag_revision=tag_revision,
        describe_exit=describe_exit,
        revision=revision,
    )
    output_file = tmp_path / "github_output"
    output_file.write_text("")
    result = subprocess.run(
        ["bash", str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=cwd,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "SERVICE": "dfo-dev-apis",
            "REGION": "northamerica-northeast1",
            "PROJECT_ID": "dev-fin-observatory",
            "DEPLOYER": _DEPLOYER,
            "REVISION": _REVISION,
            "PROBE_TAG": "candidate",
            "ROUTE_DEADLINE_SECONDS": str(deadline),
            "IAM_CREDENTIALS_BASE": server.url,
            "GITHUB_OUTPUT": str(output_file),
            **(extra_env or {}),
        },
    )
    return result, output_file.read_text()


def _ok() -> dict[str, list[tuple[int, dict[str, str]]]]:
    return {_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _WARM_PATHS}


def test_every_path_answering_200_warms_with_the_deployers_id_token(serve, tmp_path: Path):
    server = serve(_ok())

    result, output = _run_warm(server, tmp_path)

    assert result.returncode == 0, result.stderr
    assert output == "status=warm\n"
    assert server.paths() == [_MINT_PATH, *_WARM_PATHS]
    _, mint_headers, mint_body = server.requests[0]
    assert mint_headers["Authorization"] == "Bearer access-token"
    assert json.loads(mint_body) == {"audience": server.url, "includeEmail": True}
    for _, headers, _ in server.requests[1:]:
        assert headers["X-Serverless-Authorization"] == f"Bearer {_id_token(server.url)}"


@pytest.mark.parametrize(
    ("reply", "deadline", "status"),
    [
        pytest.param((200, {}), 30, "warm", id="served"),
        pytest.param((404, {}), 30, "error", id="not-found"),
        pytest.param(_BUILDING, 1, "error", id="slow"),
        pytest.param((403, {}), 30, "error", id="v2-forbidden"),
    ],
)
def test_a_revision_that_mounts_the_service_must_answer_v2_with_200(
    serve, tmp_path: Path, reply, deadline: int, status: str
):
    """Slow or forbidden is an error for `/v2` even on dev, where other routes only warn."""
    server = serve(_ok() | {"/v2": [reply]})

    result, output = _run_warm(server, tmp_path, deadline=deadline, revision=_MOUNT_ON)

    assert result.returncode == 0, result.stderr
    assert output == f"status={status}\n"
    assert server.paths()[:2] == [_MINT_PATH, "/v2"]
    assert "/api/skills" not in server.paths()


@pytest.mark.parametrize("fault", ["mint-forbidden", "no-service-url"])
def test_a_probe_that_cannot_read_a_mounted_v2_is_an_error_on_dev(
    serve, tmp_path: Path, fault: str
):
    """Without the mount these end as a warning on dev (`test_outcomes`)."""
    server = serve(_ok() | ({_MINT_PATH: [(403, {})]} if fault == "mint-forbidden" else {}))

    result, output = _run_warm(
        server, tmp_path, revision=_MOUNT_ON, describe_exit=1 if fault == "no-service-url" else 0
    )

    assert result.returncode == 0, result.stderr
    assert output == "status=error\n"
    assert "/v2" not in server.paths()


@pytest.mark.parametrize(
    "revision",
    [
        pytest.param(
            _revision(
                [{"name": "DFO_V2_MOUNT_SERVICE", "valueFrom": {"secretKeyRef": {"key": "1"}}}]
            ),
            id="from-a-secret",
        ),
        pytest.param({"spec": {"containers": [{"env": []}, {"env": []}]}}, id="no-port"),
        pytest.param(
            _revision(
                [
                    {"name": "DFO_V2_MOUNT_SERVICE", "value": "true"},
                    {"name": "dfo_v2_mount_service", "value": "false"},
                ]
            ),
            id="disagreeing-entries",
        ),
    ],
)
def test_a_mount_the_script_cannot_settle_is_an_error(serve, tmp_path: Path, revision: dict):
    server = serve(_ok())

    result, output = _run_warm(server, tmp_path, revision=revision)

    assert result.returncode == 0, result.stderr
    assert output == "status=error\n"
    assert server.paths() == []


def test_the_serving_container_decides_beside_a_sidecar(serve, tmp_path: Path):
    """The sidecar, listed first, has the mount off; the container with the port has it on."""
    revision = _revision(
        [{"name": "DFO_V2_MOUNT_SERVICE", "value": "true"}],
        [{"name": "DFO_V2_MOUNT_SERVICE", "value": "false"}],
    )
    revision["spec"]["containers"].reverse()
    server = serve(_ok() | {"/v2": [(200, {})]})

    result, output = _run_warm(server, tmp_path, revision=revision)

    assert output == "status=warm\n", result.stdout
    assert "/v2" in server.paths()


# Each row is read by the app's settings and by the deploy's reader; both must agree.
_SURFACE_VALUES = [
    ("DFO_DATASETS_SURFACE", "true"),
    ("DFO_DATASETS_SURFACE", "1"),
    ("DFO_DATASETS_SURFACE", "TRUE"),
    ("DFO_DATASETS_SURFACE", " true"),
    ("DFO_DATASETS_SURFACE", "true\n"),
    ("DFO_DATASETS_SURFACE", "\t1 "),
    ("DFO_DATASETS_SURFACE", "false"),
    ("DFO_DATASETS_SURFACE", "0"),
    ("DFO_DATASETS_SURFACE", "yes"),
    ("DFO_DATASETS_SURFACE", "on"),
    ("DFO_DATASETS_SURFACE", ""),
    ("DFO_DATASETS_SURFACE", "t rue"),
    ("dfo_datasets_surface", "true"),
    ("Dfo_Datasets_Surface", "1"),
    ("DFO_DATASETS_SURFACES", "true"),
]


@pytest.mark.parametrize(("name", "value"), _SURFACE_VALUES)
def test_the_deploy_reads_a_surface_as_the_app_does(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
):
    from dfo_apis.app import _SurfaceFlags

    for key in list(os.environ):
        if key.lower() == "dfo_datasets_surface":
            monkeypatch.delenv(key)
    monkeypatch.setenv(name, value)
    app_reads = _SurfaceFlags().datasets_surface

    revision = _revision([{"name": name, "value": value}])
    assert _revision_flag().flag_is_on(revision, "DFO_DATASETS_SURFACE") is app_reads


def _revision_flag() -> types.ModuleType:
    """The deploy's reader, loaded without writing bytecode beside the deploy scripts."""
    path = _SCRIPT.parent / "revision_flag.py"
    module = types.ModuleType("revision_flag")
    exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    return module


def test_a_revision_without_the_service_mount_never_reads_v2(serve, tmp_path: Path):
    server = serve(_ok() | {"/v2": [(500, {})]})

    result, output = _run_warm(server, tmp_path, revision=_MOUNT_OFF)

    assert result.returncode == 0, result.stderr
    assert output == "status=warm\n"
    assert "/v2" not in server.paths()


def test_an_unreadable_revision_environment_is_an_error(serve, tmp_path: Path):
    server = serve(_ok())

    result, output = _run_warm(server, tmp_path, revision=None)

    assert result.returncode == 0, result.stderr
    assert output == "status=error\n"
    assert server.paths() == []


@pytest.mark.parametrize(
    ("replies", "deadline", "status", "annotation"),
    [
        # Slowness past the bound warns: the build runs on for the next request.
        ({"/api/skills": [_BUILDING]}, 1, "slow", "::warning::"),
        ({"/api/skills": [(504, {"Retry-After": "0"})]}, 1, "slow", "::warning::"),
        ({"/api/skills": [(502, {"Retry-After": "0"})]}, 1, "slow", "::warning::"),
        # The grants are not applied yet.
        ({_MINT_PATH: [(403, {})]}, 30, "forbidden", "::warning::"),
        ({"/api/skills": [(403, {})]}, 30, "forbidden", "::warning::"),
        # The service answers an error.
        ({"/api/graph/schema": [(500, {})]}, 30, "error", "::error::"),
        ({"/api/skills": [(404, {})]}, 30, "error", "::error::"),
        # A later refusal ends probing but keeps an earlier error.
        ({"/api/skills": [(500, {})], "/api/graph/schema": [(403, {})]}, 30, "error", "::error::"),
    ],
)
def test_outcomes(serve, tmp_path: Path, replies, deadline, status, annotation):
    server = serve(_ok() | replies)

    result, output = _run_warm(server, tmp_path, deadline=deadline)

    assert result.returncode == 0, result.stderr
    assert output == f"status={status}\n"
    assert annotation in result.stdout


def test_retries_until_the_build_lands(serve, tmp_path: Path):
    server = serve(_ok() | {"/api/graph/schema": [_BUILDING, _BUILDING, (200, {})]})

    result, output = _run_warm(server, tmp_path)

    assert result.returncode == 0, result.stderr
    assert output == "status=warm\n"
    assert server.paths().count("/api/graph/schema") == 3


def test_a_refused_token_calls_no_path(serve, tmp_path: Path):
    server = serve(_ok() | {_MINT_PATH: [(403, {})]})

    _run_warm(server, tmp_path)

    assert server.paths() == [_MINT_PATH]


def test_an_error_on_one_path_still_warms_the_others(serve, tmp_path: Path):
    server = serve(_ok() | {"/api/skills": [(500, {})]})

    _run_warm(server, tmp_path)

    assert server.paths() == [_MINT_PATH, *_WARM_PATHS]


def test_an_unreadable_service_url_warns(serve, tmp_path: Path):
    server = serve(_ok())

    result, output = _run_warm(server, tmp_path, describe_exit=1)

    assert result.returncode == 0, result.stderr
    assert output == "status=unavailable\n"
    assert "::warning::" in result.stdout
    assert server.paths() == []


def test_a_tagged_candidate_is_probed_at_its_own_url_with_a_token_for_the_service_url(
    serve, tmp_path: Path
):
    service = serve({_MINT_PATH: [(200, {})]})
    candidate = serve({path: [(200, {})] for path in _WARM_PATHS})

    result, output = _run_warm(service, tmp_path, tagged_url=candidate.url)

    assert result.returncode == 0, result.stderr
    assert output == "status=warm\n"
    assert service.paths() == [_MINT_PATH]
    assert json.loads(service.requests[0][2]) == {"audience": service.url, "includeEmail": True}
    assert candidate.paths() == list(_WARM_PATHS)
    _, headers, body = candidate.requests[-1]
    assert headers["X-Serverless-Authorization"] == f"Bearer {_id_token(service.url)}"
    assert json.loads(body)["texts"]


@pytest.mark.parametrize("required", ["false", "true"])
@pytest.mark.parametrize(
    "tag_revision", [None, "dfo-dev-apis-00003-ccc"], ids=["no-tag", "tag-on-another-revision"]
)
def test_a_revision_without_its_tagged_url_is_an_error_and_nothing_is_probed(
    serve, tmp_path: Path, tag_revision, required
):
    """The service URL reaches the serving revision, so probing it proves nothing about the
    candidate."""
    server = serve(_ok())

    result, output = _run_warm(
        server, tmp_path, tag_revision=tag_revision, extra_env={"REQUIRE_PROBE": required}
    )

    assert output == "status=error\n"
    assert "::error::" in result.stdout
    assert server.paths() == []


def test_each_route_has_its_own_deadline(serve, tmp_path: Path):
    """A route slow to its deadline leaves the next route its full budget."""
    server = serve(
        _ok()
        | {"/api/skills": [(503, {"Retry-After": "1"})]}
        | {_STATED_SCOPE: [(503, {"Retry-After": "1"}), (200, {})]}
    )

    _, output = _run_warm(server, tmp_path, deadline=2)

    assert output == "status=slow\n"
    assert server.paths().count(_STATED_SCOPE) == 2


def test_a_token_for_another_audience_is_an_error(serve, tmp_path: Path):
    server = serve(_ok())
    server.audience = "https://elsewhere.example"

    _, output = _run_warm(server, tmp_path)

    assert output == "status=error\n"
    assert server.paths() == [_MINT_PATH]


def test_a_route_that_never_answers_ends_the_probe_as_an_error(serve, tmp_path: Path):
    """A revision that answers no request within its deadline has hung, so dev does not move traffic to it after
    waiting out every route."""
    server = serve(_ok() | {"/api/skills": [(0, {})]})

    _, output = _run_warm(server, tmp_path, deadline=2)

    assert output == "status=error\n"
    assert "/api/graph/schema" not in server.paths()


def test_the_token_mint_retries_a_transient_failure(serve, tmp_path: Path):
    server = serve(_ok() | {_MINT_PATH: [(503, {"Retry-After": "0"}), (200, {})]})

    _, output = _run_warm(server, tmp_path, extra_env={"REQUIRE_PROBE": "true"})

    assert output == "status=warm\n"
    assert server.paths() == [_MINT_PATH, _MINT_PATH, *_WARM_PATHS]


@pytest.mark.parametrize(
    ("replies", "required", "status"),
    [
        ({_MINT_PATH: [(403, {})]}, "true", "error"),
        ({_MINT_PATH: [(403, {})]}, "false", "forbidden"),
        ({_MINT_PATH: [(500, {"Retry-After": "0"})]}, "true", "error"),
        ({"/api/skills": [(401, {})]}, "true", "error"),
        ({"/api/skills": [(401, {})]}, "false", "forbidden"),
        # A route that never answers 200 within its deadline.
        ({_STATED_SCOPE: [_BUILDING]}, "true", "error"),
        ({_STATED_SCOPE: [_BUILDING]}, "false", "slow"),
        ({"/api/skills": [(502, {"Retry-After": "0"})]}, "true", "error"),
    ],
)
def test_require_probe_turns_an_unprobed_revision_into_an_error(
    serve, tmp_path: Path, replies, required, status
):
    """Production requires every route to answer 200."""
    server = serve(_ok() | replies)

    result, output = _run_warm(server, tmp_path, deadline=1, extra_env={"REQUIRE_PROBE": required})

    assert result.returncode == 0, result.stderr
    assert output == f"status={status}\n"


def test_an_unreadable_service_url_is_an_error_when_the_probe_is_required(serve, tmp_path: Path):
    server = serve(_ok())

    _, output = _run_warm(server, tmp_path, describe_exit=1, extra_env={"REQUIRE_PROBE": "true"})

    assert output == "status=error\n"


@pytest.mark.parametrize(
    ("path", "body", "status"),
    [
        (_UN_TERMS, {"cause": {"code": "origin_not_served"}}, "warm"),
        (_UN_TERMS, {"cause": {"code": "node_not_held"}}, "error"),
        (_UN_TERMS, {}, "error"),
        # Only the UN terms route answers `origin_not_served`.
        (_STATED_SCOPE, {"cause": {"code": "origin_not_served"}}, "error"),
    ],
)
def test_a_404_origin_not_served_skips_the_un_terms_route_and_any_other_404_fails(
    serve, tmp_path: Path, path, body, status
):
    server = serve(_ok() | {path: [(404, {})]})
    server.bodies[path] = json.dumps(body).encode()

    _, output = _run_warm(server, tmp_path)

    assert output == f"status={status}\n"
    assert server.paths() == [_MINT_PATH, *_WARM_PATHS], "the probe goes on after the skip"


def _dockerfile_env_names(text: str) -> set[str]:
    """The names every `ENV` instruction in a Dockerfile sets, in `KEY=value` or `KEY value`
    form, across continued lines."""
    joined = re.sub(r"\\\n", " ", text)
    names: set[str] = set()
    for line in joined.splitlines():
        words = line.split()
        if not words or words[0].upper() != "ENV":
            continue
        if "=" not in words[1]:
            names.add(words[1])
            continue
        names |= {word.split("=", 1)[0] for word in shlex.split(" ".join(words[1:]))}
    return names


def test_the_image_sets_no_mount_flag_the_deploy_could_not_read():
    """The warm probe reads the mount from the revision's environment alone, so the image
    sets no surface or v2 flag of its own."""
    from dfo_apis.app import _SurfaceFlags

    names = {name.upper() for name in _dockerfile_env_names(_DOCKERFILE.read_text())}
    flags = {f"DFO_{field.upper()}" for field in _SurfaceFlags.model_fields}

    assert "DFO_BUILD_COMMIT" in names
    assert "DFO_DATASETS_SURFACE" in flags
    assert not {name for name in names if name.startswith("DFO_V2_")} | (names & flags)


_FULL_V2 = _revision(
    [
        {"name": "DFO_V2_MOUNT_SERVICE", "value": "true"},
        {"name": "DFO_V2_MOUNT_SEARCH", "value": "true"},
        {"name": "DFO_V2_MOUNT_GRAPH", "value": "true"},
    ]
)
_V2_READINESS = ("/v2", "/readyz/v2/schema", "/readyz/v2/un-terms", "/readyz/v2/stated-scope")


def test_fully_enabled_v2_warms_only_v2_readiness(serve, tmp_path: Path):
    server = serve({_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _V2_READINESS})
    result, output = _run_warm(server, tmp_path, revision=_FULL_V2)
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, *_V2_READINESS]
    assert all(not body for _, _, body in server.requests[1:])


@pytest.mark.parametrize("reply", [(404, {}), (401, {}), _BUILDING])
def test_fully_enabled_v2_requires_every_readiness_route(serve, tmp_path: Path, reply):
    server = serve(
        {_MINT_PATH: [(200, {})]}
        | {path: [(200, {})] for path in _V2_READINESS}
        | {"/readyz/v2/schema": [reply]}
    )
    result, output = _run_warm(server, tmp_path, revision=_FULL_V2, deadline=1)
    assert output == "status=error\n", result.stdout
    assert not any(path in server.paths() for path in _WARM_PATHS)


@pytest.mark.parametrize("group", ["SEARCH", "GRAPH"])
def test_unsettled_v2_group_flag_fails_before_any_probe(serve, tmp_path: Path, group: str):
    revision = _revision(
        [
            {"name": "DFO_V2_MOUNT_SERVICE", "value": "true"},
            {"name": f"DFO_V2_MOUNT_{group}", "valueFrom": {"secretKeyRef": {"key": "1"}}},
        ]
    )
    server = serve(_ok())
    result, output = _run_warm(server, tmp_path, revision=revision)
    assert output == "status=error\n", result.stdout
    assert server.paths() == []


def test_old_explicit_rollback_uses_legacy_probes(serve, tmp_path: Path):
    server = serve(_ok() | {"/v2": [(200, {})]})
    result, output = _run_warm(
        server, tmp_path, revision=_FULL_V2, cwd=tmp_path, extra_env={"ROLLBACK": "true"}
    )
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, "/v2", *_WARM_PATHS[1:]]


def test_forward_deploy_without_readiness_module_does_not_fall_back(serve, tmp_path: Path):
    server = serve({_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _V2_READINESS})
    result, output = _run_warm(server, tmp_path, revision=_FULL_V2, cwd=tmp_path)
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, *_V2_READINESS]


def test_new_explicit_rollback_uses_v2_readiness(serve, tmp_path: Path):
    server = serve({_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _V2_READINESS})
    result, output = _run_warm(server, tmp_path, revision=_FULL_V2, extra_env={"ROLLBACK": "true"})
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, *_V2_READINESS]


@pytest.mark.parametrize("enabled", ["SEARCH", "GRAPH"])
def test_a_mixed_v2_revision_keeps_the_legacy_probes(serve, tmp_path: Path, enabled: str):
    revision = _revision(
        [
            {"name": "DFO_V2_MOUNT_SERVICE", "value": "true"},
            {"name": f"DFO_V2_MOUNT_{enabled}", "value": "true"},
        ]
    )
    server = serve(_ok() | {"/v2": [(200, {})]})
    result, output = _run_warm(server, tmp_path, revision=revision)
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, "/v2", *_WARM_PATHS[1:]]


@pytest.mark.parametrize(
    ("mounts", "probed", "status"),
    [
        (("SERVICE", "SEARCH", "GRAPH"), _V2_READINESS, "warm"),
        (("SERVICE", "SEARCH"), ("/v2",), "warm"),
        (("SERVICE",), ("/v2",), "warm"),
        ((), None, "error"),
    ],
)
@pytest.mark.parametrize("rollback", ["false", "true"])
def test_an_image_without_the_v1_routes_is_never_probed_at_one(
    serve, tmp_path: Path, mounts, probed, status, rollback
):
    server = serve({_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _V2_READINESS})
    result, output = _run_warm(
        server,
        tmp_path,
        revision=_revision(
            [{"name": f"DFO_V2_MOUNT_{group}", "value": "true"} for group in mounts]
        ),
        cwd=_target(tmp_path / "v2-only", v1=False),
        extra_env={"ROLLBACK": rollback},
    )
    assert output == f"status={status}\n", result.stdout
    assert server.paths() == ([] if probed is None else [_MINT_PATH, *probed])


@pytest.mark.parametrize(
    ("surfaces", "probed"),
    [
        (("DATASETS", "GRAPH"), _V2_READINESS),
        (("DATASETS",), ("/v2",)),
        (("GRAPH",), ("/v2",)),
        ((), ("/v2",)),
    ],
)
def test_an_image_without_the_mount_settings_is_probed_by_its_surfaces(
    serve, tmp_path: Path, surfaces, probed
):
    """A leftover mount setting, on or off, changes nothing."""
    server = serve({_MINT_PATH: [(200, {})]} | {path: [(200, {})] for path in _V2_READINESS})
    result, output = _run_warm(
        server,
        tmp_path,
        revision=_revision(
            [
                {"name": "DFO_V2_MOUNT_SERVICE", "value": "false"},
                {"name": "DFO_V2_MOUNT_GRAPH", "value": "true"},
                *({"name": f"DFO_{name}_SURFACE", "value": "true"} for name in surfaces),
            ]
        ),
        cwd=_target(tmp_path / "fixed", v1=False, reads_mounts=False),
    )
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, *probed]


def test_an_unsettled_surface_fails_before_any_probe(serve, tmp_path: Path):
    server = serve(_ok())
    result, output = _run_warm(
        server,
        tmp_path,
        revision=_revision(
            [{"name": "DFO_GRAPH_SURFACE", "valueFrom": {"secretKeyRef": {"key": "1"}}}]
        ),
        cwd=_target(tmp_path / "fixed", v1=False, reads_mounts=False),
    )
    assert output == "status=error\n", result.stdout
    assert server.paths() == []


def test_the_checkout_of_this_image_states_no_mount_setting():
    """The probe tells an image that reads the mount settings by this name in its entrypoint."""
    app = Path(__file__).resolve().parents[2] / "src/dfo_apis/app.py"

    assert "v2_mount_service" not in app.read_text()
    assert 'grep -q "v2_mount_service"' in _SCRIPT.read_text()


def test_a_rollback_to_an_image_from_before_v2_reads_its_v1_routes(serve, tmp_path: Path):
    package = tmp_path / "pre-v2/src/dfo_apis"
    package.mkdir(parents=True)
    (package / "app.py").touch()
    server = serve(_ok())
    result, output = _run_warm(
        server,
        tmp_path,
        revision=_MOUNT_OFF,
        cwd=tmp_path / "pre-v2",
        extra_env={"ROLLBACK": "true"},
    )
    assert output == "status=warm\n", result.stdout
    assert server.paths() == [_MINT_PATH, *_WARM_PATHS]
