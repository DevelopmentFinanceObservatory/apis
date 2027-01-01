"""Check the /v2 data path over HTTP against the running local stack, with /v2 mounted.

Run through `scripts/local-stack/stack.sh smoke-v2`, which restarts the server with the /v2
settings on. Every /v2 response is checked against `contract/v2/openapi.yaml`: the status is
declared, `Cache-Control` and `x-dfo-commit` are as declared, and the JSON body fits its schema.
The journeys run over the seeded readings in `$LOCAL_STACK_SEEDED`:

- route 6, `GET /v2/datasets/{id}`, answers a base dataset with no `members`;
- route 8, `POST .../versions` with `Prefer: wait`, answers 201 and then 200 with the same
  `cv_`, and two concurrent first requests on another dataset share one build job;
- routes 10 and 11 serve the version and its files: parquet, frame and csv redirect at once and
  hash to the version's facts, xlsx and bundle answer 503 `file_pending` until the in-process file jobs
  finish and then redirect, and the bundle holds `README.md` and `data/codes.csv`;
- a native table component and an independent search snapshot each keep the exact version;
  its component and share pin holds are present, `retention` is `kept`, and `expires_at` is absent;
- an expired version answers 410 `version_expired`, and a body `rebuild` with its `cv_` stores
  it again under the same id with a later `built_at`;
- `datasets-maintenance admin takedown` withdraws the kept version: routes 10 and 11 answer 410
  `version_withdrawn`, and every object under the version is zero bytes with `dfo-withdrawn`
  metadata.

The takedown is permanent, so one `smoke-v2` run follows each `up`. Exits 1 on the first failed
check.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import re
import secrets
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import yaml
from referencing import Registry, Resource
from stack_support import SmokeFailure, _psql
from upstream import load_fixture

from tests.service_accounts import service_headers

ROOT = Path(__file__).resolve().parents[2]
SPEC = yaml.safe_load((ROOT / "contract/v2/openapi.yaml").read_text())
REGISTRY = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
OPERATIONS = [
    (re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$"), method.upper(), operation)
    for path, item in SPEC["paths"].items()
    for method, operation in item.items()
    if method in ("get", "post", "put", "delete", "patch")
]
WAIT = {"Prefer": "wait=30", "content-type": "application/json"}
FORWARDED = {"X-Forwarded-For": "127.0.0.1"}
FORMATS = ("parquet", "frame", "csv", "xlsx", "bundle", "json")
FILE_WAIT_SECONDS = 90
BUCKETS = ("dfo-local-working", "dfo-local-pinned")
ODA_READING = "oda_germany_to_kenya_ghana_nigeria"
POPULATION_READING = "kenya_population"


def _absolute_refs(node: Any) -> Any:
    """`node` with each local `$ref` made absolute against the registered spec."""
    if isinstance(node, dict):
        return {
            key: "urn:dfo" + value
            if key == "$ref" and isinstance(value, str) and value.startswith("#/")
            else _absolute_refs(value)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [_absolute_refs(item) for item in node]
    return node


def _deref(node: Any) -> Any:
    while isinstance(node, dict) and "$ref" in node:
        target = SPEC
        for key in node["$ref"].removeprefix("#/").split("/"):
            target = target[key]
        node = target
    return node


def contract_errors(
    method: str, path: str, status: int, headers: Mapping[str, str], body: object
) -> list[str]:
    """Where a /v2 response departs from `openapi.yaml`: an undeclared status, a
    `Cache-Control` other than the declared constant, a missing `x-dfo-commit` header, an
    undeclared media type, or a body that fails its schema."""
    found = [
        operation
        for pattern, verb, operation in OPERATIONS
        if verb == method and pattern.match(path)
    ]
    if not found:
        return [f"{method} {path}: no operation"]
    if str(status) not in found[0]["responses"]:
        return [f"{method} {path}: status {status} not declared"]
    response = _deref(found[0]["responses"][str(status)])
    lowered = {key.lower(): value for key, value in headers.items()}
    errors = []
    if cache := response.get("headers", {}).get("Cache-Control"):
        const = _deref(cache).get("schema", {}).get("const")
        if const and lowered.get("cache-control") != const:
            errors.append(f"Cache-Control {lowered.get('cache-control')!r}, declared {const!r}")
    if "x-dfo-commit" in response.get("headers", {}) and "x-dfo-commit" not in lowered:
        errors.append("no x-dfo-commit header")
    if body is None:
        return errors
    media = lowered.get("content-type", "").split(";")[0]
    content = response.get("content", {}).get(media)
    if content is None:
        return [*errors, f"media type {media} not declared for {status}"]
    validator = jsonschema.Draft202012Validator(
        _absolute_refs(content.get("schema", {})), registry=REGISTRY
    )
    for error in list(validator.iter_errors(body))[:5]:
        where = "/" + "/".join(map(str, error.absolute_path))
        errors.append(f"{where} {error.message[:200]}")
    return errors


def call(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    expect: int | tuple[int, ...],
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, str] | None = None,
    body: object = None,
) -> tuple[httpx.Response, Any]:
    """One request. Fails unless it answers a status of `expect` and, on a /v2 path, fits the
    contract. Answers the response and its JSON body, `None` when it has none."""
    response = client.request(method, path, headers=headers, params=params, json=body)
    parsed = response.json() if "json" in response.headers.get("content-type", "") else None
    where = f"{method} {path} {dict(params) if params else ''}".strip()
    wanted = (expect,) if isinstance(expect, int) else expect
    if response.status_code not in wanted:
        raise SmokeFailure(
            f"{where} answered {response.status_code}, not {wanted}: {response.text[:400]}"
        )
    if path.startswith(("/v2", "/internal/")):
        errors = contract_errors(method, path, response.status_code, response.headers, parsed)
        if errors:
            raise SmokeFailure(f"{where} breaks the contract: {errors}")
    return response, parsed


def create_version(
    client: httpx.Client, spec: str, *, expect: int | tuple[int, ...], rebuild: str | None = None
) -> tuple[httpx.Response, Any]:
    """Route 8 with `Prefer: wait`, which builds the version or joins the build under way, or
    with `rebuild` in the body rebuilds that version."""
    return call(
        client,
        "POST",
        f"/v2/datasets/{spec}/versions",
        expect=expect,
        headers=WAIT,
        body={"rebuild": rebuild} if rebuild else {},
    )


def read_version(client: httpx.Client, spec: str, version: str) -> Any:
    return call(client, "GET", f"/v2/datasets/{spec}/versions/{version}", expect=200)[1]


def read_data(
    client: httpx.Client, spec: str, version: str, fmt: str, *, expect: int | tuple[int, ...]
) -> tuple[httpx.Response, Any]:
    return call(
        client,
        "GET",
        f"/v2/datasets/{spec}/versions/{version}/data",
        expect=expect,
        params={"format": fmt},
    )


def download(client: httpx.Client, response: httpx.Response) -> bytes:
    """The bytes at a 302's location, which is on the API's own origin."""
    link = client.get(response.headers["location"])
    if link.status_code != 200:
        raise SmokeFailure(f"{response.headers['location']} answered {link.status_code}")
    return link.content


def check_route_6(client: httpx.Client, spec: str) -> str:
    _, body = call(client, "GET", f"/v2/datasets/{spec}", expect=200)
    if body["id"] != spec or body["kind"] != "base" or "members" in body:
        raise SmokeFailure(f"route 6 answered {body}")
    return f"2a route 6: {spec} is a base dataset with no members"


def check_route_8(client: httpx.Client, spec: str) -> tuple[str, str, bool]:
    """Builds the dataset's version, 201 on a fresh stack and 200 after a build, and asks again
    for 200 and the same version. Answers the check's line, the version and whether it is new."""
    first, body = create_version(client, spec, expect=(200, 201))
    version = body["id"]
    location = f"/v2/datasets/{spec}/versions/{version}"
    fresh = first.status_code == 201
    named = first.headers.get("location" if fresh else "content-location")
    if not version.startswith("cv_") or named != location:
        raise SmokeFailure(f"route 8 answered {named} for {version}")
    if fresh and (
        first.headers.get("preference-applied") != "wait=30"
        or body["files"]["xlsx"]["state"] != "pending"
    ):
        raise SmokeFailure(f"route 8 built {version} without waiting, with files {body['files']}")
    return f"2b route 8: {first.status_code} {version}", version, fresh


def check_route_8_again(client: httpx.Client, spec: str, version: str) -> str:
    again, body = create_version(client, spec, expect=200)
    if body["id"] != version or again.headers.get("content-location") != (
        f"/v2/datasets/{spec}/versions/{version}"
    ):
        raise SmokeFailure(f"a second route 8 answered {body['id']}, not {version}")
    return f"2b route 8 again: 200 {version}"


def check_join(client: httpx.Client, spec: str) -> str:
    """Two concurrent first requests answer one version and leave one build job."""
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(create_version, client, spec, expect=(200, 201)) for _ in range(2)]
        versions = {future.result()[1]["id"] for future in futures}
    jobs = _psql(
        f"SELECT count(*) FROM datasets.operation WHERE kind = 'build' AND dataset = '{spec}'"
    )
    if len(versions) != 1 or jobs != "1":
        raise SmokeFailure(f"two joined requests answered {versions} with {jobs} build jobs")
    return f"2b join: two concurrent requests share {versions.pop()} and one build job"


def check_files(client: httpx.Client, spec: str, version: str, *, fresh: bool) -> list[str]:
    """Route 10 and the six formats of route 11. Parquet, frame and csv hash to the version's facts;
    xlsx and bundle are 503 `file_pending` on a fresh build, then redirect once the job ran."""
    lines = []
    # Read first: the file jobs start two seconds after the build enqueues them.
    for fmt in ("xlsx", "bundle") if fresh else ():
        _, pending = read_data(client, spec, version, fmt, expect=503)
        if pending["cause"] != "file_pending" or pending["retry_after"] <= 0:
            raise SmokeFailure(f"{fmt} of {version} answered {pending}")
        lines.append(f"2c route 11 {fmt}: 503 file_pending, retry in {pending['retry_after']} s")
    facts = read_version(client, spec, version)["files"]
    for fmt in ("parquet", "frame", "csv"):
        response, _ = read_data(client, spec, version, fmt, expect=302)
        digest = hashlib.sha256(download(client, response)).hexdigest()
        if digest != facts[fmt]["sha256"]:
            raise SmokeFailure(f"{fmt} of {version} hashes to {digest}, facts say {facts[fmt]}")
        lines.append(f"2c route 11 {fmt}: 302, {facts[fmt]['bytes']} bytes match the facts")
    _, rows = read_data(client, spec, version, "json", expect=200)
    if not rows["items"]:
        raise SmokeFailure(f"route 11 json of {version} holds no rows")
    lines.append(f"2c route 11 json: 200, {len(rows['items'])} rows")
    contents = {}
    for fmt in ("xlsx", "bundle"):
        contents[fmt] = download(client, wait_for_redirect(client, spec, version, fmt))
        lines.append(f"2c route 11 {fmt}: 302, {len(contents[fmt])} bytes")
    names = zipfile.ZipFile(io.BytesIO(contents["bundle"])).namelist()
    if not {"README.md", "data/codes.csv"} <= set(names):
        raise SmokeFailure(f"the bundle of {version} holds {names}")
    lines.append(f"2c bundle holds README.md and data/codes.csv among {len(names)} entries")
    return lines


def wait_for_redirect(client: httpx.Client, spec: str, version: str, fmt: str) -> httpx.Response:
    """Route 11 for `fmt` until it redirects, as a client honouring `Retry-After` would."""
    deadline = time.monotonic() + FILE_WAIT_SECONDS
    while True:
        response, body = read_data(client, spec, version, fmt, expect=(302, 503))
        if response.status_code == 302:
            return response
        if body["cause"] != "file_pending" or time.monotonic() > deadline:
            raise SmokeFailure(f"{fmt} of {version} still answers {body}")
        time.sleep(min(float(response.headers["retry-after"]), 2))


def check_keep(client: httpx.Client, spec: str, version: str, stat_var: str) -> list[str]:
    """A native table and an independent search snapshot each keep this exact version."""
    if read_version(client, spec, version)["id"] != version:
        raise SmokeFailure(f"the version read did not return {version}")
    caller = {
        "x-dfo-caller-principal": os.environ["DFO_CALLER_PRINCIPAL"],
        "x-dfo-caller": "ip:" + "0" * 32,
        "Idempotency-Key": secrets.token_hex(16),
    }
    _, card = call(
        client,
        "POST",
        "/v2/components",
        expect=201,
        headers=caller,
        body={"kind": "table", "source": {"dataset": spec, "version": version}},
    )
    token = "shw_" + secrets.token_urlsafe(16)
    principal = service_headers("refresh")
    _, share = call(
        client,
        "POST",
        "/internal/presentation/shares",
        expect=201,
        headers=principal,
        body={
            "kind": "search",
            "latest": False,
            "cards": [],
            "write_token": token,
            "answer": {
                "query": stat_var,
                "parts": [{"part_index": 0, "dataset": spec, "version": version}],
            },
        },
    )
    if share["write_token"] != token:
        raise SmokeFailure("the snapshot share did not return its write token")
    _, opened = call(
        client, "GET", f"/internal/presentation/shares/{share['id']}", expect=200, headers=principal
    )
    parts = opened.get("payload", {}).get("version_parts", [])
    if (
        opened.get("mode") != "snapshot"
        or len(parts) != 1
        or (parts[0].get("spec_id"), parts[0].get("content_version")) != (spec, version)
    ):
        raise SmokeFailure(f"the search snapshot did not retain {spec} {version}")
    held = set(
        _psql(
            "SELECT holder_kind, holder_id FROM datasets.hold "
            f"WHERE version_id = '{version}' AND released_at IS NULL"
        ).splitlines()
    )
    row = _psql(
        f"SELECT kept_at IS NOT NULL, expires_at IS NULL FROM datasets.v2_version WHERE id = '{version}'"
    )
    if not {f"component|{card['id']}", f"pin|share:{share['id']}"} <= held or row != "t|t":
        raise SmokeFailure(
            f"the independent component and search share left holds {held!r} and row {row!r} on {version}"
        )
    _, listing = call(client, "GET", f"/v2/datasets/{spec}/versions", expect=200)
    (item,) = [item for item in listing["items"] if item["id"] == version]
    body = create_version(client, spec, expect=200)[1]
    kept = item["retention"] == body["retention"] == "kept"
    if not kept or "expires_at" in item or "expires_at" in body:
        raise SmokeFailure(f"{version} is listed as {item} and read as {body['retention']}")
    return [
        f"2d keep: component {card['id']} and search snapshot {share['id']} independently keep {version}"
    ]


def check_expiry(client: httpx.Client, spec: str, version: str) -> list[str]:
    """An expired version answers 410 `version_expired`, and a body `rebuild` stores it
    again."""
    built_at = read_version(client, spec, version)["built_at"]
    _psql(
        f"UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = '{version}'"
    )
    _, gone = call(client, "GET", f"/v2/datasets/{spec}/versions/{version}", expect=410)
    _, gone_data = read_data(client, spec, version, "csv", expect=410)
    if gone["code"] != "version_expired" or gone_data["code"] != "version_expired":
        raise SmokeFailure(f"expired {version} answered {gone} and {gone_data}")
    # `built_at` is served to the second, so the rebuild starts in a later second than the build.
    built = datetime.fromisoformat(built_at.replace("Z", "+00:00"))
    time.sleep(max(0.0, (built + timedelta(seconds=1) - datetime.now(UTC)).total_seconds()))
    _, rebuilt = create_version(client, spec, expect=201, rebuild=version)
    if rebuilt["id"] != version or rebuilt["built_at"] <= built_at:
        raise SmokeFailure(
            f"rebuild answered {rebuilt['id']} built at {rebuilt['built_at']}, was {built_at}"
        )
    read_version(client, spec, version)
    response, _ = read_data(client, spec, version, "csv", expect=302)
    stored = download(client, response)
    return [
        f"2e expiry: {version} answers 410 version_expired, then rebuild answers 201 with built_at "
        f"{built_at} moved to {rebuilt['built_at']}, csv {len(stored)} bytes"
    ]


def objects_under(version: str) -> list[dict[str, Any]]:
    """Every object under `version/` in both buckets, from the GCS emulator's listing."""
    emulator = os.environ["STORAGE_EMULATOR_HOST"].rstrip("/")
    found = []
    for bucket in BUCKETS:
        listing = httpx.get(f"{emulator}/storage/v1/b/{bucket}/o", params={"prefix": f"{version}/"})
        listing.raise_for_status()
        found.extend(listing.json().get("items", []))
    return found


def check_takedown(client: httpx.Client, spec: str, version: str, stat_var: str) -> list[str]:
    """`admin takedown` of the rows of `stat_var` exits 0, withdraws the version, and zeroes every
    object under it."""
    # The stack runs from a checkout, which names no commit, so the command gets one to compare.
    commit = "0" * 40

    def takedown(*options: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                *(sys.executable, "-m", "dfo_apis.maintenance.cli", "admin", "takedown", version),
                *("--reason", "smoke-v2", "--by", "smoke-v2", "--serving", commit),
                *(f"--rows=variable={stat_var}", *options),
            ],
            env={
                **os.environ,
                "DFO_BUILD_COMMIT": commit,
                "DFO_TAKEDOWN_COMPONENTS": "true",
                "DFO_EDGE_PURGE_DATASET_FILES": "false",  # The stack has no edge cache.
            },
            capture_output=True,
            text=True,
            check=False,
        )

    planned = takedown("--dry-run")
    lines = [json.loads(line) for line in planned.stdout.splitlines() if line.startswith("{")]
    plan = next((each for each in lines if each["event"] == "datasets_takedown_planned"), None)
    if plan is None:
        raise SmokeFailure(f"no plan to take {version} down: {planned.stdout[-600:]}")
    codes_of = plan["approvals"]
    done = takedown(
        *([f"--matches={codes_of['matches']}"] if codes_of["matches"] else []),
        *([f"--unread=withdraw:{codes_of['unread']}"] if codes_of["unread"] else []),
    )
    if done.returncode != 0:
        raise SmokeFailure(f"takedown of {version} exited {done.returncode}: {done.stderr[-600:]}")
    _, gone = call(client, "GET", f"/v2/datasets/{spec}/versions/{version}", expect=410)
    codes = {gone["code"]}
    for fmt in FORMATS:
        codes.add(read_data(client, spec, version, fmt, expect=410)[1]["code"])
    if codes != {"version_withdrawn"}:
        raise SmokeFailure(f"withdrawn {version} answered {codes}")
    objects = objects_under(version)
    loose = [
        item["name"]
        for item in objects
        if item["size"] != "0" or item.get("metadata", {}).get("dfo-withdrawn") != "1"
    ]
    if not objects or loose:
        raise SmokeFailure(f"{len(objects)} objects under {version}, not withdrawn: {loose}")
    return [
        f"2h takedown: exit 0; routes 10 and 11 answer 410 version_withdrawn for {len(FORMATS)} formats",
        f"2h takedown: {len(objects)} objects under {version} are zero bytes with dfo-withdrawn",
    ]


def main() -> int:
    seeded = {
        entry["name"]: entry
        for entry in json.loads(Path(os.environ["LOCAL_STACK_SEEDED"]).read_text())
    }
    readings = {reading.name: reading for reading in load_fixture().readings}
    if not seeded:
        print("no seeded readings; run `stack.sh seed` first", file=sys.stderr)
        return 1
    oda, population = seeded[ODA_READING]["spec_id"], seeded[POPULATION_READING]["spec_id"]
    stat_var = readings[ODA_READING].series[0].stat_var
    checks = 0

    def run(step: Callable[[], str | list[str]]) -> Any:
        nonlocal checks
        result = step()
        for line in [result] if isinstance(result, str) else result:
            print(line)
            checks += 1

    try:
        # A share is created for the address in this header, which Cloud Run sets on each request.
        with httpx.Client(
            base_url=os.environ["LOCAL_STACK_BASE_URL"], headers=FORWARDED, timeout=120
        ) as client:
            run(lambda: check_route_6(client, oda))
            line, version, fresh = check_route_8(client, oda)
            run(lambda: line)
            run(lambda: check_files(client, oda, version, fresh=fresh))
            run(lambda: check_route_8_again(client, oda, version))
            run(lambda: check_join(client, population))
            run(lambda: check_keep(client, oda, version, stat_var))
            _, built = create_version(client, population, expect=(200, 201))
            run(lambda: check_expiry(client, population, built["id"]))
            run(lambda: check_takedown(client, oda, version, stat_var))
    except SmokeFailure as failure:
        print(f"FAILED: {failure}", file=sys.stderr)
        return 1
    print(f"smoke-v2 passed: {checks} checks over {len(seeded)} readings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
