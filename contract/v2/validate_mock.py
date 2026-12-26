"""Drive every task world's golden path through dfo_tool.py and check the mock against openapi.strict.json.

Run: python validate_mock.py [--port 8799] [--only T03]

Starts its own mock (with --capture-bodies) and stops it at the end. Responses are checked
against openapi.strict.json, the closed form of openapi.yaml. For each task T01 to
T16 it runs the fixture's `golden_path` in a fresh world, then each `extra_paths` entry in
another fresh world, and checks:

- every HTTP response: the status is declared for the route, the body is valid against the
  schema for that status, and Cache-Control matches the route's class where OpenAPI fixes it
- every tool text is at most 2,000 characters (get_skill exempt)
- every structuredContent has at most five series and at most 6,000 characters of compact JSON
- no response is a mock_miss
- the golden path's texts reach the task's pass line (`pass_check`, regexes)
- `cut_expected`: the cut rule fired on a text over 2,000 characters
- `max_http_to`: at most that many HTTP calls name the id

Then it calls every operation of the document once, with the request checks each route runs
(`run_probes`), and fails when an operation went uncalled. It exits non-zero when no task ran
or the strict document cannot be read.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from secrets import token_urlsafe

import httpx
import jsonschema
import trial_server
from referencing import Registry, Resource

HERE = Path(__file__).resolve().parent
STRUCTURED_SERIES, STRUCTURED_CHARS = 5, 6000
PY = sys.executable
# The closed form of openapi.yaml (strict.py), so an unknown or removed member fails.
STRICT = HERE / "openapi.strict.json"


def load_spec() -> dict:
    """The strict document. A missing or unreadable baseline stops the run."""
    try:
        spec = json.loads(STRICT.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot load the baseline {STRICT}: {exc}") from exc
    if not spec.get("paths"):
        raise SystemExit(f"the baseline {STRICT} declares no paths")
    return spec


SPEC = load_spec()
# Headers a response that declares them always sends. The others (rate limits, Link,
# Preference-Applied, Content-Location, Deprecation and Sunset) are conditional, and are
# checked against their schema when sent. A 415 declares Accept-Post and Accept-Patch and
# sends the one of its method (MEDIA_HEADER).
ALWAYS_SENT = frozenset(
    {
        "cache-control",
        "x-dfo-commit",
        "x-dfo-trace-id",
        "server-timing",
        "location",
        "etag",
        "cache-tag",
        "www-authenticate",
        "retry-after",
        "vary",
    }
)
MEDIA_HEADER = {"POST": "accept-post", "PATCH": "accept-patch"}
REGISTRY = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
OPERATIONS = [
    (re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$"), method.upper(), op)
    for path, item in SPEC["paths"].items()
    for method, op in item.items()
]
TEMPLATES = [path for path, item in SPEC["paths"].items() for _ in item]


def absolute_refs(node: object) -> object:
    """A schema whose local $refs point into the registered document."""
    if isinstance(node, dict):
        return {
            k: ("urn:dfo" + v if k == "$ref" and v.startswith("#/") else absolute_refs(v))
            for k, v in node.items()
        }
    if isinstance(node, list):
        return [absolute_refs(v) for v in node]
    return node


def deref(node: dict) -> dict:
    while isinstance(node, dict) and "$ref" in node:
        target: dict = SPEC
        for key in node["$ref"].removeprefix("#/").split("/"):
            target = target[key]
        node = target
    return node


# The component problems whose ETag only the owner's failed plain JSON read carries.
VALIDATOR_AT_TIMES = tuple(
    SPEC["components"]["responses"][name] for name in ("ComponentReadProblem", "ComponentReadRetry")
)


def header_errors(where: str, method: str, response: dict, headers: dict[str, str]) -> list[str]:
    """Each declared header: present when it is always sent, and valid against its schema."""
    errors = []
    for name, declared in response.get("headers", {}).items():
        schema = deref(deref(declared).get("schema", {}))
        value = headers.get(name.lower())
        always = name.lower() in ALWAYS_SENT or MEDIA_HEADER.get(method) == name.lower()
        if name == "ETag" and response in VALIDATOR_AT_TIMES:
            always = False
        if value is None:
            if always:
                errors.append(f"{where}: no {name} header")
            continue
        typed: object = value
        if schema.get("type") == "integer":
            typed = int(value) if value.isdigit() else value
        validator = jsonschema.Draft202012Validator(absolute_refs(schema), registry=REGISTRY)
        if not validator.is_valid(typed):
            errors.append(f"{where}: {name} {value!r} does not match {schema}")
    return errors


def check_http(record: dict) -> list[str]:
    """Problems with one logged response against the strict document."""
    path = record["path"]
    if record.get("code") == "internal_error" or (
        record["status"] >= 500
        and not (
            record["status"] == 503
            and record.get("code") in ("capacity_exhausted", "model_unavailable")
        )
    ):
        return [f"{record['method']} {path}: unexpected mock server failure: {record.get('body')}"]
    if path.startswith("/storage/"):
        return []
    found = [(p, m, op) for p, m, op in OPERATIONS if p.match(path)]
    matched = [op for p, m, op in found if m == record["method"]]
    if not matched and found and record["status"] == 405:
        # info.description: a method a path does not serve answers 405 method_not_allowed with
        # an Allow header listing the methods it serves.
        allow = {k.lower(): v for k, v in record.get("response_headers", {}).items()}.get("allow")
        served = {m for _, m, _ in found}
        if record.get("code") != "method_not_allowed":
            return [f"{record['method']} {path}: 405 with code {record.get('code')}"]
        if allow is None or {m.strip() for m in allow.split(",")} != served:
            return [f"{record['method']} {path}: 405 Allow {allow!r}, served {sorted(served)}"]
        problem = jsonschema.Draft202012Validator(
            {"$ref": "urn:dfo#/components/schemas/Problem"}, registry=REGISTRY
        )
        return [
            f"{record['method']} {path} 405: {err.message[:160]}"
            for err in list(problem.iter_errors(record.get("body")))[:3]
        ]
    if not matched:
        return [
            f"{record['method']} {path}: {record['status']} {record.get('code')}; the path has no "
            f"{record['method']} operation, so OpenAPI declares no response for it"
        ]
    op = matched[0]
    status = str(record["status"])
    responses = op["responses"]
    if status not in responses:
        return [
            f"{record['method']} {path}: status {status} not declared (code {record.get('code')})"
        ]
    response = deref(responses[status])
    headers = {k.lower(): v for k, v in record.get("response_headers", {}).items()}
    errors = header_errors(
        f"{record['method']} {path} {status}", record["method"], response, headers
    )
    media = headers.get("content-type", "").split(";")[0]
    declared = response.get("content", {})
    content = declared.get(media)
    if "body" not in record:
        # Logs capture JSON only. The journey checks the event stream directly.
        if record["method"] != "HEAD" and declared:
            if content is None:
                errors.append(
                    f"{record['method']} {path} {status}: media type {media} not declared"
                )
            elif media.endswith("json"):
                errors.append(f"{record['method']} {path} {status}: missing JSON body")
        return errors
    if content is None:
        return [*errors, f"{record['method']} {path} {status}: media type {media} not declared"]
    schema = content.get("schema", {})
    validator = jsonschema.Draft202012Validator(absolute_refs(schema), registry=REGISTRY)
    for err in list(validator.iter_errors(record["body"]))[:3]:
        where = "/" + "/".join(map(str, err.absolute_path))
        errors.append(f"{record['method']} {path} {status}: {where} {err.message[:160]}")
    return errors


def structured_size(structured: object) -> int:
    return len(json.dumps(structured, separators=(",", ":"), ensure_ascii=False))


def last_record(world: str) -> dict:
    lines = (HERE / "runs" / world / "tools.jsonl").read_text().splitlines()
    return json.loads(lines[-1])


def substitute(args: dict, seen: dict) -> dict:
    text = json.dumps(args)
    for key, value in seen.items():
        text = text.replace(f'"${key}"', json.dumps(value))
    return json.loads(text)


def remember(structured: object, seen: dict) -> None:
    if isinstance(structured, dict):
        ident = str(structured.get("id", ""))
        if ident.startswith("job_"):
            seen["job"] = ident
        if ident.startswith("comp_"):
            seen["component"] = ident


def run_path(base: str, world: str, path: list) -> list[dict]:
    seen: dict = {}
    records = []
    for tool, args in path:
        args = substitute(args, seen)
        subprocess.run(
            [PY, str(HERE / "dfo_tool.py"), "--base", f"{base}/{world}", tool, json.dumps(args)],
            check=True,
            capture_output=True,
            text=True,
        )
        rec = last_record(world)
        remember(rec["structuredContent"], seen)
        records.append(rec)
    return records


def check_world(world: str, records: list[dict], fixture: dict, golden: bool) -> list[str]:
    errors = []
    http = [
        json.loads(line) for line in (HERE / "runs" / world / "http.jsonl").read_text().splitlines()
    ]
    import score_run

    errors += score_run.main(world)["faults"]
    for h in http:
        errors += check_http(h)
        if h.get("code") == "mock_miss":
            errors.append(f"mock_miss: {h['method']} {h['path']}?{h['query']}")
    for rec in records:
        if rec["tool"] != "get_skill" and rec["text_length"] > 2000:
            errors.append(f"{rec['tool']} text is {rec['text_length']} characters")
        structured = rec["structuredContent"]
        if not structured:
            continue
        if structured_size(structured) > STRUCTURED_CHARS:
            errors.append(
                f"{rec['tool']} structuredContent is {structured_size(structured)} characters, "
                f"over {STRUCTURED_CHARS}"
            )
        series = structured.get("series") if isinstance(structured, dict) else None
        if isinstance(series, list) and len(series) > STRUCTURED_SERIES:
            errors.append(f"{rec['tool']} structuredContent has {len(series)} series")
    if not golden:
        return errors
    texts = "\n".join(r["text"] for r in records)
    errors += [
        f"pass line not reached: /{p}/"
        for p in fixture.get("pass_check", [])
        if not re.search(p, texts)
    ]
    if fixture.get("cut_expected") and not any(
        r["cut"] and r["cut"]["chars_before"] > 2000 for r in records
    ):
        errors.append("the cut rule did not fire")
    for ident, most in fixture.get("max_http_to", {}).items():
        n = sum(ident in h["path"] for h in http)
        if n > most:
            errors.append(f"{n} HTTP calls name {ident}, at most {most} expected")
    return errors


TOKEN = {"Authorization": "Bearer eyJhbGciOiJFUzI1NiIs.trial"}
JSON = {"Content-Type": "application/json"}


def probe_answer_pages(http: httpx.Client, sid: str, cv: str) -> None:
    version_path = f"/v2/datasets/{sid}/versions/{cv}"
    before = http.get(version_path).raise_for_status().json()
    part = {"part_index": 0, "dataset": sid, "question": None}
    versioned = {**part, "version": cv}

    def create(parts: list[dict], *, key: str | None = None) -> httpx.Response:
        return http.post(
            "/v2/components",
            headers=TOKEN | {"Idempotency-Key": key or token_urlsafe(18)},
            json={"kind": "page", "answer": {"query": "ODA", "parts": parts}},
        )

    live = create([part])
    assert live.status_code == 201, live.text
    live_body = live.json()
    assert live_body["live"] and live_body["items"] == []
    assert live_body["answer"]["parts"] == [part]
    live_read = http.get(f"/v2/components/{live_body['id']}").raise_for_status()
    assert live_read.headers["cache-control"].split(", ")[0] == "no-store"
    assert live_read.json()["answer"] == live_body["answer"]
    assert http.get(version_path).raise_for_status().json()["retention"] == before["retention"]

    for parts in ([part, part], [part, {**versioned, "part_index": 1}]):
        refused = create(parts)
        assert refused.status_code == 400 and refused.json()["code"] == "request_invalid", (
            refused.text
        )
        assert refused.json()["pointer"] == "/answer/parts"

    key = token_urlsafe(18)
    snapshot = create([versioned, {**versioned, "part_index": 3}], key=key)
    assert snapshot.status_code == 201, snapshot.text
    body = snapshot.json()
    assert not body["live"] and body["items"] == []
    digest = f"sha256:{before['files']['csv']['sha256']}"
    expected = [{**versioned, "part_index": index, "artifact_digest": digest} for index in (0, 3)]
    assert body["answer"]["parts"] == expected
    assert http.get(version_path).raise_for_status().json()["retention"] == "kept"
    repeated = create([versioned, {**versioned, "part_index": 3}], key=key)
    assert repeated.status_code == 200 and repeated.json()["id"] == body["id"]

    path = f"/v2/components/{body['id']}"
    current = http.get(path, headers=TOKEN).raise_for_status()
    assert current.json()["answer"] == body["answer"]
    edit_headers = TOKEN | {"If-Match": current.headers["etag"]}
    patched = http.patch(
        path,
        json={"title": "Changed"},
        headers=edit_headers | {"Content-Type": "application/merge-patch+json"},
    )
    fixed = http.post(f"{path}/fix", json={}, headers=edit_headers)
    for refused in (patched, fixed):
        assert refused.status_code == 400 and refused.json()["code"] == "request_invalid", (
            refused.text
        )
    removed = http.delete(path, headers=edit_headers).raise_for_status()
    assert removed.json()["withdrawn"] is True
    gone = http.get(path)
    assert gone.status_code == 410 and gone.json()["code"] == "component_withdrawn"


def probe_saved_frame_reference(http: httpx.Client, ids: dict) -> None:
    sid, cv = ids["ke_ug"], ids["ke_ug_cv"]
    root = "/internal/presentation/datasets"
    path = f"{root}/{sid}/versions/{cv}/reference"
    proof = {"X-DFO-Principal": "trial-refresh"}

    denied = http.get(path, headers=TOKEN)
    assert denied.status_code == 401 and denied.json()["code"] == "unauthenticated"
    denied = http.get(path, headers={"X-DFO-Principal": "trial-no-grant"})
    assert denied.status_code == 403 and denied.json()["code"] == "forbidden"

    known = http.get(path, headers=proof).raise_for_status()
    assert known.json() == {"dataset": sid, "version": cv}
    assert known.headers["cache-control"] == "no-store"
    for pair in (
        f"{ids['sector']}/versions/{cv}",
        f"{sid}/versions/{ids['ke_ug_old']}",
        f"ops_{'1' * 32}/versions/ocv_{'2' * 32}",
    ):
        unknown = http.get(f"{root}/{pair}/reference", headers=proof)
        assert unknown.status_code == 404 and unknown.json()["code"] == "version_unknown"
        assert "location" not in unknown.headers
    wrong_method = http.post(path, headers=proof)
    assert wrong_method.status_code == 405 and wrong_method.headers["allow"] == "GET"


def run_probes(base: str, world: str) -> None:
    """Call every operation of the document once, in the journeys' world, beside the request
    checks each route runs. check_http judges each response and `uncovered` the coverage."""
    ids = json.loads((HERE / "fixtures" / "J.json").read_text())["ids"]
    sid, cv, ds = ids["ke_ug"], ids["ke_ug_cv"], f"/v2/datasets/{ids['ke_ug']}"
    with httpx.Client(base_url=f"{base}/{world}", timeout=30) as http:

        def call(method: str, path: str, **kw: object) -> httpx.Response:
            return http.request(method, path, **kw)

        def create(body: dict, headers: dict = TOKEN) -> httpx.Response:
            key = {"Idempotency-Key": token_urlsafe(18)}
            return call("POST", "/v2/components", json=body, headers=headers | key)

        call("GET", "/v2")
        call("GET", "/v2", params={"view": "full"})
        call("GET", "/v2/openapi.json")
        question = {"question": "ODA from Germany to Kenya and Uganda by sector"}
        call("POST", "/v2/search/resolve", content=json.dumps(question), headers={})
        call("POST", "/v2/search/resolve", json=question, headers={"Origin": "https://x.example"})
        call("POST", "/v2/search/resolve", json=question, headers={"X-API-Key": "k"})
        call("POST", "/v2/datasets", content=b"{}", headers={"Content-Type": "text/plain"})
        call("GET", ds)
        call("GET", f"/v2/datasets/{ids['sector']}/options", params={"axis": "recipient"})
        call("GET", f"/v2/datasets/{ids['sector']}/options", params={"axis": "nonesuch"})
        call("POST", f"{ds}/versions", json={})
        call("POST", f"{ds}/versions", json={}, params={"rebuild": cv})
        call("GET", f"{ds}/versions")
        call("GET", f"{ds}/versions/{cv}")
        call("GET", f"{ds}/versions/{cv}", params={"view": "full"})
        call("GET", f"{ds}/versions/{cv}/data", params={"format": "json"})
        call("GET", f"{ds}/versions/{cv}/data", params={"format": "csv"})
        job = call("POST", f"/v2/datasets/{ids['job202']}/versions", json={}, headers=TOKEN)
        call("GET", f"/v2/jobs/{job.json()['id']}")
        call("GET", "/v2/graph/node", params={"id": ["country/KEN", "country/NOWHERE"]})
        call("GET", "/internal/graph/schema")
        call("GET", "/internal/graph/schema/terms")
        call("GET", "/internal/graph/schema/terms/un_system")
        call("GET", "/internal/graph/schema/usage")
        call("GET", "/internal/graph/schema/usage/base")
        call("GET", "/internal/graph/schema/usage/un_system")
        call("GET", "/internal/graph/schema/node?id=country/KEN")
        call("POST", "/internal/graph/schema/check", json={"rows": []})
        call("GET", "/internal/graph/schema/search?q=Kenya")
        call("GET", "/v2/search/catalogue")
        call("GET", "/v2/search/catalogue", params={"place": "country/KEN"})
        call("POST", "/internal/search/stated-scope", json={"texts": []})
        call("GET", "/v2/graph/node", params={"name": "Kenya"})
        call("GET", "/v2/graph/node", params={"kind": "place"})
        call("GET", "/v2/graph/node/detail", params={"id": "country/KEN"})
        call("GET", "/v2/graph/node/members", params={"id": "dc/g/DAC", "relation": "includes"})
        probe_saved_frame_reference(http, ids)
        assert call("POST", "/internal/search/restore", json={}).status_code == 403
        share = "/internal/presentation/shares/Saved001"
        assert call("GET", share).status_code == 401
        opened = call("GET", share, headers={"X-DFO-Principal": "trial-refresh"})
        assert opened.status_code == 200 and opened.json()["id"] == "Saved001"
        probe_answer_pages(http, sid, cv)
        made = create({"kind": "source", "source": {"dataset": sid, "version": cv}})
        cid = made.json()["id"]
        call("GET", "/v2/components", params={"owner": "me"}, headers=TOKEN)
        etag = call("GET", f"/v2/components/{cid}", headers=TOKEN).headers["etag"]
        call("GET", f"/v2/components/{cid}", params={"view": "full"}, headers=TOKEN)
        patch = TOKEN | {"If-Match": etag}
        call("PATCH", f"/v2/components/{cid}", json={"title": "x"}, headers=patch)
        merge = patch | {"Content-Type": "application/merge-patch+json"}
        call("PATCH", f"/v2/components/{cid}", content=b'{"title": "x"}', headers=merge)
        cited = create({"kind": "citation", "source": {"dataset": sid, "version": cv}})
        create({"kind": "citation", "source": {"dataset": sid, "version": cv}}, headers={})
        citation = cited.json()["id"]
        tag = call("GET", f"/v2/components/{citation}", headers=TOKEN).headers["etag"]
        call(
            "PATCH",
            f"/v2/components/{citation}",
            content=b'{"title": "x"}',
            headers=TOKEN | {"If-Match": tag, "Content-Type": "application/merge-patch+json"},
        )
        call("POST", f"/v2/components/{cid}/fix", json={}, headers=patch)
        now = call("GET", f"/v2/components/{cid}", headers=TOKEN).headers["etag"]
        call("DELETE", f"/v2/components/{cid}", headers=TOKEN | {"If-Match": now})
        call("POST", "/v2/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        call("POST", "/v2/mcp", json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}])
        call("GET", "/v2/mcp")
        call("GET", f"/v/{cv}", headers={"Accept": "text/html"})
        call("GET", f"/v/{cv}")
        call("GET", f"/v/{cv}/data", params={"format": "csv"})
        call("GET", f"/v/{cv}/data", params={"format": "pdf"})
        for path in (
            "/internal/presentation/catalogue",
            f"/internal/presentation/components/{cid}/drawing",
            f"/internal/presentation/components/{cid}/legacy",
            f"/internal/presentation/datasets/{sid}/versions/{cv}/drawing",
            "/internal/graph/nodes?id=country/KEN",
            "/internal/graph/names?name=Kenya",
        ):
            call("GET", path)


def uncovered(stamp: str) -> list[str]:
    """The document's operations no logged request of this run reached."""
    hit: set[tuple[str, str]] = set()
    for log in (HERE / "runs").glob(f"*{stamp}*/http.jsonl"):
        for line in log.read_text().splitlines():
            record = json.loads(line)
            hit |= {
                (template, method)
                for template, (pattern, method, _) in zip(TEMPLATES, OPERATIONS, strict=True)
                if method == record["method"] and pattern.match(record["path"])
            }
    return [
        f"{method} {template}"
        for template, (_, method, _) in zip(TEMPLATES, OPERATIONS, strict=True)
        if (template, method) not in hit
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--only")
    ns = parser.parse_args()
    stamp = token_urlsafe(8)
    server, base = trial_server.start(ns.port)
    try:
        failed = 0
        totals = {"tasks": 0, "tool_calls": 0, "http_calls": 0, "max_text": 0, "max_structured": 0}
        for path in sorted((HERE / "fixtures").glob("T*.json")):
            tid = path.stem
            if ns.only and tid != ns.only:
                continue
            fixture = json.loads(path.read_text())
            errors, tools, http = [], 0, 0
            for n, steps in enumerate([fixture["golden_path"], *fixture.get("extra_paths", [])]):
                world = f"{tid}-validate{stamp}" + (f"x{n}" if n else "")
                records = run_path(base, world, steps)
                errors += check_world(world, records, fixture, golden=n == 0)
                tools += len(records)
                http += sum(len(r["http"]) for r in records)
                totals["max_text"] = max(
                    [totals["max_text"]]
                    + [r["text_length"] for r in records if r["tool"] != "get_skill"]
                )
                totals["max_structured"] = max(
                    [totals["max_structured"]]
                    + [structured_size(r["structuredContent"]) for r in records]
                )
            totals["tasks"] += 1
            totals["tool_calls"] += tools
            totals["http_calls"] += http
            print(
                f"{tid}: {'ok' if not errors else 'FAIL'} ({tools} tool calls, {http} HTTP calls)"
            )
            for e in errors:
                print("   ", e)
            failed += bool(errors)
        world = f"J-validate{stamp}probes"
        run_probes(base, world)
        errors = []
        for line in (HERE / "runs" / world / "http.jsonl").read_text().splitlines():
            record = json.loads(line)
            errors += check_http(record)
            if record.get("code") == "mock_miss":
                errors.append(f"mock_miss: {record['method']} {record['path']}?{record['query']}")
        # A run of one task reaches only that task's routes.
        errors += [f"no request reached {op}" for op in ([] if ns.only else uncovered(stamp))]
        print(f"probes: {'ok' if not errors else 'FAIL'} (every operation of the document)")
        for e in errors:
            print("   ", e)
        failed += bool(errors)
        print(json.dumps({**totals, "failed": failed}))
        if not totals["tasks"]:
            print("no task ran: --only names no fixture, or fixtures/ holds no T*.json")
            return 1
        return 1 if failed else 0
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
