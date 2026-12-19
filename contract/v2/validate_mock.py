"""Drive every task world's golden path through dfo_tool.py and check the mock against openapi.yaml.

Run: python validate_mock.py [--port 8799] [--only T03]

Starts its own mock (with --capture-bodies) and stops it at the end. For each task T01 to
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
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from secrets import token_urlsafe

import jsonschema
import trial_server
import yaml
from referencing import Registry, Resource

HERE = Path(__file__).resolve().parent
STRUCTURED_SERIES, STRUCTURED_CHARS = 5, 6000
PY = sys.executable
SPEC = yaml.safe_load((HERE / "openapi.yaml").read_text())
REGISTRY = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
OPERATIONS = [
    (re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + "$"), method.upper(), op)
    for path, item in SPEC["paths"].items()
    for method, op in item.items()
]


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


def check_http(record: dict) -> list[str]:
    """Problems with one logged response against openapi.yaml."""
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
    errors = []
    headers = {k.lower(): v for k, v in record.get("response_headers", {}).items()}
    cache_header = response.get("headers", {}).get("Cache-Control")
    if cache_header:
        const = deref(cache_header).get("schema", {}).get("const")
        if const and headers.get("cache-control") != const:
            errors.append(
                f"{record['method']} {path} {status}: Cache-Control {headers.get('cache-control')!r}, "
                f"declared {const!r}"
            )
    if "x-dfo-commit" in response.get("headers", {}) and "x-dfo-commit" not in headers:
        errors.append(f"{record['method']} {path} {status}: no x-dfo-commit header")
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
        print(json.dumps({**totals, "failed": failed}))
        return 1 if failed else 0
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
