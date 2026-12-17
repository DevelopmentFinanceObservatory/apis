"""Write the contract's answer examples from the served route, or check them.

Each example under `components.examples` in `contract/v2/openapi.yaml` is the body the mounted
`/v2` app answers to the request `EXAMPLES` names for it, over the offline fixtures. Every action
the body holds, each `next` request with a body or none needed and each `edit`, which posts to
route 5, is then sent to the same app and must answer a 2xx status the contract documents for
its operation, with a body that validates against that status's schema.

    .venv/bin/python scripts/contract_examples.py --write
    .venv/bin/python scripts/contract_examples.py --check

The app runs at identity version 2 (`DFO_V2_IDENTITY`), where route 5 serves. `--write`
replaces each example's `value` with the answered body. `--check` exits 1 when an example
differs from the answered body, naming it. Both exit 2, naming the routes, when a route an
example or one of its actions needs is not mounted on this tree, so a tree without route 4
never passes a check it cannot run.

The offline app comes from `tests.apis.v2.answer.offline.offline_app`, a context manager that
yields the `/v2` app with every route group over the shared offline fixtures.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jsonschema
import yaml
from referencing import Registry, Resource

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "contract" / "v2" / "openapi.yaml"
OFFLINE_APP = "tests.apis.v2.answer.offline:offline_app"

ANSWER = ("POST", "/v2/search/resolve")
EDIT = ("POST", "/v2/datasets")

EXAMPLES: dict[str, dict[str, Any]] = {
    "AnswerDefiniteWithAlternatives": {
        "question": "Aid from Germany to East Africa in 2022, not from OECD CRS."
    },
    "AnswerMixed": {
        "question": "Aid from Germany to Kenya in 2022, and agricultural land in Kenya."
    },
    "AnswerDeclined": {"question": "Is aid to Kenya working?"},
    "AnswerCandidatesForAName": {"question": "GDP of Congo, 2022."},
}
"""The route 4 request body that answers each example."""


def _template(path: str) -> str:
    """`path` with every path parameter written `{}`, so two spellings of a route compare."""
    return re.sub(r"\{[^}]+\}", "{}", path)


def contract_route(spec: dict[str, Any], method: str, href: str) -> tuple[str, dict[str, Any]]:
    """The contract path that `href` matches and its operation for `method`."""
    target = href.split("?", 1)[0]
    for path, item in spec["paths"].items():
        if re.fullmatch(re.sub(r"\{[^}]+\}", "[^/]+", path), target) and method.lower() in item:
            return path, item[method.lower()]
    raise LookupError(f"the contract has no {method} {href}")


def mounted(app: Any) -> set[tuple[str, str]]:
    """Each method and path template the `/v2` app serves."""
    return {
        (method, _template(route.path))
        for route in app.state.offered_routes
        for method in getattr(route, "methods", None) or ()
    }


def actions(body: object) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every ready request in `body`, by JSON pointer: each `next` with its `method` and
    `href`, and each `edit` as the route 5 post it is. A POST without a body is skipped, since
    its caller writes the body."""

    def walk(node: object, pointer: str) -> Iterator[tuple[str, dict[str, Any]]]:
        if isinstance(node, dict):
            if "method" in node and "href" in node and (node["method"] != "POST" or "body" in node):
                yield pointer, node
            for key, value in node.items():
                if key == "edit":
                    yield f"{pointer}/edit", {"method": EDIT[0], "href": EDIT[1], "body": value}
                else:
                    yield from walk(value, f"{pointer}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                yield from walk(value, f"{pointer}/{i}")

    yield from walk(body, "")


def missing_routes(spec: dict[str, Any], served: set[tuple[str, str]], requests: list) -> set:
    """The contract routes among `requests` that the app does not serve."""
    missing = set()
    for method, href in requests:
        path, operation = contract_route(spec, method, href)
        if (method, _template(path)) not in served:
            missing.add(f"route {operation.get('x-route')} ({method} {path})")
    return missing


def documented(spec: dict[str, Any], method: str, href: str) -> dict[int, str]:
    """The 2xx statuses the contract documents for `method` on `href`, each with its body's
    schema reference."""
    _, operation = contract_route(spec, method, href)
    return {
        int(status): response["content"]["application/json"]["schema"]["$ref"]
        for status, response in operation["responses"].items()
        if status.startswith("2") and "content" in response
    }


def answer_and_check(spec: dict[str, Any], client: Any, name: str) -> dict[str, Any]:
    """The body route 4 answers for example `name`, after every action in it answered a
    documented status with a valid body."""
    registry = Registry().with_resource(
        "urn:dfo",
        Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **spec}),
    )
    response = client.request(*ANSWER, json=EXAMPLES[name])
    statuses = documented(spec, *ANSWER)
    if response.status_code not in statuses:
        raise SystemExit(f"{name}: route 4 answered {response.status_code}: {response.text}")
    body = response.json()
    for pointer, action in actions(body):
        r = client.request(action["method"], action["href"], json=action.get("body"))
        schemas = documented(spec, action["method"], action["href"])
        if r.status_code not in schemas:
            raise SystemExit(f"{name}{pointer}: {r.status_code} {r.text}")
        validator = jsonschema.Draft202012Validator(
            {"$ref": f"urn:dfo{schemas[r.status_code]}"}, registry=registry
        )
        if errors := [e.message for e in validator.iter_errors(r.json())]:
            raise SystemExit(f"{name}{pointer}: {errors[:3]}")
    return body


def _offline_app() -> Any:
    module, _, attribute = OFFLINE_APP.partition(":")
    return getattr(importlib.import_module(module), attribute)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    # The examples' edits post to route 5, which serves at identity version 2 only.
    os.environ["DFO_V2_IDENTITY"] = "true"
    from fastapi.testclient import TestClient

    from dfo_apis.v2.mount import RouteGroup, build_v2_app

    spec = yaml.safe_load(SOURCE.read_text())
    unknown = set(EXAMPLES) ^ set(spec["components"]["examples"])
    if unknown:
        print(f"examples without a request, or requests without an example: {sorted(unknown)}")
        return 2
    served = mounted(build_v2_app(set(RouteGroup), release_id=lambda: None))
    needed = [ANSWER] + [
        (action["method"], action["href"])
        for example in spec["components"]["examples"].values()
        for _, action in actions(example["value"])
    ]
    if missing := missing_routes(spec, served, needed):
        print(f"not mounted on this tree: {', '.join(sorted(missing))}")
        return 2

    with _offline_app()() as app, TestClient(app) as client:
        answered = {name: answer_and_check(spec, client, name) for name in EXAMPLES}
    differs = [
        n for n, body in answered.items() if spec["components"]["examples"][n]["value"] != body
    ]
    if args.check:
        if differs:
            print(f"examples that differ from the served answer: {differs}")
            return 1
        return 0
    text = SOURCE.read_text()
    for name in differs:
        text = _replace_value(text, name, answered[name])
    SOURCE.write_text(text)
    print(f"wrote {len(differs)} of {len(answered)} examples")
    return 0


def _replace_value(text: str, name: str, body: dict[str, Any]) -> str:
    """`text` with example `name`'s `value` block replaced by `body` as indented JSON, which is
    YAML."""
    lines = text.splitlines(keepends=True)
    start = lines.index(f"    {name}:\n")
    value = next(i for i in range(start + 1, len(lines)) if lines[i] == "      value:\n")
    end = next(
        (
            i
            for i in range(value + 1, len(lines))
            if lines[i].strip() and not lines[i].startswith("        ")
        ),
        len(lines),
    )
    dumped = json.dumps(body, indent=2, ensure_ascii=False).splitlines()
    block = ["      value:\n", *(f"        {line}\n" for line in dumped)]
    return "".join(lines[:value] + block + lines[end:])


if __name__ == "__main__":
    sys.exit(main())
