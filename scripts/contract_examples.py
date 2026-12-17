"""Write the contract's answer examples from the served route, or check them.

Each example under `components.examples` in `contract/v2/openapi.yaml` is the body the mounted
`/v2` app answers to the request `EXAMPLES` names for it, over the offline fixtures. Every action
the body holds, each `next` request with a body or none needed and each `edit`, which posts to
route 5, is then sent to the same app and must answer a 2xx status the contract documents for
its operation, with a body that validates against that status's schema.

    .venv/bin/python scripts/contract_examples.py --write
    .venv/bin/python scripts/contract_examples.py --check

R01's answers to the MCP tool's page tests are composed from parts the same app answers
(`WORLD_ANSWERS`), and checked the same way.

The examples' actions run again on the contract mock (`contract/v2/mock_server.py`) in its
world R01 (`contract/v2/fixtures/R01.json`), whose `answered` datasets are the ones the
examples reach: each dataset an answer names, each `base` of an edit and each dataset a `next`
reads, as route 6 serves it.

The app runs at identity version 2 (`DFO_V2_IDENTITY`), where route 5 serves. `--write`
replaces each example's `value` with the answered body, and R01's composed answers and its
`answered` datasets with the served ones. `--check` exits 1 when an example, a composed answer
or R01's `answered` datasets differ from what the app serves, naming them. Both exit 2, naming the routes, when a route an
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
WORLD = ROOT / "contract" / "v2" / "fixtures" / "R01.json"
OFFLINE_APP = "tests.apis.v2.answer.offline:offline_app"

ANSWER = ("POST", "/v2/search/resolve")
EDIT = ("POST", "/v2/datasets")
DATASET_HREF = re.compile(r"^/v2/datasets/(spec_[0-9a-f]{32})(?:[/?]|$)")

EXAMPLES: dict[str, dict[str, Any]] = {
    "AnswerDefiniteWithAlternatives": {"question": "population of Kenya"},
    "AnswerMixed": {"question": "GDP of Kenya and the ten largest donors of aid to Kenya"},
    "AnswerDeclined": {"question": "Should Germany give more aid to Kenya?"},
    "AnswerCandidates": {"question": "GDP of Ethiopia"},
}
"""The route 4 request body that answers each example."""

WORLD_ANSWERS: dict[str, dict[str, Any]] = {
    "one part with alternatives": {
        "parts": ["population of Kenya"],
        "measure": "population growth rate in Kenya",
    },
    "no data part": {
        "parts": ["female population of Togo"],
        "alternate": "total population of Togo",
    },
    "six parts": {
        "parts": [
            "population of Kenya",
            "GDP of Kenya in 2020",
            "life expectancy in Kenya",
            "fertility rate in Kenya",
            "inward remittances to Kenya",
            "internet users in Ethiopia",
        ],
        "measure": "population growth rate in Kenya",
    },
}
"""R01's answers to the MCP tool's page tests, by the words that match each, composed from the
first part the offline app answers to each question. The recorded model bank holds no
extraction past three parts, and the offline engine offers no `measure` or `alternate`
alternative, so the six-part answer joins six one-part answers, and a `measure` or `alternate`
alternative names the dataset of the part the app answers to its question. The contract gives
neither relation an edit."""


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

    def walk(routes: Any, prefix: str) -> Iterator[tuple[str, str]]:
        for route in routes:
            # A router included in a router stays one entry holding the router it includes.
            if included := getattr(route, "original_router", None):
                yield from walk(included.routes, prefix + route.include_context.prefix)
            for method in getattr(route, "methods", None) or ():
                yield method, _template(prefix + route.path)

    return set(walk(app.state.offered_routes, ""))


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


def reached(body: object) -> set[str]:
    """The id of every dataset `body` reaches: each `dataset` it names, each edit's `base` and
    each dataset a request reads."""
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(dataset := node.get("dataset"), dict) and "id" in dataset:
                found.add(dataset["id"])
            if isinstance(edit := node.get("edit"), dict):
                found.add(edit["base"])
            if isinstance(href := node.get("href"), str) and (read := DATASET_HREF.match(href)):
                found.add(read.group(1))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(body)
    return found


def world_entries(client: Any, ids: set[str]) -> dict[str, dict[str, Any]]:
    """R01's entry for each dataset in `ids`: its definition, and its sentence when it has one,
    as route 6 serves them, stored."""
    entries = {}
    for dataset_id in sorted(ids):
        response = client.get(f"/v2/datasets/{dataset_id}")
        if response.status_code != 200:
            raise SystemExit(f"{dataset_id}: route 6 answered {response.status_code}")
        body = response.json()
        entries[dataset_id] = {
            **({"sentence": body["sentence"]} if "sentence" in body else {}),
            "definition": body["definition"],
            "request": {"kind": "stored"},
        }
    return entries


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


def check_actions(spec: dict[str, Any], client: Any, name: str, body: object) -> None:
    """Send every action in `body` to the app, and exit naming the first that answers a status
    the contract does not document for it, or a body that its schema refuses."""
    registry = Registry().with_resource(
        "urn:dfo",
        Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **spec}),
    )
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


def answer(spec: dict[str, Any], client: Any, name: str, request: dict[str, Any]) -> dict[str, Any]:
    """The body route 4 answers to `request`, at a status the contract documents."""
    response = client.request(*ANSWER, json=request)
    if response.status_code not in documented(spec, *ANSWER):
        raise SystemExit(f"{name}: route 4 answered {response.status_code}: {response.text}")
    return response.json()


def answer_and_check(spec: dict[str, Any], client: Any, name: str) -> dict[str, Any]:
    """The body route 4 answers for example `name`, after every action in it answered a
    documented status with a valid body."""
    body = answer(spec, client, name, EXAMPLES[name])
    check_actions(spec, client, name, body)
    return body


def compose(spec: dict[str, Any], client: Any, words: str) -> dict[str, Any]:
    """R01's answer to `words` (`WORLD_ANSWERS`), without the release and question the mock
    adds, after it validated as an answer and every action in it answered a documented status
    with a valid body."""
    recipe = WORLD_ANSWERS[words]
    answered: dict[str, dict[str, Any]] = {}

    def first_part(question: str) -> dict[str, Any]:
        answered[question] = answer(spec, client, words, {"question": question})
        (part, *_) = answered[question]["parts"]
        return part

    parts: list[dict[str, Any]] = [
        first_part(question) | {"index": i} for i, question in enumerate(recipe["parts"])
    ]
    if "measure" in recipe:
        other = first_part(recipe["measure"])
        alternative = {
            "relation": "measure",
            "label": _measure_text(other),
            "axis": "measure",
            "dataset": other["dataset"],
        }
        parts[0]["alternatives"] = [alternative, *parts[0].get("alternatives", [])]
    if "alternate" in recipe:
        other = first_part(recipe["alternate"])
        alternative = {
            "relation": "alternate",
            "label": _measure_text(other),
            "sentence": other["sentence"],
            "dataset": other["dataset"],
        }
        parts[0]["alternatives"] = [*parts[0].get("alternatives", []), alternative]
    statuses = {part["status"] for part in parts}
    body = {
        "status": statuses.pop() if len(statuses) == 1 else "mixed",
        "as_of": answered[recipe["parts"][0]]["as_of"],
        "parts": parts,
    }
    if len(parts) == 1 and "sentence" in parts[0]:
        body["sentence"] = parts[0]["sentence"]
    validator = jsonschema.Draft202012Validator(
        {"$ref": "#/components/schemas/Answer", "components": spec["components"]}
    )
    full = {"release": "0" * 64, "question": words, **body}
    if errors := [e.message for e in validator.iter_errors(full)]:
        raise SystemExit(f"{words}: {errors[:3]}")
    check_actions(spec, client, words, body)
    return body


def _measure_text(part: dict[str, Any]) -> str:
    """The words of the measure `part` names in its sentence."""
    return next(t["text"] for t in part["tokens"] if t["kind"] == "measure")


def _offline_app() -> Any:
    # `tests` imports from the repository root, which a script run does not put on the path.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    module, _, attribute = OFFLINE_APP.partition(":")
    return getattr(importlib.import_module(module), attribute)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    # The examples' edits post to route 5, which serves at identity version 2 only. The
    # engine's settings need a graph base, which the offline app never reads.
    os.environ["DFO_V2_IDENTITY"] = "true"
    os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")
    os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
    from fastapi.testclient import TestClient

    spec = yaml.safe_load(SOURCE.read_text())
    unknown = set(EXAMPLES) ^ set(spec["components"]["examples"])
    if unknown:
        print(f"examples without a request, or requests without an example: {sorted(unknown)}")
        return 2
    needed = [ANSWER] + [
        (action["method"], action["href"])
        for example in spec["components"]["examples"].values()
        for _, action in actions(example["value"])
    ]
    with _offline_app()() as app:
        if missing := missing_routes(spec, mounted(app), needed):
            print(f"not mounted on this tree: {', '.join(sorted(missing))}")
            return 2
        with TestClient(app) as client:
            answered = {name: answer_and_check(spec, client, name) for name in EXAMPLES}
            composed = {words: compose(spec, client, words) for words in WORLD_ANSWERS}
            bodies = [*answered.values(), *composed.values()]
            entries = world_entries(client, set().union(*map(reached, bodies)))
    differs = [
        n for n, body in answered.items() if spec["components"]["examples"][n]["value"] != body
    ]
    world = json.loads(WORLD.read_text())
    held = {i: world["datasets"].get(i) for i in world.get("answered", [])}
    answers = {entry["match"][0][0]: entry for entry in world["answers"]}
    if set(answers) != set(WORLD_ANSWERS):
        print(f"R01 answers without a recipe, or recipes without an answer: {sorted(answers)}")
        return 2
    if args.check:
        if held != entries or any(answers[w]["answer"] != b for w, b in composed.items()):
            differs.append(WORLD.name)
        if differs:
            print(f"examples that differ from the served answer: {differs}")
            return 1
        return 0
    text = SOURCE.read_text()
    for name in differs:
        text = _replace_value(text, name, answered[name])
    SOURCE.write_text(text)
    for dataset_id in held:
        world["datasets"].pop(dataset_id, None)
    world["datasets"].update(entries)
    world["answered"] = sorted(entries)
    for words, body in composed.items():
        answers[words]["answer"] = body
    WORLD.write_text(json.dumps(world, indent=1, ensure_ascii=False) + "\n")
    print(
        f"wrote {len(differs)} of {len(answered)} examples, {len(composed)} R01 answers and "
        f"{len(entries)} R01 datasets"
    )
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
