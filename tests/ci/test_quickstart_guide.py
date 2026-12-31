"""The published quickstart: its commands post requests the v2 contract takes and read members
its answers have, and its Python script runs as written over the answers it shows."""

import json
import re
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import httpx
import jsonschema
import pytest
import yaml
from referencing import Registry, Resource

_ROOT = Path(__file__).resolve().parents[2]
GUIDE = (_ROOT / "docs" / "guide" / "quickstart.md").read_text(encoding="utf-8")
CSV = (_ROOT / "tests" / "fixtures" / "quickstart_dac2a.csv").read_text(encoding="utf-8")
SPEC: dict[str, Any] = yaml.safe_load(
    (_ROOT / "contract" / "v2" / "openapi.yaml").read_text(encoding="utf-8")
)
_REGISTRY = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
_BLOCKS = re.findall(r"^```(\w+)[^\n]*\n(.*?)^```$", GUIDE, re.M | re.S)
BASH = "\n".join(text for kind, text in _BLOCKS if kind == "bash")
(SCRIPT,) = [text for kind, text in _BLOCKS if kind == "python"]
SHOWN, SHOWN_VERSION = [json.loads(text) for kind, text in _BLOCKS if kind == "json"]
ANSWER = "/v2/search/resolve"
VERSIONS = "/v2/datasets/{id}/versions"


def _is_valid(instance: object, ref: str) -> bool:
    schema = {"$ref": f"urn:dfo{ref}"}
    return jsonschema.Draft202012Validator(schema, registry=_REGISTRY).is_valid(instance)


def _posted(url: str, body: object) -> str:
    """The contract path a post to `url` reaches, once its query and `body` are ones the
    operation takes."""
    path, _, query = url.partition("?")
    (template,) = [
        each for each in SPEC["paths"] if re.fullmatch(re.sub(r"\{\w+\}", "[^/]+", each), path)
    ]
    operation = SPEC["paths"][template]["post"]
    taken = {each["name"]: each["schema"] for each in operation["parameters"] if "name" in each}
    for name, value in parse_qsl(query):
        assert value in taken[name]["enum"], url
    schema = operation["requestBody"]["content"]["application/json"]["schema"]
    assert _is_valid(body, schema["$ref"]), (url, body)
    return template


def _members(name: str) -> set[str]:
    schema = SPEC["components"]["schemas"][name]
    found = set(schema.get("properties", {}))
    for each in schema.get("allOf", ()):
        if "$ref" in each:
            found |= _members(each["$ref"].rsplit("/", 1)[-1])
    return found


def test_the_commands_post_requests_the_contract_takes() -> None:
    dataset = SHOWN["parts"][0]["dataset"]
    requests = re.findall(r"""curl [^"]*"\$DFO_API(/[^"]*)".*?-d '([^']*)'""", BASH, re.S)
    assert len(requests) == BASH.count("curl ")
    reached = [
        _posted(url.replace("$dataset", dataset), json.loads(body)) for url, body in requests
    ]
    assert reached == [ANSWER, VERSIONS, VERSIONS]
    # `-L` follows the redirect of a request with a format.
    assert "303" in SPEC["paths"][VERSIONS]["post"]["responses"]


def test_the_answer_shown_and_the_members_read_are_the_contracts() -> None:
    (part,) = SHOWN["parts"]
    shown = {
        "index": 0,
        "status": part["status"],
        "sentence": part["sentence"],
        "dataset": {"id": part["dataset"], "href": f"/v2/datasets/{part['dataset']}"},
    }
    assert _is_valid(shown, "#/components/schemas/PartDefinite")
    assert SHOWN["status"] == "definite"
    (read,) = re.findall(r"jq '\{([\w, ]+)\}' version\.json", BASH)
    assert set(read.split(", ")) == set(SHOWN_VERSION)
    assert set(SHOWN_VERSION) <= _members("VersionFacts")


def test_the_script_runs_as_written(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The version is built on the second request, as for a large dataset."""
    (part,) = SHOWN["parts"]
    answer = {**SHOWN, "parts": [{**part, "dataset": {"id": part["dataset"]}}]}
    csv = httpx.Response(200, text=CSV, headers={"Content-Type": "text/csv"})
    versions = iter([httpx.Response(202, json={}, headers={"Retry-After": "0"}), csv])

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        reached = _posted(request.url.raw_path.decode(), json.loads(request.content))
        return httpx.Response(200, json=answer) if reached == ANSWER else next(versions)

    monkeypatch.setenv("DFO_API", "https://api.example")
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(httpx, "Client", partial(httpx.Client, transport=transport))

    exec(compile(SCRIPT, "quickstart.py", "exec"), {"__name__": "__main__"})

    assert capsys.readouterr().out.splitlines() == [
        part["sentence"],
        "2022 301250000.0 Current US dollars",
    ]
    assert next(versions, None) is None
