"""The v2 contract leaves response schemas open, keeps request schemas closed, and publishes
the closed form of its responses as `contract/v2/openapi.strict.json`."""

import importlib.util
import json
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

_V2 = Path(__file__).resolve().parents[2] / "contract" / "v2"
_spec = importlib.util.spec_from_file_location("strict", _V2 / "strict.py")
strict: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(strict)

SOURCE = (_V2 / "openapi.yaml").read_text(encoding="utf-8")
DOCUMENT: dict[str, Any] = yaml.safe_load(SOURCE)
SCHEMAS: dict[str, Any] = DOCUMENT["components"]["schemas"]
_CLOSING = ("additionalProperties", "unevaluatedProperties")


def _closures(value: object, pointer: str) -> Iterator[str]:
    """The pointer of each `additionalProperties: false` or `unevaluatedProperties: false`
    under `value`."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _CLOSING and item is False:
                yield f"{pointer}/{key}"
            else:
                yield from _closures(item, f"{pointer}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _closures(item, f"{pointer}/{index}")


def test_a_schema_only_responses_reach_is_open() -> None:
    closed = [
        found
        for name in sorted(strict.response_only(DOCUMENT))
        for found in _closures(SCHEMAS[name], name)
    ]
    assert closed == []


def _is_closed(schema: dict[str, Any]) -> bool:
    branches = schema.get("oneOf")
    if branches:
        return all(
            _is_closed(SCHEMAS[b["$ref"].split("/")[-1]] if "$ref" in b else b) for b in branches
        )
    return any(schema.get(key) is False for key in _CLOSING)


@pytest.mark.parametrize(
    "name",
    [
        "AnswerRequest",
        "AnswerPartRequest",
        "DatasetCreateRequest",
        "Edit",
        "VersionRequest",
        "ComponentCreateRequest",
        "ComponentPatch",
        "ComponentSourceRequest",
    ],
)
def test_a_request_schema_refuses_unknown_members(name: str) -> None:
    assert _is_closed(SCHEMAS[name])


def test_the_strict_document_is_the_closed_form_of_the_contract() -> None:
    """Run `python contract/v2/strict.py` after editing `contract/v2/openapi.yaml`."""
    assert (_V2 / "openapi.strict.json").read_text(encoding="utf-8") == strict.render(SOURCE)


def test_the_strict_document_closes_responses_and_their_open_strings() -> None:
    schemas = json.loads(strict.render(SOURCE))["components"]["schemas"]
    assert schemas["Answer"]["unevaluatedProperties"] is False
    assert schemas["PartDefinite"]["additionalProperties"] is False
    assert schemas["Answer"]["properties"]["status"]["enum"][0] == "definite"
    assert "anyOf" not in schemas["NodeKind"]
    assert "additionalProperties" not in schemas["VersionFactsBase"]


_EXTENDED = """
paths:
  /drawing:
    get:
      responses:
        "200":
          content:
            application/json:
              schema: {$ref: "#/components/schemas/Drawing"}
components:
  schemas:
    Component:
      type: object
      properties:
        payload:
          type: object
          properties:
            rows: {type: array}
        source:
          type: object
          properties:
            dataset: {type: string}
    Drawing:
      allOf: [{$ref: "#/components/schemas/Component"}]
      properties:
        payload:
          type: object
          properties:
            rows: {type: array}
            chart: {type: object}
        source: {required: [dataset]}
"""


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        ({"payload": {"rows": [], "chart": {}}}, True),
        ({"payload": {"rows": [], "other": {}}}, False),
        ({"source": {"dataset": "ds_a"}}, True),
        ({"source": {"dataset": "ds_a", "other": 1}}, False),
        ({"other": 1}, False),
    ],
    ids=["added-member", "unknown-member", "refined", "refined-unknown", "unknown-top"],
)
def test_an_extension_that_adds_to_a_base_member_closes_it_with_its_own(
    body: dict[str, Any], valid: bool
) -> None:
    """A member the extension declares again with members of its own, as a drawing's
    `payload` adds `chart`, is left open in the base and closed by the extension; one it
    only refines stays closed in the base."""
    document = json.loads(strict.render(_EXTENDED))
    registry = Registry().with_resource("urn:contract", Resource.opaque(document))
    validator = Draft202012Validator(
        {"$ref": "urn:contract#/components/schemas/Drawing"}, registry=registry
    )
    assert validator.is_valid(body) is valid


@pytest.mark.parametrize(
    ("vary", "valid"),
    [("Accept", True), ("Accept, Origin", True), ("Origin, Accept", True), ("Origin", False)],
)
def test_a_vary_header_names_accept_among_others(vary: str, valid: bool) -> None:
    """A deployment's CORS layer adds `Origin` to the `Vary` a citation link sends."""
    schema = DOCUMENT["components"]["headers"]["VaryAccept"]["schema"]
    assert Draft202012Validator(schema).is_valid(vary) is valid
