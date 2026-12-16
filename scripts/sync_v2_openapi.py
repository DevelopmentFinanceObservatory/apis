"""Write the packaged copy of the v2 contract, `src/dfo_apis/v2/openapi.json`, from
`contract/v2/openapi.yaml`.

The runtime image installs only the wheel, so `GET /v2/openapi.json` reads the contract from
inside the package. Run this after every edit to the YAML document;
`tests/apis/v2/test_service.py` fails while the two differ.

    .venv/bin/python scripts/sync_v2_openapi.py

The document is refused while `faults` finds a schema object member that is no JSON Schema
or OpenAPI keyword and no `x-` extension, a null value outside the data keywords, or a text
keyword that is no string. A YAML flow mapping whose unquoted text holds a comma, such as
`{ type: string, description: The words, as written. }`, splits into such a member.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "contract" / "v2" / "openapi.yaml"
PACKAGED = ROOT / "src" / "dfo_apis" / "v2" / "openapi.json"

_SCHEMA = frozenset(
    {"not", "if", "then", "else", "items", "contains", "additionalProperties"}
    | {"propertyNames", "unevaluatedItems", "unevaluatedProperties", "contentSchema"}
)
"""Keywords whose value is one schema."""
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
"""Keywords whose value is a list of schemas."""
_SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "dependentSchemas"})
"""Keywords whose value maps names to schemas."""
_DATA = frozenset(
    {"enum", "const", "default", "examples", "example", "required", "dependentRequired"}
    | {"discriminator", "xml", "externalDocs"}
)
"""Keywords whose value is data, which may hold nulls and any keys."""
_KEYWORDS = (
    _SCHEMA
    | _SCHEMA_LISTS
    | _SCHEMA_MAPS
    | _DATA
    | {"$schema", "$id", "$ref", "$anchor", "$dynamicRef", "$dynamicAnchor", "$comment"}
    | {"$vocabulary", "type", "multipleOf", "maximum", "exclusiveMaximum", "minimum"}
    | {"exclusiveMinimum", "maxLength", "minLength", "pattern", "maxItems", "minItems"}
    | {"uniqueItems", "maxContains", "minContains", "maxProperties", "minProperties"}
    | {"title", "description", "deprecated", "readOnly", "writeOnly", "format"}
    | {"contentEncoding", "contentMediaType"}
)
"""The JSON Schema 2020-12 and OpenAPI 3.1 keywords a schema object may hold."""
_TEXT = frozenset({"$ref", "$id", "$comment", "title", "description", "pattern", "format"})
"""Keywords whose value is a string."""


def _schema_faults(schema: object, pointer: str) -> Iterator[str]:
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        yield f"{pointer}: not a schema object"
        return
    for key, value in schema.items():
        at = f"{pointer}/{key}"
        if key.startswith("x-") or key in _DATA:
            continue
        if key not in _KEYWORDS:
            yield f"{at}: not a schema keyword"
        elif value is None:
            yield f"{at}: null"
        elif key in _TEXT and not isinstance(value, str):
            yield f"{at}: not a string"
        elif key in _SCHEMA:
            yield from _schema_faults(value, at)
        elif key in _SCHEMA_LISTS:
            for index, item in enumerate(value if isinstance(value, list) else [value]):
                yield from _schema_faults(item, f"{at}/{index}")
        elif key in _SCHEMA_MAPS:
            for name, item in (value if isinstance(value, dict) else {}).items():
                yield from _schema_faults(item, f"{at}/{name}")


def _faults(value: object, pointer: str) -> Iterator[str]:
    """The faults under `value`, an OpenAPI object: each `schema` member and each entry of
    `/components/schemas` is a schema object, and no other member is null."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _faults(item, f"{pointer}/{index}")
        return
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        at = f"{pointer}/{key}"
        if key.startswith("x-") or key in ("example", "examples"):
            continue
        if item is None:
            yield f"{at}: null"
        elif key == "schema":
            yield from _schema_faults(item, at)
        elif key == "schemas" and pointer == "/components" and isinstance(item, dict):
            for name, schema in item.items():
                yield from _schema_faults(schema, f"{at}/{name}")
        else:
            yield from _faults(item, at)


def faults(document: dict[str, Any]) -> list[str]:
    """Each schema object member of `document` that is no keyword or `x-` extension or, for
    a text keyword, no string, and each null outside the data keywords, as
    `<JSON pointer>: <fault>`."""
    return list(_faults(document, ""))


def render(source: str) -> str:
    """The packaged JSON text of the YAML contract `source`.

    Raises:
        ValueError: the document has `faults`.
    """
    document = yaml.safe_load(source)
    if found := faults(document):
        raise ValueError("the v2 contract has malformed members:\n" + "\n".join(found))
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    PACKAGED.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
