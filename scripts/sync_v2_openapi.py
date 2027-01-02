"""Write `src/dfo_apis/v2/openapi.json` from `contract/v2/openapi.yaml`, since the runtime image
installs only the wheel. Run after every edit to the YAML:

    .venv/bin/python scripts/sync_v2_openapi.py

A YAML flow mapping with an unquoted comma in its text splits into a bogus member, which `faults`
refuses.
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
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "dependentSchemas"})
_DATA = frozenset(
    {"enum", "const", "default", "examples", "example", "required", "dependentRequired"}
    | {"discriminator", "xml", "externalDocs"}
)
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
_TEXT = frozenset({"$ref", "$id", "$comment", "title", "description", "pattern", "format"})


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
    return list(_faults(document, ""))


def render(source: str) -> str:
    """Raises:
    ValueError: the document has `faults`.
    """
    document = yaml.safe_load(source)
    if found := faults(document):
        raise ValueError("the v2 contract has malformed members:\n" + "\n".join(found))
    return json.dumps(document, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    PACKAGED.write_text(render(SOURCE.read_text(encoding="utf-8")), encoding="utf-8")
