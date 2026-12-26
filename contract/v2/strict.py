"""Write `openapi.strict.json`, the closed form of `openapi.yaml` that the service's own tests
validate against.

`openapi.yaml` leaves every schema reachable only from a response open, so a client reads a
new member or value unchanged. The strict form closes them again:

- each object schema (`type: object`, or one built with `allOf`) with `properties` takes `additionalProperties: false`, or
  `unevaluatedProperties: false` where it also has `allOf`, so the members its parts state
  count as known;
- a schema that another schema extends through `allOf` is closed where a response names it,
  and each extension's `allOf` names its open form, `<name>Extensible`, instead, since closing
  it there would refuse what the extension adds; the open form's properties are closed,
  except each one an extension declares again with members of its own, or a list with entries
  of its own, which the extension closes with what it adds;
- a condition (`if`, `then`, `else`, `not`, `contains`) stays as written;
- an open string, `anyOf: [<closed form>, {type: string}]`, becomes its closed form.

Writing and `--check` both refuse an operation whose `x-cache-class` is neither a class name
nor a list of rules, each with exactly `class` and `when` as text, so a YAML flow mapping
whose unquoted `when` holds a comma cannot add keys with null values unseen.

    python contract/v2/strict.py          # write
    python contract/v2/strict.py --check  # fail if the file is stale
"""

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "openapi.yaml"
OUTPUT = HERE / "openapi.strict.json"
PREFIX = "#/components/schemas/"
EXTENSIBLE = "Extensible"
_CONDITIONS = frozenset({"if", "then", "else", "not", "contains"})
_SCHEMA = frozenset({"items", "additionalProperties", "unevaluatedItems", "propertyNames"})
_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_MAPS = frozenset({"properties", "patternProperties", "$defs", "dependentSchemas"})


def _refs(value: object) -> set[str]:
    if isinstance(value, dict):
        found = {value["$ref"]} if isinstance(value.get("$ref"), str) else set()
        mapping = value.get("mapping")
        if isinstance(mapping, dict):
            found |= set(mapping.values())
        return found | {r for k, v in value.items() if k != "$ref" for r in _refs(v)}
    if isinstance(value, list):
        return {r for item in value for r in _refs(item)}
    return set()


def _names(refs: set[str]) -> set[str]:
    return {r.removeprefix(PREFIX).split("/")[0] for r in refs if r.startswith(PREFIX)}


def _closure(schemas: dict[str, Any], roots: set[str]) -> set[str]:
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        name = pending.pop()
        if name not in seen:
            seen.add(name)
            pending += _names(_refs(schemas[name]))
    return seen


def response_only(document: dict[str, Any]) -> set[str]:
    """The component schemas reachable from a response and from no request."""
    schemas = document["components"]["schemas"]
    parameters = document["components"].get("parameters", {})
    requests: set[str] = set()
    responses: set[str] = set()
    for methods in document["paths"].values():
        for operation in methods.values():
            if not isinstance(operation, dict):
                continue
            for parameter in operation.get("parameters", []):
                requests |= _names(_refs(parameter))
            requests |= _names(_refs(operation.get("requestBody", {})))
            for key in ("responses", "x-sse-events", "x-mcp-structured-content"):
                responses |= _names(_refs(operation.get(key, {})))
    requests |= _names(_refs(parameters))
    responses |= _names(_refs(document["components"].get("responses", {})))
    responses |= _names(_refs(document["components"].get("headers", {})))
    return _closure(schemas, responses) - _closure(schemas, requests)


def _members(schema: object) -> set[str]:
    properties = schema.get("properties") if isinstance(schema, dict) else None
    return set(properties) if isinstance(properties, dict) else set()


def _adds(schema: object, base: object) -> bool:
    """Whether `schema`, which declares the property `base` again, has members or, for a list,
    entries that `base` lacks."""
    entries = [
        _refs(each.get("items")) if isinstance(each, dict) else set() for each in (schema, base)
    ]
    return bool(_members(schema) - _members(base) or entries[0] - entries[1])


def _extended(schemas: dict[str, Any]) -> dict[str, set[str]]:
    """The component schemas another schema names as an `allOf` member, each with the
    properties an extension declares again with more (`_adds`), such as a `payload` that adds
    a `chart`."""
    found: dict[str, set[str]] = {}

    def walk(value: object) -> None:
        if isinstance(value, dict):
            members = value.get("allOf") if isinstance(value.get("allOf"), list) else []
            properties = value.get("properties")
            redeclared = properties if isinstance(properties, dict) else {}
            for item in members:
                if isinstance(item, dict) and isinstance(item.get("$ref"), str):
                    for name in _names({item["$ref"]}):
                        base = schemas[name].get("properties") or {}
                        found.setdefault(name, set()).update(
                            member
                            for member, schema in redeclared.items()
                            if member in base and _adds(schema, base[member])
                        )
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(schemas)
    return found


def _is_open_string(schema: dict[str, Any]) -> bool:
    options = schema.get("anyOf")
    return (
        isinstance(options, list)
        and len(options) == 2
        and options[1] == {"type": "string"}
        and isinstance(options[0], dict)
    )


def _close(schema: object) -> object:
    if not isinstance(schema, dict):
        return schema
    if _is_open_string(schema):
        rest = {k: v for k, v in schema.items() if k != "anyOf"}
        return {**schema["anyOf"][0], **rest}
    closed: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _CONDITIONS:
            closed[key] = value
        elif key == "allOf" and isinstance(value, list):
            # An inline allOf member is extended by its siblings: leave it open.
            closed[key] = [item if "properties" in item else _close(item) for item in value]
        elif key in _LISTS and isinstance(value, list):
            closed[key] = [_close(item) for item in value]
        elif key in _MAPS and isinstance(value, dict):
            closed[key] = {name: _close(item) for name, item in value.items()}
        elif key in _SCHEMA:
            closed[key] = _close(value)
        else:
            closed[key] = value
    if (
        isinstance(closed.get("properties"), dict)
        and (closed.get("type") == "object" or "allOf" in closed)
        and "additionalProperties" not in closed
        and "unevaluatedProperties" not in closed
        and "patternProperties" not in closed
    ):
        closed["unevaluatedProperties" if "allOf" in closed else "additionalProperties"] = False
    return closed


CACHE_CLASSES = frozenset({"stored", "short", "no-store"})
CACHE_RULE_KEYS = frozenset({"class", "when"})


def cache_rule_faults(document: dict[str, Any]) -> list[str]:
    """Each operation whose `x-cache-class` is not a class name or a list of rules with
    exactly the keys `CACHE_RULE_KEYS`, a class from `CACHE_CLASSES` and a text `when`."""
    faults = []
    for path, methods in document["paths"].items():
        for method, operation in methods.items():
            if not isinstance(operation, dict) or "x-cache-class" not in operation:
                continue
            where = f"{method.upper()} {path}"
            rules = operation["x-cache-class"]
            if isinstance(rules, str):
                if rules not in CACHE_CLASSES:
                    faults.append(f"{where}: cache class {rules!r}")
                continue
            if not isinstance(rules, list) or not rules:
                faults.append(f"{where}: x-cache-class is {rules!r}")
                continue
            for rule in rules:
                if not isinstance(rule, dict) or set(rule) != CACHE_RULE_KEYS:
                    keys = sorted(rule) if isinstance(rule, dict) else rule
                    faults.append(f"{where}: cache rule keys {keys}")
                elif rule["class"] not in CACHE_CLASSES or not isinstance(rule["when"], str):
                    faults.append(f"{where}: cache rule {rule}")
    return faults


def _extend_open(value: object, names: set[str]) -> object:
    """`value` with each `allOf` member that names one of `names` naming its open form."""
    if isinstance(value, list):
        return [_extend_open(item, names) for item in value]
    if not isinstance(value, dict):
        return value
    found = {key: _extend_open(item, names) for key, item in value.items()}
    if isinstance(found.get("allOf"), list):
        found["allOf"] = [
            {**item, "$ref": f"{item['$ref']}{EXTENSIBLE}"}
            if isinstance(item, dict) and item.get("$ref", "").removeprefix(PREFIX) in names
            else item
            for item in found["allOf"]
        ]
    return found


def _open_refs(value: object, names: set[str]) -> object:
    """`value` with each reference to one of `names` naming its open form."""
    if isinstance(value, list):
        return [_open_refs(item, names) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: f"{item}{EXTENSIBLE}"
        if key == "$ref" and item.removeprefix(PREFIX) in names
        else _open_refs(item, names)
        for key, item in value.items()
    }


def render(source: str) -> str:
    """The text of `openapi.strict.json` for the YAML contract `source`."""
    document = yaml.safe_load(source)
    if faults := cache_rule_faults(document):
        raise SystemExit("x-cache-class: " + "; ".join(faults))
    strict = copy.deepcopy(document)
    schemas = strict["components"]["schemas"]
    extended = _extended(schemas)
    for name in sorted(response_only(document) - extended.keys()):
        schemas[name] = _close(schemas[name])
    bases = response_only(document) & extended.keys()
    for name in sorted(bases):
        if f"{name}{EXTENSIBLE}" in schemas:
            raise SystemExit(f"{name}{EXTENSIBLE} is already a schema name")
        schema = schemas[name]
        schemas[f"{name}{EXTENSIBLE}"] = {
            key: {
                n: _open_refs(v, bases) if n in extended[name] else _close(v)
                for n, v in value.items()
            }
            if key == "properties"
            else value
            for key, value in schema.items()
        }
        schemas[name] = _close(schema)
    strict = _extend_open(strict, bases)
    return json.dumps(strict, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    text = render(SOURCE.read_text(encoding="utf-8"))
    if parser.parse_args().check:
        if OUTPUT.read_text(encoding="utf-8") != text:
            raise SystemExit("Regenerate openapi.strict.json with strict.py")
    else:
        OUTPUT.write_text(text, encoding="utf-8")
