"""Strip `description` and `title` from a JSON Schema so that rewording them leaves capability
tokens alone.
"""

from __future__ import annotations

_ANNOTATION_KEYWORDS = frozenset({"description", "title"})

# Their names are wire field names, so a field called `title` stays in the hash.
_NAMED_SUBSCHEMA_KEYWORDS = frozenset({"properties", "patternProperties", "$defs", "definitions"})

# Their values are data and are hashed verbatim.
_LITERAL_KEYWORDS = frozenset({"enum", "const", "default", "examples", "discriminator"})


def strip_schema_annotations(schema: object) -> object:
    if isinstance(schema, list):
        return [strip_schema_annotations(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    stripped: dict[object, object] = {}
    for keyword, value in schema.items():
        if keyword in _ANNOTATION_KEYWORDS:
            continue
        if keyword in _LITERAL_KEYWORDS:
            stripped[keyword] = value
        elif keyword in _NAMED_SUBSCHEMA_KEYWORDS and isinstance(value, dict):
            stripped[keyword] = {
                name: strip_schema_annotations(subschema) for name, subschema in value.items()
            }
        else:
            stripped[keyword] = strip_schema_annotations(value)
    return stripped
