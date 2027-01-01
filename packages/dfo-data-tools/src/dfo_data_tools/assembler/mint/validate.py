"""Validate minted components and envelopes against catalogue JSON Schemas.

A pointer is from the envelope's root. One below `/component`, `/description` or `/provenance` names
minted output, since intent validation refuses unknown keys itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import jsonschema

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.core.errors import SchemaInvalid, pointer_from_path

COMPONENT_PATH: Final[tuple[str, ...]] = ("component",)


def component_registry(release: CatalogueRelease):
    """Resolves the envelope's `$ref`s by `$id`."""
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    resources = [
        Resource.from_contents(schema, default_specification=DRAFT202012)
        for schema in (
            release.envelope_schema,
            *release.component_schemas.values(),
            *release.referenced_schemas.values(),
        )
    ]
    return Registry().with_resources(
        (resource.id(), resource) for resource in resources if resource.id() is not None
    )


def validate(
    *,
    schema: Mapping[str, object],
    instance: Mapping[str, object],
    at: tuple[str, ...],
    legal_fields: tuple[str, ...],
    registry: object | None = None,
) -> None:
    """Validate minted output. `at` is the path of `instance` in the envelope, `()` for the root."""
    validator = (
        jsonschema.Draft202012Validator(schema, registry=registry)
        if registry is not None
        else jsonschema.Draft202012Validator(schema)
    )
    errors = sorted(validator.iter_errors(instance), key=jsonschema.exceptions.relevance)
    if not errors:
        return
    error = errors[0]
    raise SchemaInvalid(
        pointer=pointer_from_path((*at, *error.absolute_path)),
        detail=f"resolved payload failed structural validation: {error.message}",
        legal_fields=legal_fields,
    )
