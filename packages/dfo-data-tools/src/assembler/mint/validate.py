"""Validates minted components and envelopes against catalogue JSON Schemas.

A refusal points into the envelope a write would serve, so a pointer rooted at the component
(`/component/title`) or the envelope (`/description/gaps`) says the minted output failed, and
only a pointer into the intent (`/title`) says the caller's intent did.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import jsonschema

from assembler.catalogue import CatalogueRelease
from assembler.errors import SchemaInvalid, pointer_from_path

COMPONENT_PATH: Final[tuple[str, ...]] = ("component",)
"""The path of a minted component in the envelope, which roots every pointer into it."""


def component_registry(release: CatalogueRelease):
    """Resolves the envelope's `$ref`s by `$id`, to the member schemas and the release's
    referenced schemas."""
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


def _validate(
    *,
    schema: Mapping[str, object],
    instance: Mapping[str, object],
    at: tuple[str, ...],
    legal_fields: tuple[str, ...],
    registry: object | None = None,
) -> None:
    """Validates minted output. `at` is the path of `instance` in the envelope: `("component",)`
    for a minted component, `()` for the envelope itself. A failure's pointer is the failing
    member's path from the envelope's root, so it never reads as a pointer into the intent.
    Failures carry schema field names because the payload has no submitted-intent field for a
    precise pointer."""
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
