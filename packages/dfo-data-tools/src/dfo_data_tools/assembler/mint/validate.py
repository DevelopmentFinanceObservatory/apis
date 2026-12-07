"""Validates minted components and envelopes against catalogue JSON Schemas.

A refusal points into the envelope a write or render mints, from the envelope's root. A
pointer with a segment below `/component`, `/description` or `/provenance`
(`/component/title/text`) names a member of minted output, since intent validation refuses an
unknown intent key at the key itself. A bare `/component`, `/description` or `/provenance`, an
envelope scalar such as `/revision`, or `/` (the envelope's root, for a missing or extra
envelope field) can come from either the intent or the minted envelope.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

import jsonschema

from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.core.errors import SchemaInvalid, pointer_from_path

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
    member's path from the envelope's root, `/` for a failure at that root. Failures include the
    schema's field names as `legal_fields` because the payload has no submitted-intent field
    for a precise pointer."""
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
