"""Build the presentation catalogue from a pinned release."""

from __future__ import annotations

from collections.abc import Mapping

from dfo_apis.presentation.wire.codes import CODE_RETRY_MODE
from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.catalogue.limits import chart_limits


def release_document(
    release: CatalogueRelease, *, retry_modes: Mapping[str, str] = CODE_RETRY_MODE
) -> dict[str, object]:
    """Build the release response from the resolved release, avoiding a second registry call."""
    return {
        "catalog_version": release.catalog_version,
        "schema_version": release.schema_version,
        "member_types": sorted(release.component_schemas),
        "constraint_ids": sorted({spec.constraint_id for spec in release.constraints}),
        "retry_modes": dict(retry_modes),
        "envelope_schema": dict(release.envelope_schema),
        "component_schemas": {
            member: dict(schema) for member, schema in release.component_schemas.items()
        },
        "intent_schemas_tolerant": dict(release.intent_schemas_tolerant),
        "minimal_intents": dict(release.minimal_intents),
        "limits": chart_limits(release),
    }
