"""Merge the Datasets refusal codes by door family.

A code that has a platform entry is not redeclared, since `merge_catalogues` would raise
`CodeCollision`.
"""

from __future__ import annotations

from dfo_apis.datasets.wire.codes.analysis import ANALYSIS_DOOR_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.core import CORE_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.exports import EXPORTS_DOOR_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.materialise import MATERIALISE_DOOR_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.publish import PUBLISH_DOOR_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.refresh import REFRESH_DOOR_CODE_CATALOGUE
from dfo_apis.datasets.wire.codes.snapshot import SNAPSHOT_DOOR_CODE_CATALOGUE
from dfo_data_tools.platform.wire.codes import PLATFORM_CODE_CATALOGUE, merge_catalogues

DATASETS_CODE_CATALOGUE: dict[str, tuple[str, str]] = merge_catalogues(
    CORE_CODE_CATALOGUE,
    MATERIALISE_DOOR_CODE_CATALOGUE,
    SNAPSHOT_DOOR_CODE_CATALOGUE,
    PUBLISH_DOOR_CODE_CATALOGUE,
    REFRESH_DOOR_CODE_CATALOGUE,
    ANALYSIS_DOOR_CODE_CATALOGUE,
    EXPORTS_DOOR_CODE_CATALOGUE,
)

CODE_CATALOG: dict[str, tuple[str, str]] = merge_catalogues(
    PLATFORM_CODE_CATALOGUE, DATASETS_CODE_CATALOGUE
)

# Platform codes this surface returns. Registry-binding tests use this set.
SHARED_PLATFORM_CODES: frozenset[str] = frozenset(
    {
        "request_invalid",
        "unsupported_schema_version",
        "upstream_error",
        "service_unavailable",
        "timeout",
        "internal_error",
        "facet_not_available",
        "facet_binding_unsupported",
        "invalid_role_ref",
        "role_incompatible",
        "role_signature_incompatible",
        "recipe_not_declared",
        "rate_coverage_gap",
        "capability_unavailable",
        "upstream_version_changed",
        "allowance_exhausted",
        "not_found",
    }
)
if not frozenset(PLATFORM_CODE_CATALOGUE) >= SHARED_PLATFORM_CODES:
    raise AssertionError(
        f"SHARED_PLATFORM_CODES names code(s) "
        f"{sorted(SHARED_PLATFORM_CODES - frozenset(PLATFORM_CODE_CATALOGUE))} absent from "
        "PLATFORM_CODE_CATALOGUE"
    )
