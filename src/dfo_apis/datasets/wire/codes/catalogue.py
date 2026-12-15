"""Merge the Datasets refusal codes by door family.

`request_invalid`, `unsupported_schema_version`, `service_unavailable`, and `code_not_found` use
platform entries. Redeclaring them would raise `CodeCollision` in `merge_catalogues`.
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

# Include platform codes handled by this surface's classifiers.
CODE_CATALOG: dict[str, tuple[str, str]] = merge_catalogues(
    PLATFORM_CODE_CATALOGUE, DATASETS_CODE_CATALOGUE
)

# Platform codes this surface returns for request, upstream, capacity, timeout, store, lookup,
# facet, role, capability, and upstream-version refusals.
# `recipe_not_declared` and `rate_coverage_gap` are raised by `dfo_data_tools.materialise.rates.recipes` during
# currency conversion and classified by the mint doors (`doors/conversion_errors.py`).
# `refresh_not_permitted` is the frame refresh door's caller refusal, which the Presentation
# render routes serve too. `verify_not_permitted` is the caller refusal of the analysis route's
# `verify` mode, which the Presentation share sample serves too. `allowance_exhausted` is the pin door's refusal of an open caller
# that has spent its daily pin limit, and the exports door's too. `not_found` is the export
# link's refusal of an unknown export id. Registry-binding tests use this served-code set.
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
        "refresh_not_permitted",
        "verify_not_permitted",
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
