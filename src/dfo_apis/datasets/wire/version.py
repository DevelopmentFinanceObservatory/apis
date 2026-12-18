"""`dset_` plus 16 SHA-256 hex digits over canonical JSON. This token is
stored in durable version records, so it has no environment override.

The hash covers four inputs:

1. The capability document, excluding `capability_version` (self-reference),
   `build` (redeploys can change it without changing behaviour), and the
   content-derived `dfo_data_tools.indexes.code_index`, `decode_code_systems`, `summable_axes`, and
   `groupby_level_axes`.
   Every other field, including caps, liveness flags, and sync budgets,
   affects the token.
2. Rendered refusal bodies for every code. The first exemplar fills every
   optional field, so rendering and catalogue wording changes are detected.
3. The schema-endpoint payload, with `description` and `title` annotations
   removed from each schema by `strip_schema_annotations`. Field names, types,
   `enum`, `const` and `default` values affect the token; annotation prose
   does not.
4. The warning catalogue, sorted by code, including each title, detail,
   and severity.

Each input is injectable for perturbation tests. Behaviour changes outside
these published inputs do not affect the token.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.schema import build_schema_document
from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE
from dfo_data_tools.indexes.code_index.model.types import CodeSystemDeclaration, IndexStamp
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.web.version import refusal_body_exemplars
from dfo_data_tools.platform.wire.codes import CodeCatalogue
from dfo_data_tools.platform.wire.schema_annotations import strip_schema_annotations

# Exclude the self-referential token and deployment build from the hash.
EXEMPLAR_CAPABILITY_VERSION = "dset_exemplar_placeholder"
EXEMPLAR_BUILD = "dset-exemplar-build-placeholder"

# The capability document does not include the website origin, so the import-time build
# supplies a placeholder and the module loads without `DFO_PUBLIC_SITE_URL`.
_EXEMPLAR_SITE = PublicSiteSettings(public_site_url="https://exemplar.invalid")

# Index-derived fields are pinned before hashing. `summability_declarations_live` stays
# in the payload because it reports live behaviour, not index content.
EXEMPLAR_CODE_INDEX_STAMP = IndexStamp(
    graph_endpoint="",
    code_counts={},
    statvar_shape_counts={},
    content_hash="",
)
EXEMPLAR_CODE_SYSTEM_DECLARATIONS: dict[str, CodeSystemDeclaration] = {}
_EXEMPLAR_CODE_INDEX: dict[str, object] = {
    "content_hash": "dset-exemplar-code-index-placeholder",
    "exported_at": "",
    "code_counts": {},
}
_EXEMPLAR_DECODE_CODE_SYSTEMS: list[str] = []
_EXEMPLAR_SUMMABLE_AXES: list[str] = []
_EXEMPLAR_GROUPBY_LEVEL_AXES: list[str] = []


def _pin_deployment_identity_fields(document: Mapping[str, object]) -> dict[str, object]:
    pinned = dict(document)
    pinned["capability_version"] = EXEMPLAR_CAPABILITY_VERSION
    pinned["build"] = EXEMPLAR_BUILD
    pinned["code_index"] = _EXEMPLAR_CODE_INDEX
    pinned["decode_code_systems"] = _EXEMPLAR_DECODE_CODE_SYSTEMS
    pinned["summable_axes"] = _EXEMPLAR_SUMMABLE_AXES
    pinned["groupby_level_axes"] = _EXEMPLAR_GROUPBY_LEVEL_AXES
    return pinned


def compute_datasets_capability_version(
    *,
    capability_document: Mapping[str, object] | None = None,
    code_catalogue: CodeCatalogue = DATASETS_CODE_CATALOGUE,
    schema_document: Mapping[str, object] | None = None,
    warning_catalogue: Mapping[str, tuple[str, str, str]] = DATASETS_WARNING_CATALOGUE,
) -> str:
    """Deterministic `capability_version` token for this surface
    responses: a short content hash over every input named in this module's
    docstring.
    """
    if capability_document is None:
        capability_document = build_capabilities(
            capability_version=EXEMPLAR_CAPABILITY_VERSION,
            build=EXEMPLAR_BUILD,
            code_index_stamp=EXEMPLAR_CODE_INDEX_STAMP,
            exported_at="",
            declarations=EXEMPLAR_CODE_SYSTEM_DECLARATIONS,
            settings=DatasetsBuildSettings(site=_EXEMPLAR_SITE),
        ).model_dump(mode="json")
    if schema_document is None:
        schema_document = build_schema_document()

    payload = {
        "capability_document": _pin_deployment_identity_fields(capability_document),
        "refusal_body_exemplars": refusal_body_exemplars(
            code_catalogue, capability_version=EXEMPLAR_CAPABILITY_VERSION, status=422
        ),
        "schema_document": {
            name: strip_schema_annotations(entry) for name, entry in schema_document.items()
        },
        "warning_catalogue": {
            code: list(entry) for code, entry in sorted(warning_catalogue.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"dset_{digest}"


# This surface's `capability_version`, stamped on every datasets_api
# response (see `dfo_data_tools.platform.web.app.create_app`'s per-surface envelope).
DATASETS_CAPABILITY_VERSION: str = compute_datasets_capability_version()
