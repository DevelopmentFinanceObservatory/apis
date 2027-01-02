"""The `capability_version` token, a content hash of the published capabilities, refusals and
warnings.

Durable version records store it, so it has no environment override.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.wire.capabilities import build_capabilities
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE
from dfo_data_tools.indexes.code_index.model.types import CodeSystemDeclaration, IndexStamp
from dfo_data_tools.platform.runtime.config import PublicSiteSettings
from dfo_data_tools.platform.web.version import refusal_body_exemplars
from dfo_data_tools.platform.wire.codes import CodeCatalogue

EXEMPLAR_CAPABILITY_VERSION = "dset_exemplar_placeholder"
EXEMPLAR_BUILD = "dset-exemplar-build-placeholder"

# A placeholder, so that the module loads without `DFO_PUBLIC_SITE_URL`.
_EXEMPLAR_SITE = PublicSiteSettings(public_site_url="https://exemplar.invalid")

# `summability_declarations_live` stays in the payload because it reports behaviour, not index
# content.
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
    warning_catalogue: Mapping[str, tuple[str, str, str]] = DATASETS_WARNING_CATALOGUE,
) -> str:
    if capability_document is None:
        capability_document = build_capabilities(
            capability_version=EXEMPLAR_CAPABILITY_VERSION,
            build=EXEMPLAR_BUILD,
            code_index_stamp=EXEMPLAR_CODE_INDEX_STAMP,
            exported_at="",
            declarations=EXEMPLAR_CODE_SYSTEM_DECLARATIONS,
            settings=DatasetsBuildSettings(site=_EXEMPLAR_SITE),
        ).model_dump(mode="json")

    payload = {
        "capability_document": _pin_deployment_identity_fields(capability_document),
        "refusal_body_exemplars": refusal_body_exemplars(
            code_catalogue, capability_version=EXEMPLAR_CAPABILITY_VERSION, status=422
        ),
        "warning_catalogue": {
            code: list(entry) for code, entry in sorted(warning_catalogue.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"dset_{digest}"


DATASETS_CAPABILITY_VERSION: str = compute_datasets_capability_version()
