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

import contextvars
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
from dfo_data_tools.platform.telemetry.trace import set_trace_id
from dfo_data_tools.platform.wire.codes import CodeCatalogue
from dfo_data_tools.platform.wire.problem import Alternative, Envelope, ProblemIssue
from dfo_data_tools.platform.wire.schema_annotations import strip_schema_annotations

# Exclude the self-referential token and deployment build from the hash.
_EXEMPLAR_CAPABILITY_VERSION = "dset_exemplar_placeholder"
_EXEMPLAR_BUILD = "dset-exemplar-build-placeholder"

# The capability document does not include the website origin, so the import-time build
# supplies a placeholder and the module loads without `DFO_PUBLIC_SITE_URL`.
_EXEMPLAR_SITE = PublicSiteSettings(public_site_url="https://exemplar.invalid")

# Index-derived fields are pinned before hashing. `summability_declarations_live` stays
# in the payload because it reports live behaviour, not index content.
_EXEMPLAR_CODE_INDEX_STAMP = IndexStamp(
    graph_endpoint="",
    code_counts={},
    statvar_shape_counts={},
    content_hash="",
)
_EXEMPLAR_CODE_SYSTEM_DECLARATIONS: dict[str, CodeSystemDeclaration] = {}
_EXEMPLAR_CODE_INDEX: dict[str, object] = {
    "content_hash": "dset-exemplar-code-index-placeholder",
    "exported_at": "",
    "code_counts": {},
}
_EXEMPLAR_DECODE_CODE_SYSTEMS: list[str] = []
_EXEMPLAR_SUMMABLE_AXES: list[str] = []
_EXEMPLAR_GROUPBY_LEVEL_AXES: list[str] = []

# Fix the trace id so refusal-body exemplars hash deterministically.
_EXEMPLAR_TRACE_ID = "0" * 32


def _pin_deployment_identity_fields(document: Mapping[str, object]) -> dict[str, object]:
    pinned = dict(document)
    pinned["capability_version"] = _EXEMPLAR_CAPABILITY_VERSION
    pinned["build"] = _EXEMPLAR_BUILD
    pinned["code_index"] = _EXEMPLAR_CODE_INDEX
    pinned["decode_code_systems"] = _EXEMPLAR_DECODE_CODE_SYSTEMS
    pinned["summable_axes"] = _EXEMPLAR_SUMMABLE_AXES
    pinned["groupby_level_axes"] = _EXEMPLAR_GROUPBY_LEVEL_AXES
    return pinned


def _render_body_exemplars(catalogue: CodeCatalogue) -> dict[str, dict[str, object]]:
    """Render one refusal body per code in sorted order. The first fills every optional
    field so omitted fields affect the hash. Run in a fresh context with the fixed trace id
    to keep the output deterministic.
    """
    set_trace_id(_EXEMPLAR_TRACE_ID)
    envelope = Envelope(catalogue=catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    sorted_codes = sorted(catalogue)
    exemplars: dict[str, dict[str, object]] = {}
    for index, code in enumerate(sorted_codes):
        if index == 0:
            problem = envelope.details(
                status=422,
                code=code,
                detail="exemplar detail",
                pointer="/exemplar/pointer",
                alternatives=[Alternative(ref="exemplar-ref", label="exemplar-label")],
                truncated=True,
                issues=[
                    ProblemIssue(
                        pointer="/exemplar/issue-pointer",
                        member="exemplar-member",
                        axis="exemplar-axis",
                        alternatives=[Alternative(ref="issue-ref", label="issue-label")],
                        truncated=False,
                        code=code,
                        detail="exemplar issue detail",
                    )
                ],
                retryable=True,
            )
        else:
            problem = envelope.details(status=422, code=code, retryable=False)
        exemplars[code] = problem.to_json()
    return exemplars


def _compute_datasets_capability_version(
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
            capability_version=_EXEMPLAR_CAPABILITY_VERSION,
            build=_EXEMPLAR_BUILD,
            code_index_stamp=_EXEMPLAR_CODE_INDEX_STAMP,
            exported_at="",
            declarations=_EXEMPLAR_CODE_SYSTEM_DECLARATIONS,
            settings=DatasetsBuildSettings(site=_EXEMPLAR_SITE),
        ).model_dump(mode="json")
    if schema_document is None:
        schema_document = build_schema_document()

    payload = {
        "capability_document": _pin_deployment_identity_fields(capability_document),
        "refusal_body_exemplars": contextvars.copy_context().run(
            _render_body_exemplars, code_catalogue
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
DATASETS_CAPABILITY_VERSION: str = _compute_datasets_capability_version()
