"""`compute_presentation_capability_version` returns `pres_` plus 16 SHA-256 hex digits for
the release this surface serves. The hash covers the release document with a fixed
`catalog_version`, strict intent schemas, formatter profile, grammar members, encoding classes,
constraints, rendered refusal exemplars, frame-unavailable and bare-spec outcomes, the status the code registry
gives each code on each `presentation.*` endpoint, the endpoint each route serves, the
replay rule of the render routes, and the `retry_mode` each refusal states, of a request or of
a replayed stored intent (`occurrence_retry_modes`, from `dfo_apis.presentation.wire.refusals.retry_mode_table`). Wording in the release schemas affects the hash.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
from collections.abc import Mapping

from dfo_apis.presentation.doors.release import release_document
from dfo_apis.presentation.wire.codes import (
    CODE_RETRY_MODE,
    PRESENTATION_CODE_CATALOGUE,
    UNCHANGED_RETRY_MODES,
)
from dfo_apis.presentation.wire.refusals import NEWEST_NOT_READY_OUTCOME, retry_mode_table
from dfo_apis.presentation.wire.routes import RENDER_ENDPOINT, ROUTE_ENDPOINTS
from dfo_data_tools.assembler.catalogue import CatalogueRelease
from dfo_data_tools.assembler.core.ports import (
    FRAME_UNAVAILABLE_OUTCOME,
    FrameOutcome,
    FrameUnavailableReason,
)
from dfo_data_tools.platform.telemetry.trace import set_trace_id
from dfo_data_tools.platform.web.doors import RouteKey
from dfo_data_tools.platform.wire.codes import CodeCatalogue, RetryMode, endpoint_statuses
from dfo_data_tools.platform.wire.problem import Alternative, Cause, Envelope, ProblemIssue

__all__ = ["compute_presentation_capability_version"]

PRESENTATION_STATUSES = endpoint_statuses("presentation.")

# Fixed values keep exemplar hashes independent of request context and the computed digest.
_EXEMPLAR_TRACE_ID = "0" * 32
_EXEMPLAR_CAPABILITY_VERSION = "pres_exemplar_placeholder"
_EXEMPLAR_CATALOG_VERSION = "cv_exemplar_placeholder"


def _render_refusal_exemplars(
    code_catalogue: CodeCatalogue, retry_modes: Mapping[str, RetryMode]
) -> dict[str, dict[str, object]]:
    """Render one sorted `ProblemDetails` body per code. The first includes every optional
    field, so removing a field changes the hash. Run in a fresh context with the fixed trace ID
    to keep results deterministic without changing the caller's context.
    """
    set_trace_id(_EXEMPLAR_TRACE_ID)
    envelope = Envelope(catalogue=code_catalogue, capability_version=_EXEMPLAR_CAPABILITY_VERSION)
    sorted_codes = sorted(code_catalogue)
    exemplars: dict[str, dict[str, object]] = {}
    for index, code in enumerate(sorted_codes):
        retryable = retry_modes[code] != "do_not_retry"
        if index == 0:
            problem = envelope.details(
                status=400,
                code=code,
                detail="exemplar detail",
                pointer="/exemplar/pointer",
                alternatives=[Alternative(ref="exemplar-ref", label="exemplar-label")],
                truncated=True,
                cause=Cause(code="exemplar-cause"),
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
                limit_name="MAX_LINE_CHART_SERIES",
                retry_mode=retry_modes[code],
                retryable=retryable,
            )
        else:
            problem = envelope.details(status=400, code=code, retryable=retryable)
        exemplars[code] = problem.to_json()
    return exemplars


def compute_presentation_capability_version(
    *,
    release: CatalogueRelease,
    code_catalogue: CodeCatalogue = PRESENTATION_CODE_CATALOGUE,
    retry_modes: Mapping[str, RetryMode] = CODE_RETRY_MODE,
    frame_unavailable_outcome: Mapping[
        FrameUnavailableReason, FrameOutcome
    ] = FRAME_UNAVAILABLE_OUTCOME,
    registry_statuses: Mapping[str, Mapping[str, tuple[int, ...]]] = PRESENTATION_STATUSES,
    newest_not_ready_outcome: tuple[str, bool] = NEWEST_NOT_READY_OUTCOME,
    route_endpoints: Mapping[RouteKey, str] = ROUTE_ENDPOINTS,
    replay_modes: frozenset[RetryMode] = UNCHANGED_RETRY_MODES,
) -> str:
    """Return the capability hash for `release` and the supplied refusal data."""
    refusal_exemplars = contextvars.copy_context().run(
        _render_refusal_exemplars, code_catalogue, retry_modes
    )
    pinned_release_document = {
        **release_document(release, retry_modes=retry_modes),
        "catalog_version": _EXEMPLAR_CATALOG_VERSION,
    }
    payload = {
        "intent_grammar": dict(release.intent_schemas),
        "formatter_profile": dict(release.formatter_profile),
        "grammar_members": sorted(release.grammar_members),
        "encoding_classes": dict(release.encoding_classes),
        "constraints": sorted(
            (spec.constraint_id, list(spec.encoding_classes), list(spec.component_types))
            for spec in release.constraints
        ),
        "refusal_exemplars": refusal_exemplars,
        "frame_unavailable_outcome": {
            reason: list(outcome) for reason, outcome in frame_unavailable_outcome.items()
        },
        "registry_statuses": {
            endpoint: dict(codes) for endpoint, codes in registry_statuses.items()
        },
        "newest_not_ready_outcome": list(newest_not_ready_outcome),
        "route_endpoints": sorted((*key, endpoint) for key, endpoint in route_endpoints.items()),
        "replay": {"endpoint": RENDER_ENDPOINT, "retry_modes": sorted(replay_modes)},
        # What each refusal states as `retry_mode`, so a change to the rule moves the version.
        "occurrence_retry_modes": retry_mode_table(),
        "release_document": pinned_release_document,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"pres_{digest}"
