"""Classify failures when a stored share checks a new drawing."""

from __future__ import annotations

import json
import logging
from typing import cast

from dfo_apis.datasets.admission.allowance import (
    AllowanceExhausted,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.store.store_errors import (
    GeneratedIdCollision,
    PresentationStoreUnavailable,
)
from dfo_apis.presentation.wire.codes import retryable_for
from dfo_apis.presentation.wire.path_params import PathParamInvalid
from dfo_apis.presentation.wire.refusals import (
    NewestNotReady,
    binding_invalid_spec,
    frame_unavailable_spec,
    newest_not_ready_spec,
    retry_mode,
)
from dfo_apis.presentation.wire.routes import (
    SHARES_ENDPOINT,
)
from dfo_apis.presentation.wire.stored_intent import StoredIntentRefused
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.assembler.core.errors import (
    BindingInvalid,
    ConstraintViolation,
    ReleaseMismatch,
    ResourceExhausted,
    RevisionNotFound,
    SchemaInvalid,
    WriteRefused,
)
from dfo_data_tools.assembler.core.ports import (
    DraftNotFound,
    EditConflict,
    FrameUnavailable,
)
from dfo_data_tools.assembler.core.write_token import CreateRequestInvalid
from dfo_data_tools.platform.wire.caller import (
    CallerHeaderInvalid,
    CallerUnresolved,
)
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import Alternative, ProblemSpec, refused
from dfo_data_tools.platform.wire.store_errors import store_failure_is_permanent

logger = logging.getLogger(__name__)


class PresentationBackpressure(Exception):
    """Raised when the shared components semaphore is full."""


def classify_components_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, StoredIntentRefused):
        # The caller replays a stored intent it cannot change.
        spec = classify_components_exception(exc.refusal)
        if spec is None:
            return None
        return spec._replace(retry_mode=retry_mode(spec, stored_intent=True))
    if isinstance(exc, PathParamInvalid):
        return refused(
            "request_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, CreateRequestInvalid):
        return refused(
            "request_invalid",
            detail=exc.detail,
            pointer=exc.pointer,
            retryable=False,
        )
    if isinstance(exc, SchemaInvalid):
        return _schema_invalid_spec(exc)
    if isinstance(exc, BindingInvalid):
        return binding_invalid_spec(exc)
    if isinstance(exc, ConstraintViolation):
        return refused(
            "constraint_violation",
            detail=f"{exc.detail} fix: {exc.fix}",
            pointer=exc.pointer,
            constraint_id=exc.constraint_id,
            retryable=retryable_for("constraint_violation"),
        )
    if isinstance(exc, EditConflict):
        return refused(
            "edit_conflict",
            detail=str(exc) or "the component or composition moved before this write committed",
            retryable=retryable_for("edit_conflict"),
        )
    if isinstance(exc, WriteRefused):
        return refused(
            "write_refused",
            detail=f"{exc.detail} fix: {exc.fix}",
            retryable=retryable_for("write_refused"),
        )
    if isinstance(exc, DraftNotFound):
        return refused(
            "not_found",
            detail=exc.detail,
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, RevisionNotFound):
        return refused(
            "not_found",
            detail=exc.detail,
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, FrameUnavailable):
        return frame_unavailable_spec(exc)
    if isinstance(exc, NewestNotReady):
        return newest_not_ready_spec(exc)
    if isinstance(exc, ResourceExhausted):
        return refused(
            "resource_exhausted",
            detail=exc.detail,
            pointer=exc.pointer,
            limit_name=exc.limit_name,
            retryable=retryable_for("resource_exhausted"),
        )
    if isinstance(exc, ReleaseMismatch):
        return refused(
            "release_mismatch",
            detail=exc.detail,
            retryable=retryable_for("release_mismatch"),
        )
    if isinstance(exc, PresentationBackpressure):
        return refused(
            "service_unavailable",
            detail="the components door is at its concurrent-write capacity right now; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, GeneratedIdCollision):
        return refused(
            "service_unavailable",
            log=f"Fresh presentation {exc.subject_kind} ID collision. Retry safely",
            log_level=logging.WARNING,
            detail=f"A generated presentation {exc.subject_kind} ID collided. Retry the request.",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, PresentationStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return refused(
                "internal_error",
                log=f"Presentation store call failed with a permanent cause: {exc}",
                detail="a presentation store call failed with a non-retryable cause",
                retryable=retryable_for("internal_error"),
            )
        return refused(
            "service_unavailable",
            log=f"Presentation store call failed: {exc}",
            detail="a presentation store call failed; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, (SpecRegistryUnavailable, SpecRegistryStoreError)):
        # A frame load reads the registry to scope its revocation check, and fails closed.
        return refused(
            "service_unavailable",
            log=f"Spec registry read scoping a frame load's revocation check failed: {exc}",
            detail="the spec registry could not scope a frame's revocation check; retry",
            retryable=retryable_for("service_unavailable"),
        )
    if isinstance(exc, AllowanceExhausted):
        return refused(
            "allowance_exhausted",
            detail=str(exc),
            retryable=exc.retryable,
            headers=exc.headers,
        )
    if isinstance(exc, CallerHeaderInvalid):
        return refused(
            "request_invalid",
            detail=str(exc),
            retryable=False,
        )
    if isinstance(exc, CallerUnresolved):
        # The one Presentation mapping. The shares classifier falls through to this one.
        return refused(
            exc.code,
            log=f"Presentation cannot name a caller: {exc}",
            detail=str(exc),
            retryable=exc.retryable,
        )
    if isinstance(exc, DatasetsStoreUnavailable):
        if store_failure_is_permanent(exc.sqlstate):
            return refused(
                "internal_error",
                log=f"Datasets store call underlying a frame load failed with a permanent cause: {exc}",
                detail="a frame store call failed with a non-retryable cause",
                retryable=retryable_for("internal_error"),
            )
        return refused(
            "service_unavailable",
            log=f"Datasets store call underlying a frame load failed: {exc}",
            detail="a frame store call failed; retry",
            retryable=retryable_for("service_unavailable"),
        )
    return None


def _schema_invalid_spec(exc: SchemaInvalid) -> ProblemSpec:
    """`minimal_intent` and `legal_fields` are mutually exclusive. Minimal intents go in
    `detail`, and legal fields become `alternatives`. A missing field is fixed by changing the
    request, so `retryable` comes from `retryable_for`, as for every other refusal. An illegal
    field is never retryable.
    """
    if exc.minimal_intent is not None:
        detail = (
            f"{exc.detail} minimal legal intent: {json.dumps(exc.minimal_intent, sort_keys=True)}"
        )
        return refused(
            "schema_invalid",
            detail=detail,
            pointer=exc.pointer,
            retryable=retryable_for("schema_invalid"),
        )
    legal_fields = cast(tuple[str, ...], exc.legal_fields)
    return refused(
        "schema_invalid",
        detail=exc.detail,
        pointer=exc.pointer,
        alternatives=[Alternative(ref=field, label=field) for field in legal_fields],
        retryable=False,
    )


def drawing_refusal(exc: Exception) -> ProblemSpec | None:
    """The refusal `exc` a draw raised, as the components door classifies it, or None for a
    failure no refusal names. A classifier that raises is logged and reads as None, so the
    slot still serves a stale frame."""
    try:
        # The draw runs off the request's task, where no registry endpoint is bound.
        with bound_registry_endpoint(SHARES_ENDPOINT):
            return classify_components_exception(exc)
    except Exception:
        logger.exception("Cannot classify why a draw failed: %s", type(exc).__name__)
        return None


def drawing_refusal_fields(exc: Exception) -> dict[str, str]:
    """The log fields naming the refusal a draw of a card raised (`exc`), as the components
    door classifies it: `code`, and `constraint_id` where the refusal has one. Empty for a
    failure no refusal names."""
    return refusal_fields(drawing_refusal(exc))


def refusal_fields(spec: ProblemSpec | None) -> dict[str, str]:
    if spec is None:
        return {}
    fields = {"code": spec.code}
    if spec.constraint_id is not None:
        fields["constraint_id"] = spec.constraint_id
    return fields
