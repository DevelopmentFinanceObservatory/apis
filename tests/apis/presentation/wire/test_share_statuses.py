"""The status and code of every refusal the share operations classify, and of every code in
their status table."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from dfo_apis.datasets.admission.allowance import AllowanceExhausted
from dfo_apis.datasets.admission.retention_admission import (
    CopyClaimUnsettled,
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
)
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.presentation.shares import operations as shares
from dfo_apis.presentation.shares import slots
from dfo_apis.presentation.shares.access import WriteTokenInvalid, WriteTokenRequired
from dfo_apis.presentation.shares.search_parts import VersionRequired
from dfo_apis.presentation.store.shares import ShareIdTaken, ShareNotFound, ShareNotReplaceable
from dfo_apis.presentation.store.store_errors import (
    GeneratedIdCollision,
    PresentationStoreUnavailable,
)
from dfo_apis.presentation.wire.drawing_refusal import PresentationBackpressure
from dfo_apis.presentation.wire.path_params import PathParamInvalid
from dfo_apis.presentation.wire.stored_intent import StoredIntentRefused
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, SpecRegistryUnavailable
from dfo_data_tools.assembler.core.errors import (
    BindingInvalid,
    ConstraintViolation,
    ReleaseMismatch,
    ResourceExhausted,
    RevisionNotFound,
    SchemaInvalid,
)
from dfo_data_tools.assembler.core.ports import (
    DraftNotFound,
    EditConflict,
    FrameRef,
    FrameUnavailable,
)
from dfo_data_tools.assembler.core.write_token import CreateRequestInvalid
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
)
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.wire.caller import CallerHeaderInvalid, CallerUnresolved

_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_FRAME = FrameRef(spec_id="spec_" + "0" * 32, content_version="cv_" + "0" * 32)
_PERMANENT_SQLSTATE = "42501"
_BINDING = BindingInvalid(
    pointer="/select", dimension="recipient", legal_values=(), truncated=False, detail="d"
)


def _frame(reason: str) -> FrameUnavailable:
    return FrameUnavailable(reason=reason, detail="d")


_REFUSALS: list[tuple[Exception, int, str]] = [
    (WriteTokenRequired("s"), 403, "write_token_required"),
    (WriteTokenInvalid("s"), 403, "write_token_invalid"),
    (ShareNotReplaceable("s"), 409, "share_not_replaceable"),
    (shares.ShareNotConvertible("s"), 409, "share_not_convertible"),
    (VersionRequired(index=0, dataset_id="d"), 409, "version_required"),
    (ShareIdTaken("s"), 409, "share_id_taken"),
    (ShareNotFound("s"), 404, "not_found"),
    (slots.ShareSlotEmpty(share_id="s", slot=1), 404, "not_found"),
    (slots.FrameNotServed(share_id="s", slot=1, frame=_FRAME), 404, "frame_not_served"),
    (slots.FrameExpired(share_id="s", slot=1, frame=_FRAME, reason="r"), 410, "frame_expired"),
    (slots.RetentionUnavailable(), 503, "service_unavailable"),
    (PinBudgetExhausted(limit=1, now=_NOW), 503, "service_unavailable"),
    (OpenPinBudgetExhausted(limit=1, now=_NOW), 503, "service_unavailable"),
    (PinUnitHeld(retry_after=1), 503, "service_unavailable"),
    (CopyClaimUnsettled(), 503, "service_unavailable"),
    (shares.ShareDataWithdrawn({0: "w1"}, elsewhere=False), 404, "frame_unavailable"),
    (shares.SharePayloadTooLarge(), 413, "payload_too_large"),
    (shares.SharesUnavailable(), 503, "service_unavailable"),
    (StoredIntentRefused(_BINDING), 400, "binding_invalid"),
    (PathParamInvalid(name="n", value="v"), 400, "request_invalid"),
    (CreateRequestInvalid(pointer="/", detail="d"), 400, "request_invalid"),
    (SchemaInvalid(pointer="/", detail="d", legal_fields=("type",)), 400, "schema_invalid"),
    (SchemaInvalid(pointer="/", detail="d", minimal_intent={}), 400, "schema_invalid"),
    (_BINDING, 400, "binding_invalid"),
    (
        ConstraintViolation(constraint_id="c", pointer="/", detail="d", fix="f"),
        400,
        "constraint_violation",
    ),
    (EditConflict(), 409, "edit_conflict"),
    (DraftNotFound(subject_kind="component", subject_id="c"), 404, "not_found"),
    (RevisionNotFound(component_id="c", revision=1, detail="d"), 404, "not_found"),
    (_frame("expired"), 404, "frame_unavailable"),
    (_frame("revoked"), 404, "frame_unavailable"),
    (_frame("ops_unsupported"), 404, "frame_unavailable"),
    (_frame("missing_rendering"), 404, "frame_unavailable"),
    (_frame("digest_mismatch"), 404, "frame_unavailable"),
    (_frame("quarantined"), 404, "frame_unavailable"),
    (_frame("recipe_pending"), 404, "frame_unavailable"),
    (_frame("unknown"), 404, "frame_unavailable"),
    (_frame("io"), 503, "service_unavailable"),
    (_frame("busy"), 503, "service_unavailable"),
    (_frame("recipe_unreadable"), 500, "internal_error"),
    (
        ResourceExhausted(pointer="/", limit_name="MAX_SELECTORS", detail="d"),
        400,
        "resource_exhausted",
    ),
    (ReleaseMismatch(catalog_version="1", detail="d"), 503, "release_mismatch"),
    (PresentationBackpressure(), 503, "service_unavailable"),
    (GeneratedIdCollision(subject_kind="component"), 503, "service_unavailable"),
    (PresentationStoreUnavailable("m"), 503, "service_unavailable"),
    (PresentationStoreUnavailable("m", sqlstate=_PERMANENT_SQLSTATE), 500, "internal_error"),
    (SpecRegistryUnavailable(), 503, "service_unavailable"),
    (SpecRegistryStoreError("f"), 503, "service_unavailable"),
    (AllowanceExhausted(kind="share", limit=1, now=_NOW), 429, "allowance_exhausted"),
    (CallerHeaderInvalid(), 400, "request_invalid"),
    (CallerUnresolved("r"), 500, "internal_error"),
    (DatasetsStoreUnavailable("m"), 503, "service_unavailable"),
    (DatasetsStoreUnavailable("m", sqlstate=_PERMANENT_SQLSTATE), 500, "internal_error"),
    (ComponentHoldsNoData(component_id="c", revision=1, detail="d"), 404, "not_found"),
    (ComponentExportMismatch(component_id="c", revision=1, detail="d"), 500, "internal_error"),
    (ExcelIllegalCharacterError(row=1, column=1), 400, "request_invalid"),
]


@pytest.mark.parametrize(
    ("refusal", "status", "code"),
    [
        pytest.param(*row, id=f"{type(row[0]).__name__}-{getattr(row[0], 'reason', row[2])}")
        for row in _REFUSALS
    ],
)
def test_a_share_refusal_answers_its_status(refusal: Exception, status: int, code: str):
    spec = shares.classify_shares_exception(refusal)

    assert spec is not None
    assert (spec.status, spec.code) == (status, code)
