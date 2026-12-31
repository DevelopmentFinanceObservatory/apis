from __future__ import annotations

from dfo_apis.presentation.wire.codes import retryable_for
from dfo_apis.presentation.wire.refusals import refused
from dfo_data_tools.assembler.pipeline.export_component import (
    ComponentExportMismatch,
    ComponentHoldsNoData,
)
from dfo_data_tools.materialise.output.formats import ExcelIllegalCharacterError
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_component_data_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, ComponentHoldsNoData):
        return refused(
            "not_found",
            detail=exc.detail,
            retryable=retryable_for("not_found"),
        )
    if isinstance(exc, ComponentExportMismatch):
        return refused(
            "internal_error",
            log=f"Component data export refused: {exc}",
            detail="the frame rows behind this revision do not match the values it shows",
            retryable=retryable_for("internal_error"),
        )
    if isinstance(exc, ExcelIllegalCharacterError):
        # The writer's detail tells the caller to request csv or parquet instead.
        return refused(
            "request_invalid",
            detail=exc.detail or str(exc),
            retryable=False,
        )
    return None
