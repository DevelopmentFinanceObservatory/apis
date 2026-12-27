"""Persistent operation rows for foreground and worker tests."""

from __future__ import annotations

from datetime import UTC, datetime

from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.serving.operations.store import Operation
from dfo_data_tools.indexes.series_coverage.coverage_types import Estimate
from dfo_data_tools.materialise.vocabulary.trace import (
    parse_recorded_family,
)
from dfo_data_tools.platform.wire.problem import ProblemSpec

_OP_NOW = datetime(2026, 6, 1, tzinfo=UTC)

_DEFAULT_ESTIMATE = Estimate(rows=1_000_000, requests=40)

_PARQUET_BUNDLE = MintOptions(format="parquet")


def _operation(
    *,
    id: str = "op_1",
    state: str,
    rows_written: int = 0,
    estimate: Estimate = _DEFAULT_ESTIMATE,
    subject_id: str | None = None,
    content_version: str | None = None,
    refusal_code: str | None = None,
    retryable: bool | None = None,
    refusal: ProblemSpec | None = None,
    created_at: datetime = _OP_NOW,
    options: MintOptions = _PARQUET_BUNDLE,
    confirmed_at: datetime | None = None,
    family: dict[str, object] | None = None,
    read_at: datetime | None = None,
) -> Operation:
    """A row as a store read it at `read_at`, the wall clock when the call runs by default."""
    return Operation(
        id=id,
        request_identity={"input": {"spec_id": "spec_a"}},
        options=options.model_dump(mode="json"),
        coverage_stamp="cov_stamp_1",
        state=state,
        estimate=estimate,
        rows_written=rows_written,
        subject_id=subject_id,
        content_version=content_version,
        refusal_code=refusal_code,
        attempt_count=1,
        claimed_at=_OP_NOW if state == "running" else None,
        lease_seconds=1_500 if state == "running" else None,
        created_at=created_at,
        updated_at=_OP_NOW,
        submission_count=0,
        retryable=retryable,
        dispatched_at=created_at,
        submitted_at=created_at,
        origin_catalogue_build_id="fake-catalogue",
        refusal=refusal,
        confirmed_at=confirmed_at,
        family=parse_recorded_family(family),
        read_at=read_at if read_at is not None else datetime.now(UTC),
    )
