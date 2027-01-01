"""The memory budget of a maintenance task that decodes frames one at a time."""

from __future__ import annotations

from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    DatasetsConfigError,
    Frame1DecodeSettings,
    refuse_ledger_past_memory,
    stored_render_rows_fitting,
)
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text


def job_decode_rows(budget: int) -> int:
    return stored_render_rows_fitting(budget, folds=False, fold_max_rows=0)


def job_budget_bytes() -> int:
    """Raises:
    DatasetsConfigError: A setting does not load, or the worker fold ceiling is below `async_max_rows`.
    ValueError: `DFO_PUBLIC_SITE_URL` does not load.
    """
    return DatasetsBuildSettings.from_env().single_holder_bytes


def check_one_holder(build: DatasetsBuildSettings, *, task: str) -> None:
    """Raises:
    DatasetsConfigError: The fold ceiling is below `async_max_rows`, or the ledger passes the memory limit.
    """
    if refuse_ledger_past_memory(build) is None:
        emit(
            "datasets_memory_limit_unknown",
            severity="WARNING",
            task=task,
            ledger_bytes=build.single_holder_bytes,
            idle_bytes=build.process_idle_bytes,
        )


def configured_job_budget(task: str) -> int | None:
    """`None`, with an `ERROR` line, when a setting does not load or the check refuses."""
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task=task)
    except (DatasetsConfigError, ValueError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=failure_text(exc))
        return None
    return build.single_holder_bytes


def frame1_past_budget(location: StoredArtifactLocation, *, budget: int) -> bool:
    return pricing.frame1_decode_bytes(location) > budget


def card_load_frame1_max_bytes() -> int:
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes
