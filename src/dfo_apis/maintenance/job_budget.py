"""The memory budget a maintenance task that decodes frames one at a time works within, and the
checks on it before the task starts."""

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
    """The most rows of a canonical frame whose decode fits `budget`, the job's one-holder
    ledger (`job_budget_bytes`), as a render that folds none has them
    (`config.stored_render_rows_fitting`)."""
    return stored_render_rows_fitting(budget, folds=False, fold_max_rows=0)


def job_budget_bytes() -> int:
    """The budget of the one-holder ledger a maintenance job sizes from its memory, as
    `render-ahead` and the operations worker build it
    (`config.DatasetsBuildSettings.single_holder_bytes`): the most one serial holder can reserve
    within the job's instance, well past the flat charge a serving read decodes within.

    Raises:
        DatasetsConfigError: A Datasets setting does not load, or `worker_groupby_fold_max_rows`
            is set below `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`).
        ValueError: `DFO_PUBLIC_SITE_URL`, which the settings read, does not load.
    """
    return DatasetsBuildSettings.from_env().single_holder_bytes


def check_one_holder(build: DatasetsBuildSettings, *, task: str) -> None:
    """Refuse `task`'s start where its one-holder ledger refuses: a worker fold ceiling below
    `async_max_rows` (`DatasetsBuildSettings.one_holder_fold_max_rows`), or a ledger that,
    beside the idle process, passes the container's memory limit
    (`config.refuse_ledger_past_memory`). A limit that is unknown logs one
    `datasets_memory_limit_unknown` line.

    Raises:
        DatasetsConfigError: Either refuses."""
    if refuse_ledger_past_memory(build) is None:
        emit(
            "datasets_memory_limit_unknown",
            severity="WARNING",
            task=task,
            ledger_bytes=build.single_holder_bytes,
            idle_bytes=build.process_idle_bytes,
        )


def configured_job_budget(task: str) -> int | None:
    """`job_budget_bytes`, checked for `task`'s start (`check_one_holder`), or `None` with one
    `ERROR` `datasets_maintenance_failed` line naming `task` when a setting it reads does not
    load or the check refuses."""
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task=task)
    except (DatasetsConfigError, ValueError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task=task, error=failure_text(exc))
        return None
    return build.single_holder_bytes


def frame1_past_budget(location: StoredArtifactLocation, *, budget: int) -> bool:
    """Whether the decode of the frame1 document at `location` (`pricing.frame1_decode_bytes`)
    passes `budget`, the job's one-holder ledger (`job_budget_bytes`)."""
    return pricing.frame1_decode_bytes(location) > budget


def card_load_frame1_max_bytes() -> int:
    """The frame1 decode cap Presentation's card load reads a frame1 document within
    (`dfo_apis.presentation.config.PresentationSettings`), read from the environment."""
    return Frame1DecodeSettings.from_env().frame1_decode_max_bytes
