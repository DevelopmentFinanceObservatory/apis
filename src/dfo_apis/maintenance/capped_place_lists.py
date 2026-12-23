"""The daily second read of the lists of places that passed the cap
(`dfo_apis.stores.database.capped_place_lists`), part of `age-operations`.

A series on the list answers with its countries, so one whose list has shrunk below the cap has
to leave it. The pass reads the lists last read `RECHECK_AFTER` ago or longer, one at a time,
under the bounds a default place scope reads under. A list past the cap renews its row. A read
that fails or runs out of time leaves the row for the next day.

A list that now fits is not proof by itself: the mixer hides an error of the graph it forwards to
and answers with the few places of its own. So those rows are deleted together at the end, only
when the pass ran to its end, and only for a backend that gave another series' list past the cap
in the same pass.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.stores.database.capped_place_lists import (
    delete_series,
    due_series,
    record_passed_cap,
)
from dfo_apis.stores.database.clock import Clock, utc_now
from dfo_apis.stores.database.store import DatasetStore
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import (
    UN_BASE_URL,
    UN_BASE_URL_ENV,
)
from dfo_data_tools.materialise.reads.default_presence import every_place
from dfo_data_tools.materialise.reads.place_scope import (
    SETTLE_SECONDS,
    AvailabilityReader,
    Fallback,
    Listed,
    Outcome,
    PlaceScopeReadError,
    SeriesList,
)
from dfo_data_tools.platform.publication.jobs import emit

MOST_READS = 100
"""The most lists one pass reads."""

PASS_SECONDS = 600.0
"""How long after its start a pass sends its last read."""

FAILED_IN_A_ROW = 3
"""The failed reads in a row that stop a pass."""


class RecheckSettings(BaseSettings):
    """The two deployments whose availability the services read, under the services' names."""

    model_config = SettingsConfigDict(env_prefix="DATASETS_")

    sdmx_base_url: str = Field(min_length=1)
    un_graph_base_url: str = Field(
        default=UN_BASE_URL, min_length=1, validation_alias=UN_BASE_URL_ENV
    )
    graph_token: str = ""


@dataclass
class Rechecked:
    """What one pass did: the rows it renewed, those it left after a failed read, those whose
    list fits, how many of these it deleted, and what stopped it early."""

    renewed: int = 0
    failed: int = 0
    fitting: list[SeriesList] = field(default_factory=list)
    deleted: int = 0
    stopped: Literal["time", "failed_reads"] | None = None


def recheck_place_lists(
    *,
    store: DatasetStore,
    readers: Mapping[str, AvailabilityReader],
    now: Clock = utc_now,
    clock: Callable[[], float] = time.monotonic,
) -> Rechecked:
    """Read the due lists of the backends of `readers`, each keyed by its `source_key`."""
    started = clock()
    started_at = now()
    with store.transaction() as tx:
        due = due_series(tx, backends=readers.keys(), now=started_at, limit=MOST_READS)
    done = Rechecked()
    passed: set[str] = set()
    failed_in_a_row = 0
    for series in due:
        if clock() - started >= PASS_SECONDS:
            done.stopped = "time"
            break
        outcome = _read(series, readers[series.backend])
        if outcome is Fallback.OVER_CAP:
            with store.transaction() as tx:
                record_passed_cap(tx, series)
            passed.add(series.backend)
            done.renewed += 1
        elif isinstance(outcome, Listed):
            done.fitting.append(series)
        else:
            done.failed += 1
            failed_in_a_row += 1
            if failed_in_a_row == FAILED_IN_A_ROW:
                done.stopped = "failed_reads"
                break
            continue
        failed_in_a_row = 0
    proven = [series for series in done.fitting if series.backend in passed]
    if proven and done.stopped is None:
        with store.transaction() as tx:
            done.deleted = delete_series(tx, proven, now=started_at)
    return done


def _read(series: SeriesList, reader: AvailabilityReader) -> Outcome:
    try:
        return every_place(series.stat_var, reader, deadline=time.monotonic() + SETTLE_SECONDS)
    except PlaceScopeReadError:
        return Fallback.TRANSIENT


def run_recheck_place_lists(*, store: DatasetStore) -> None:
    """Run the pass against the deployments the services read, and emit its
    `datasets_place_lists_rechecked` line, a `WARNING` when the pass stopped early."""
    settings = RecheckSettings()
    with ExitStack() as stack:
        ours = SdmxClient(base_url=settings.sdmx_base_url, token=settings.graph_token)
        stack.callback(ours.close)
        un = SdmxClient(base_url=settings.un_graph_base_url)
        stack.callback(un.close)
        done = recheck_place_lists(
            store=store, readers={reader.source_key(): reader for reader in (ours, un)}
        )
    emit(
        "datasets_place_lists_rechecked",
        severity="INFO" if done.stopped is None else "WARNING",
        renewed=done.renewed,
        failed=done.failed,
        fitting=len(done.fitting),
        deleted=done.deleted,
        stopped=done.stopped,
    )
