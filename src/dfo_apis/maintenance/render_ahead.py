from __future__ import annotations

import time
from contextlib import ExitStack
from datetime import timedelta

from pydantic import ValidationError

from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.doors.worker.app import live_deps_factory
from dfo_apis.datasets.runtime.config import (
    DatasetsBuildSettings,
    DatasetsConfigError,
    DatasetsSettings,
    check_pool_covers_holders,
)
from dfo_apis.datasets.serving.heads.render_ahead import (
    RenderedAhead,
    heads_read_since,
    render_ahead,
)
from dfo_apis.datasets.serving.operations.store import Clock, utc_now
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.refusals.store_errors import DatasetsStoreUnavailable
from dfo_apis.maintenance.frame1_backfill import check_one_holder
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text
from dfo_data_tools.release.serving.service import get_release_service

RENDER_AHEAD_BUDGET = timedelta(minutes=45)
"""How long after its start `render-ahead` starts a render, within the Job's timeout."""


def run_render_ahead(
    *,
    store: DatasetStore,
    deps: DefinitionDeps,
    deadline: float,
    now: Clock = utc_now,
) -> int:
    """Render ahead from the head of every dataset whose links an analysis root read within
    `render_ahead_read_window_seconds` (`render_ahead.render_ahead`), datasets read latest
    first, at most `render_ahead_per_head` renderings each and `render_ahead_max` in all,
    starting none once the monotonic `deadline` has passed. Emit one `datasets_render_ahead_run`
    line with the counts and return the number of renders that failed. A second run renders
    nothing a first one rendered."""
    settings = deps.settings
    since = now() - timedelta(seconds=settings.render_ahead_read_window_seconds)
    heads = heads_read_since(store, read_since=since)
    remaining = settings.render_ahead_max
    totals = RenderedAhead()
    visited = 0
    for subject_id, head in heads:
        if remaining <= 0 or time.monotonic() >= deadline:
            break
        visited += 1
        done = render_ahead(
            subject_id,
            head_content_version=head,
            deps=deps,
            read_since=since,
            limit=min(settings.render_ahead_per_head, remaining),
            deadline=deadline,
        )
        remaining -= done.rendered + done.failed
        totals = RenderedAhead(
            due=totals.due + done.due,
            rendered=totals.rendered + done.rendered,
            failed=totals.failed + done.failed,
            left=totals.left + done.left,
        )
    emit(
        "datasets_render_ahead_run",
        heads=len(heads),
        heads_visited=visited,
        due=totals.due,
        rendered=totals.rendered,
        failed=totals.failed,
        left=totals.left,
        code_index=deps.code_index.stamp.content_hash,
    )
    return totals.failed


def render_ahead_command() -> int:
    """Run `run_render_ahead` with the worker's dependencies (`operations.worker_app`), built
    from the settings the worker reads, under the served graph release and the published origin
    catalogue."""
    deadline = time.monotonic() + RENDER_AHEAD_BUDGET.total_seconds()
    try:
        build = DatasetsBuildSettings.from_env()
        check_one_holder(build, task="render-ahead")
        settings = DatasetsSettings.from_env()
    except (DatasetsConfigError, ValidationError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="render-ahead",
            error=failure_text(exc),
        )
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        with ExitStack() as stack:
            release = get_release_service()
            stack.enter_context(bound_served_release(release))
            stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
            graph = build_graph_client(
                base_url=settings.graph_base_url,
                token=build.graph_token,
                un_base_url=settings.un_graph_base_url,
                un_availability=SdmxClient(
                    base_url=settings.un_graph_base_url, timeout=build.sdmx_timeout_seconds
                ),
                **settings.graph_cache_options(),
            )
            stack.callback(graph.close)
            sdmx = SdmxClient(
                base_url=settings.sdmx_base_url,
                token=build.graph_token,
                timeout=build.sdmx_timeout_seconds,
            )
            stack.callback(sdmx.close)
            ledger = ByteLedger.single(build.single_holder_bytes)
            check_pool_covers_holders(holders=ledger.most_holders, pool_size=build.store_pool_size)
            deps = live_deps_factory(
                store=store,
                graph=graph,
                sdmx=sdmx,
                artifact_store=LiveArtifactStore(
                    buckets={
                        Tier.working: settings.artifact_bucket_working,
                        Tier.pinned: settings.artifact_bucket_pinned,
                    },
                    inventory=LiveArtifactInventory(store=store),
                ),
                coverage=get_coverage_service(),
                materialise_ledger=ledger,
                settings=build,
            )(code_index=get_index())
            failed = run_render_ahead(store=store, deps=deps, deadline=deadline)
    except DatasetsStoreUnavailable as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="render-ahead",
            error=failure_text(exc),
        )
        return 1
    finally:
        close_shared_pool()
    return 1 if failed else 0
