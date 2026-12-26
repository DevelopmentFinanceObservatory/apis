"""Bind the dependencies and deadline for a definition read."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from datetime import timedelta

from dfo_apis.datasets.execution.deps import MATERIALISE_RAW_FETCH_GUARD_ROWS, Deps
from dfo_apis.datasets.execution.registration import classify_register_exception
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.serving.heads.heads import rehydrate_stored, served_spec
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.platform.wire.problem import ProblemSpec


def unwind_seconds(timeout: float) -> float:
    """Up to one second, or 10% of the timeout, left after the work deadline for `wait_for` to
    unwind."""
    return min(1.0, timeout * 0.1)


def sdmx_deadline(timeout: float) -> float:
    """The work deadline of a request answered within `timeout` from now."""
    return time.monotonic() + max(0.0, timeout - unwind_seconds(timeout))


def classify_definition_exception(exc: BaseException) -> ProblemSpec | None:
    """Classify retrieval refusals, and the registry, materialisation, and snapshot errors a
    retrieval can raise."""
    return classify_register_exception(exc) or classify_mint_exception(exc)


def definition_deps(deps: Deps, *, deadline: float | None) -> DefinitionDeps:
    """The retrieval view of the surface's `Deps`, with this request's SDMX deadline. Every
    request's view shares the surface's `RebuildFlights`."""
    settings = deps.settings
    return DefinitionDeps(
        registry=deps.registry,
        spec_reader=deps.spec_reader,
        graph=deps.graph,
        sdmx=deps.sdmx,
        artifact_store=deps.artifact_store,
        materialiser_build=deps.materialiser_build,
        capability_version=DATASETS_CAPABILITY_VERSION,
        ceiling=MATERIALISE_RAW_FETCH_GUARD_ROWS,
        member_concurrency=settings.mint_member_max_concurrency,
        enumerator=shared_enumerator(),
        enrichment=deps.enrichment,
        code_index=deps.code_index,
        rate_cache=deps.rate_cache,
        coverage=deps.coverage,
        version_writer=deps.version_writer,
        head_store=deps.head_store,
        snapshot_reader=deps.snapshot_reader,
        materialise_ledger=deps.materialise_ledger,
        head_recheck_interval=timedelta(seconds=settings.head_recheck_seconds),
        head_max_age=timedelta(seconds=settings.head_max_age_seconds),
        now=deps.now,
        deadline=deadline,
        operation_store=deps.operation_store,
        task_client=deps.task_client,
        task_creates=deps.task_creates,
        settings=settings,
        rebuilds=deps.rebuilds,
        version_lister=deps.version_lister,
        variable_breadth=deps.variable_breadth,
    )


def resolve_spec_requests(
    *, spec_id: str, deps: DefinitionDeps
) -> tuple[StoredDefinition, Sequence[MaterialisationRequest]]:
    """Read a registered spec's served definition and rehydrate it.

    Use the same resolution timing as a synchronous retrieval.
    """
    with phase("resolve"):
        stored = served_spec(spec_id=spec_id, deps=deps)
        return stored, rehydrate_stored(stored, deps=deps)


def inline_definition_deps(deps: Deps, *, seconds: float) -> DefinitionDeps:
    """`definition_deps` for a caller that waits `seconds`, less than the
    `definition_timeout_seconds` the sync budgets are sized for, and retries. The budgets shrink
    in the same proportion, so a rebuild too large to finish in `seconds` is submitted as an
    operation a retry finds. Read inline, it would reach the deadline, record nothing, and start
    again on every retry."""
    settings = deps.settings
    share = min(1.0, seconds / settings.definition_timeout_seconds)
    return dataclasses.replace(
        definition_deps(deps, deadline=time.monotonic() + seconds),
        settings=settings.model_copy(
            update={
                "sync_budget_rows": max(1, int(settings.sync_budget_rows * share)),
                "sync_budget_requests": max(1, int(settings.sync_budget_requests * share)),
            }
        ),
    )
