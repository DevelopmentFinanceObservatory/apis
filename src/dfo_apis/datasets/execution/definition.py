"""Bind the dependencies and deadline for a definition read."""

from __future__ import annotations

import time

from dfo_apis.datasets.execution.deps import MATERIALISE_RAW_FETCH_GUARD_ROWS, Deps
from dfo_apis.datasets.execution.registration import classify_register_exception
from dfo_apis.datasets.serving.reads.definition_deps import (
    DefinitionDeps,
)
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.platform.wire.codes import V2_ENDPOINT, bound_registry_endpoint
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
    retrieval can raise, at the statuses the code registry gives `/v2`.

    Raises:
        LookupError: `exc` is a refusal whose code has no `/v2` problem status.
    """
    with bound_registry_endpoint(V2_ENDPOINT):
        return classify_register_exception(exc) or classify_mint_exception(exc)


def definition_deps(deps: Deps, *, deadline: float | None) -> DefinitionDeps:
    """The retrieval view of the surface's `Deps`, with this request's SDMX deadline."""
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
        snapshot_reader=deps.snapshot_reader,
        materialise_ledger=deps.materialise_ledger,
        now=deps.now,
        deadline=deadline,
        settings=settings,
        version_lister=deps.version_lister,
        variable_breadth=deps.variable_breadth,
    )
